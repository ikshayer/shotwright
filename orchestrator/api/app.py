"""FastAPI transport for the project-local orchestrator."""

from __future__ import annotations

import base64
import binascii
import contextlib
import asyncio
import faulthandler
import hashlib
import hmac
import html
import logging
import math
import ntpath
import os
import posixpath
import re
import secrets
import signal
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote, unquote, urlsplit

from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from orchestrator.adapters.assets.models import (
    AssetAcquireRequest,
    AssetCategoryRequest,
    AssetPreviewRequest,
    AssetSearchRequest,
)
from orchestrator.adapters.comfyui.profiles import PROFILES, compose_image_request
from orchestrator.adapters.freesound.models import (
    FreesoundAcquireRequest,
    FreesoundSearchRequest,
)
from orchestrator.adapters.perfedit import PauseDetection
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import (
    Asset,
    AssetPlacement,
    AudioPostProfile,
    CameraProfile,
    Episode,
    GenerationRun,
    H3Candidate,
    Location,
    PostProfile,
    Project,
    Reference,
    Script,
    Shot,
    StyleBible,
    Timeline,
)
from orchestrator.jobs.gpu_slot import (
    GpuExecutionSlot,
    list_retained_gpu_slots,
    retained_gpu_slot_status,
)
from orchestrator.jobs.journal import (
    TERMINAL_STATES,
    canonical_job_id,
    discover_job_ids,
    elapsed_seconds,
    parse_utc_iso,
    read_job as read_job_record,
    read_job_records,
)
from orchestrator.jobs.lease import (
    GpuLease,
    LazyNvmlProbe,
    PynvmlProbe,
    process_identity_status,
)
from orchestrator.jobs.process_lifetime import (
    ensure_process_job_object,
    job_session_lifetime_status,
)
from orchestrator.jobs.queue import JobQueue, ProjectQuarantine, SystemHostResources
from orchestrator.platform.containment import (
    ContainmentError,
    ProjectRoot,
    ValidatedUpload,
    is_symlink_or_junction,
    validate_upload,
)
from orchestrator.platform.doctor import run_doctor
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import get_setup_status, get_setup_status_for_stages
from orchestrator.service.assets import (
    AssetRegistrationInvalid,
    register_asset,
    validate_asset_source,
)
from orchestrator.service.audiopost import (
    AudioPostApplyBody,
    AudioPostProfileCreation,
    compose_audio_post_request,
    create_audio_post_profile,
)
from orchestrator.service.perfedit import (
    PerformanceEditBody,
    compose_performance_edit_request,
    inspect_take_pauses,
)
from orchestrator.service.compose import compose_render_request
from orchestrator.service.credits import collect_cut_credits_and_blockers
from orchestrator.service.timeline import (
    _delivered_output,
    _audio_asset_bindings,
    _include_audio_credits,
    compose_timeline,
)
from orchestrator.service.episode_sound import EpisodeSoundRequest, generate_episode_sound
from orchestrator.service.references import (
    ReferenceRequestError,
    create_reference,
    get_reference,
    list_references,
    remove_reference,
    revise_reference,
    sample_reference,
    write_style_bible,
)
from orchestrator.service.approval import (
    approve_episode,
    approve_framing,
    approve_shot,
    approve_style_bible,
    record_review,
)
from orchestrator.service.inspect import FrameUnavailable, inspect_output as inspect_project_output
from orchestrator.service.perception import (
    PerceptionInvalid,
    contact_sheet as build_contact_sheet,
    measure_asset as measure_project_asset,
    measure_output as measure_project_output,
)
from orchestrator.service.audio_review import (
    get_audio_review as read_audio_review,
    list_audio_reviews as read_audio_reviews,
    resolve_audio_review_snapshot,
    with_brief_actor,
)
from orchestrator.service.dependencies import (
    LOCATION_SERVER_MANAGED_KEYS,
    PatchRequestError,
    create_camera_profile_from_base,
    create_episode,
    create_location,
    create_post_profile,
    create_project,
    install_default_overlay_font,
    merge_entity_patch,
    draft_script,
    propose_shots,
    resume_invalidations,
    revise_camera_profile_fields,
    revise_location_fields,
    revise_script_fields,
    revise_shot_fields,
)
from orchestrator.service.minimax_h3 import (
    H3CancelBody,
    H3GenerateBody,
    H3RequestError,
    H3SetupError,
    compose_h3_request,
    effective_h3_settings,
)
from orchestrator.service.master_import import MasterImportBody, register_external_master
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterRequest,
    JobQueueClass,
    JobRunner,
    classify_job,
    get_location_build_report,
    location_owner_episode_id,
)
from orchestrator.service.sourcing import acquire_asset as source_acquire_asset
from orchestrator.service.sourcing import list_asset_categories as source_list_asset_categories
from orchestrator.service.sourcing import preview_asset as source_preview_asset
from orchestrator.service.sourcing import search_assets as source_search_assets
from orchestrator.service.freesound import (
    acquire_freesound_sound,
    search_freesound,
)
from orchestrator.service.stable_audio import (
    StableAudioBody,
    effective_stable_audio_settings,
    inspect_stable_audio,
    submit_stable_audio,
)
from orchestrator.service.tts import (
    IndexTts2SpeechBody,
    compose_indextts2_request,
    effective_indextts2_settings,
    inspect_tts,
)
from orchestrator.store.json_store import (
    ProjectStore,
    RecordNotFound,
    VersionConflict,
)

from .errors import (
    MAPPED,
    AdapterRequestInvalid,
    AudioReviewSetupError,
    CreatorOnly,
    MissingAdapter,
    OutputInspectionInvalid,
    ProjectStorageUnavailable,
    RequestMismatch,
    describe,
    error_body,
)
from .manifest import build_manifest
from .routes import (
    ASYNC_ADAPTER_OPERATIONS,
    MAGIC_HEADER_BYTES,
    OPERATIONS,
    AssetRegistration,
    LocationBuildBody,
    Operation,
    ReferenceUpload,
    UploadedFile,
)

_LOGGER = logging.getLogger(__name__)
_WAIT_SLOT_LIMIT = 8
_WAIT_SLOTS = threading.BoundedSemaphore(_WAIT_SLOT_LIMIT)
_CANCEL_WAIT_TIMEOUT_SECONDS = 5.0
_CANONICAL_JOB_ID = object()
_PATH_SEGMENT_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{number}" for number in range(10)}
    | {f"LPT{number}" for number in range(10)}
    | {f"COM{digit}" for digit in "¹²³"}
    | {f"LPT{digit}" for digit in "¹²³"}
)
_PATH_SEGMENT_INVALID_CHARS = frozenset('<>:"/\\|?*') | {chr(code) for code in range(32)}
_PATH_SEGMENT_SHORT_NAME = re.compile(r"~\d")
_SPACED_ABSOLUTE_PATH_TEXT = re.compile(
    r"(?P<plain_path>(?<![\w.])(?:[A-Za-z]:[\\/]"
    r"|\\\\[^\\/\r\n]+?[\\/][^\\/\r\n]+?[\\/]"
    r"|(?<!https:)(?<!http:)(?<!/)/(?![\s/]))"
    r"(?:[^\\/\r\n]*(?<![:\s/])[\\/](?!\s))*?"
    r"[^\\/\r\n'\"<>|]*?\.[A-Za-z0-9]{1,12}"
    r"(?=$|[\s,:;)}\]]))",
    re.IGNORECASE,
)
_ABSOLUTE_PATH_TEXT = re.compile(
    r"(?P<quote>['\"])(?P<quoted_path>(?:[A-Za-z]:[\\/]|\\\\|/)[^'\"\r\n]+)(?P=quote)"
    r"|(?P<plain_path>(?<![\w.])(?:[A-Za-z]:[\\/]|\\\\[^\\/\s]+[\\/]|/)"
    r"[^\s'\"<>|]+)"
)

#: Hostnames a browser may legitimately use to reach a loopback-bound server
#: (Amendment 2). The configured port is appended to each as an accepted variant.
_LOOPBACK_HOSTNAMES = ("127.0.0.1", "localhost", "[::1]")
_MANIFEST_SETUP_STATUS_TTL_SECONDS = 10.0
_FRESH_SETUP_STATUS_HEADER = "X-Shotwright-Fresh-Readiness"
_REFRESH_SETUP_OPERATION_HEADER = "X-Shotwright-Refresh-Operation"


async def _run_wait_operation(
    invoke: Callable[[Any, dict[str, Any]], Any],
    context: Any,
    data: dict[str, Any],
) -> Any:
    """Run blocking job waits on a bounded daemon thread outside AnyIO's shared pool."""
    if not _WAIT_SLOTS.acquire(blocking=False):
        raise StarletteHTTPException(
            status_code=503,
            detail=(
                f"wait_for_job is at its concurrency limit ({_WAIT_SLOT_LIMIT}); "
                "retry after a current wait finishes"
            ),
        )

    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[Any] = loop.create_future()

    def finish(value: Any = None, error: BaseException | None = None) -> None:
        if result_future.done():
            return
        if error is None:
            result_future.set_result(value)
        else:
            result_future.set_exception(error)

    def run() -> None:
        try:
            try:
                value = invoke(context, data)
            except BaseException as exc:  # noqa: BLE001 - surface worker exceptions to the route.
                try:
                    loop.call_soon_threadsafe(finish, None, exc)
                except RuntimeError:
                    pass  # The HTTP client or server loop has already gone away.
            else:
                try:
                    loop.call_soon_threadsafe(finish, value, None)
                except RuntimeError:
                    pass
        finally:
            _WAIT_SLOTS.release()

    worker = threading.Thread(
        target=run,
        name="wait-for-job",
        daemon=True,
    )
    try:
        worker.start()
    except BaseException:
        _WAIT_SLOTS.release()
        raise
    return await result_future

#: Verbs that require the loopback token. Kept in step with Operation.mutating by a
#: startup check in create_app, because the middleware cannot consult the table.
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_ASSET_BROWSER_COOKIE = "shotwright_asset_session"
_ASSET_BROWSER_COOKIE_TTL_SECONDS = 300


#: Read operations that can launch probes, call providers, or invoke media tools.
#: Their route paths are matched before FastAPI routing by _read_spawns_processes.
TOKEN_GATED_READS = frozenset({
    "doctor",
    "setup_status",
    "search_assets",
    "list_asset_categories",
    "asset_browser",
    "asset_preview",
    "search_freesound",
    "inspect_take_pauses",
    "inspect_output",
    "contact_sheet",
    "measure_output",
    "measure_asset",
})


def _path_segment_problem(value: object) -> str | None:
    """Return why an API path identifier is not one safe filesystem segment."""
    if not isinstance(value, str):
        return "must be a string path segment"
    if value in {"", ".", ".."}:
        return "must be one non-empty path segment other than '.' or '..'"
    if any(character in _PATH_SEGMENT_INVALID_CHARS for character in value):
        return "must not contain a separator, control character, or Windows-invalid path character"
    if value != value.rstrip(" ."):
        return "must not end in a dot or space"
    if value.split(".", 1)[0].upper() in _PATH_SEGMENT_RESERVED_NAMES:
        return "must not be a reserved Windows device name"
    if _PATH_SEGMENT_SHORT_NAME.search(value):
        return "must not use a Windows 8.3 short-name alias"
    return None


def _path_template_matches(template: str, path: str) -> bool:
    """Match a simple FastAPI route template without treating encoded slashes as separators."""
    template_parts = template.strip("/").split("/")
    path_parts = path.strip("/").split("/")
    return len(template_parts) == len(path_parts) and all(
        expected.startswith("{") and expected.endswith("}") or expected == actual
        for expected, actual in zip(template_parts, path_parts)
    )


def _read_spawns_processes(request: Request) -> bool:
    """Reads that launch local probes (doctor, detailed health) also need the token.

    A cross-site page can fire a simple GET at loopback with a valid Host and no
    Origin. It cannot read the answer, but it would still make the server spawn
    Blender, ffmpeg and GPU probes, so these reads are authenticated like writes.
    """
    if request.url.path == "/tool-manifest":
        # Even the plain discovery route can run probes when its readiness cache expires.
        return True
    if request.url.path == "/server-info":
        return True
    if request.url.path == "/health" and "detailed" in request.query_params:
        return True
    return any(
        operation.method == "GET"
        and operation.name in TOKEN_GATED_READS
        and _path_template_matches(operation.path, request.url.path)
        for operation in OPERATIONS
    )


def _settings_file_signature(path: Path | None) -> str | None:
    """Return an in-memory digest to detect settings changes without exposing contents."""
    if path is None:
        return None
    try:
        contents = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(contents).hexdigest()


def _decode_identity_path(value: str) -> Path | None:
    """Decode the ASCII URL-encoded path carried by the authenticated MCP client."""
    decoded = unquote(value)
    if decoded == "<built-in-defaults>":
        return None
    return Path(decoded).expanduser().resolve(strict=False)


def _same_resolved_path(left: Path | None, right: Path | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return os.path.normcase(os.path.normpath(str(left.resolve(strict=False)))) == os.path.normcase(
        os.path.normpath(str(right.resolve(strict=False)))
    )


def _asset_browser_cookie_value(token: str, project_id: str) -> str:
    """Mint a short-lived cookie bound to this loopback token and one project path."""
    expires_at = int(time.time()) + _ASSET_BROWSER_COOKIE_TTL_SECONDS
    bound_project = project_id.casefold() if os.name == "nt" else project_id
    payload = f"{expires_at}\n{bound_project}".encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    signature = hmac.new(token.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{encoded}.{signature}"


def _valid_asset_browser_cookie(request: Request, token: str) -> bool:
    """Accept the scoped browser cookie only for asset browser and preview GETs."""
    parts = request.url.path.split("/")
    if (
        request.method != "GET"
        or len(parts) != 5
        or parts[1] != "projects"
        or parts[3] != "assets"
        or parts[4] not in {"browser", "preview"}
    ):
        return False
    # ASGI scope.path is already percent-decoded; do not decode a literal percent
    # sequence a second time before comparing the project-bound cookie.
    project_id = parts[2]
    supplied = request.cookies.get(_ASSET_BROWSER_COOKIE, "")
    try:
        encoded, signature = supplied.rsplit(".", 1)
        payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8")
        expiry_text, bound_project = payload.split("\n", 1)
        expiry = int(expiry_text)
    except (ValueError, UnicodeError, binascii.Error):
        return False
    if re.fullmatch(r"[0-9a-f]{64}", signature) is None:
        return False
    expected_signature = hmac.new(
        token.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        return False
    now = int(time.time())
    if expiry < now or expiry > now + _ASSET_BROWSER_COOKIE_TTL_SECONDS + 5:
        return False
    requested_project = project_id.casefold() if os.name == "nt" else project_id
    return hmac.compare_digest(bound_project.encode("utf-8"), requested_project.encode("utf-8"))


def _validate_and_canonicalize_path_ids(
    context: Any,
    operation: Operation,
    data: dict[str, Any],
    deadline: float | None = None,
) -> None:
    """Reject aliases and canonicalize an existing project to its persisted identifier."""
    path_ids = [
        part[1:-1]
        for part in operation.path.split("/")
        if part.startswith("{") and part.endswith("}")
    ]
    # create_project has no path parameter, but its body field names the same root folder.
    if operation.name == "create_project" and "project_id" in data:
        path_ids.append("project_id")
    for field in path_ids:
        value = data.get(field)
        problem = _path_segment_problem(value)
        if problem is not None:
            raise ContainmentError(str(value), f"{field} {problem}")
        if context.root is None:
            continue
        if field == "project_id":
            try:
                project_path = context.root.resolve(value)
                project_exists = project_path.is_dir()
            except OSError as exc:
                raise ProjectStorageUnavailable(
                    f"project storage unavailable while reading {value!r}: {exc}"
                ) from exc
            if not project_exists:
                continue
            project_root = ProjectRoot(
                project_path,
                use_windows_share_delete_reads=context.settings.use_windows_share_delete_reads,
            )
            try:
                # Read the project head without taking ProjectStore.command's lock. A
                # cancel request's deadline begins before this validation, and project
                # work can hold that lock across copies and media checks.
                stored_project = ProjectStore(project_root)._read(Project, "project.json")
            except RecordNotFound:
                continue
            stored_id = stored_project.project_id
            stored_problem = _path_segment_problem(stored_id)
            if stored_problem is not None:
                raise ContainmentError(
                    str(stored_id), f"stored project_id {stored_problem}",
                )
            same_project_id = (
                stored_id.casefold() == value.casefold()
                if os.name == "nt"
                else stored_id == value
            )
            if not same_project_id:
                raise ContainmentError(
                    value,
                    "does not match the project_id recorded in project.json; "
                    "the project directory identity is inconsistent",
                )
            data[field] = stored_id
            continue
        if os.name == "nt":
            _canonicalize_existing_path_id(
                context, operation, data, field, value, deadline=deadline,
            )


def _canonicalize_existing_path_id(
    context: Any,
    operation: Operation,
    data: dict[str, Any],
    field: str,
    value: str,
    *,
    deadline: float | None = None,
) -> None:
    """Use the persisted spelling when a Windows path lookup found an existing id."""
    project_id = data.get("project_id")
    if not isinstance(project_id, str) or context.root is None:
        return
    project_path = context.root.resolve(project_id)
    if not project_path.is_dir():
        return
    project_root = ProjectRoot(
        project_path,
        use_windows_share_delete_reads=context.settings.use_windows_share_delete_reads,
    )
    if field == "job_id":
        data[field] = canonical_job_id(project_root, value)
        if operation.name in {"cancel_job", "cancel_h3_candidate"}:
            # Direct invoke callers skip HTTP path validation. Only reuse a lookup
            # made here for this exact project/job pair, never a wire-supplied flag.
            data["_canonical_job"] = (_CANONICAL_JOB_ID, project_id, data[field])
        return

    store = ProjectStore(project_root)
    episode_id = data.get("episode_id")
    entity_specs: dict[str, tuple[tuple[type[Any], str], ...]] = {
        "episode_id": ((Episode, "episode_id"),),
        "shot_id": ((Shot, "shot_id"),),
        "asset_id": ((Asset, "asset_id"),),
        "location_id": ((Location, "location_id"),),
        "camera_id": ((CameraProfile, "camera_id"),),
        "reference_id": ((Reference, "reference_id"),),
        "script_id": ((Script, "script_id"),),
        "candidate_id": ((H3Candidate, "candidate_id"),),
        "run_id": ((GenerationRun, "run_id"),),
        "turntable_run_id": ((GenerationRun, "run_id"),),
    }

    if field == "profile_name":
        if operation.name == "create_post_profile":
            entity_specs[field] = ((PostProfile, "name"),)
        elif operation.name == "create_audio_post_profile":
            entity_specs[field] = ((AudioPostProfile, "name"),)

    def canonicalize_from_store() -> None:
        for entity_type, id_field in entity_specs.get(field, ()):
            try:
                record = store.load(
                    entity_type,
                    value,
                    episode_id=episode_id if entity_type in {Shot, Script} else None,
                )
            except RecordNotFound:
                continue
            persisted = getattr(record, id_field, None)
            if isinstance(persisted, str) and persisted.casefold() == value.casefold():
                data[field] = persisted
                return

        if field == "output_id" and isinstance(episode_id, str):
            persisted = store.find_output_id_spelling(episode_id, value)
            if persisted is not None:
                data[field] = persisted
        elif field == "audio_review_id":
            directory = store._root.resolve("audio_reviews")
            if directory.is_dir():
                for path in directory.glob("*.json"):
                    persisted = path.stem
                    if persisted.casefold() != value.casefold():
                        continue
                    try:
                        review = read_audio_review(store, persisted)
                    except JobError:
                        # Canonicalization is only a path lookup. Let the operation
                        # itself read a corrupt record so its transport handler can
                        # report the artifact error with the established 422 response.
                        continue
                    stored_id = review.get("audio_review_id") if isinstance(review, dict) else None
                    if isinstance(stored_id, str) and stored_id.casefold() == value.casefold():
                        data[field] = stored_id
                    return

    if deadline is None:
        canonicalize_from_store()
    else:
        # Cancellation path IDs are read before dispatch. Carry the HTTP request's
        # budget into every ProjectStore lock taken during this validation pass.
        with store.command(deadline=deadline):
            canonicalize_from_store()
_REFERENCE_OPERATIONS = frozenset({
    "create_reference", "upload_reference", "list_references", "get_reference",
    "revise_reference", "remove_reference", "sample_references", "get_style_bible",
    "write_style_bible", "approve_style_bible",
})
_PROP_OPERATIONS = frozenset({
    "generate_prop_reference", "generate_prop_mesh", "render_prop_turntable",
    "register_prop", "generate_surface_maps", "get_prop_reference", "get_prop_turntable",
    "get_surface_map_preview", "create_texture_from_reference",
})


class _ScriptDraftPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: Script


class _ShotProposalPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shots: list[Shot] = Field(min_length=1)


def _annotate_recorded_review_failure(exc: Exception, review_id: str) -> None:
    """Keep the original failure type while identifying the persisted opinion."""
    message = f"{exc} (approving Review {review_id!r} was recorded and remains immutable)"
    if isinstance(exc, JobError):
        exc.message = message
    exc.args = (message,)


def _ensure_project_root_storage_readable(root: ProjectRoot) -> None:
    try:
        info = os.stat(root.path)
    except FileNotFoundError as exc:
        raise ProjectStorageUnavailable(
            f"project storage unavailable: configured project_root {root.path} does not exist"
        ) from exc
    except OSError as exc:
        raise ProjectStorageUnavailable(
            f"project storage unavailable at {root.path}: {exc}"
        ) from exc
    import stat
    if not stat.S_ISDIR(info.st_mode):
        raise ProjectStorageUnavailable(
            f"project storage unavailable: configured project_root {root.path} is not a directory"
        )


class OperationContext:
    """Runtime dependencies and the shared dispatcher used by HTTP and CLI."""

    def __init__(
        self,
        settings: Settings,
        root: ProjectRoot | None,
        *,
        job_queues: dict[str, JobQueue] | None = None,
        job_runner: JobRunner | None = None,
        actor: Literal["creator", "agent"] = "agent",
        instance_id: str | None = None,
        setup_status_provider: Callable[[Settings], dict[str, Any]] | None = None,
        setup_status_stage_provider: Callable[[Settings, Sequence[str]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.settings = settings
        self.setup_status_provider = (
            get_setup_status if setup_status_provider is None else setup_status_provider
        )
        if setup_status_stage_provider is not None:
            self.setup_status_stage_provider = setup_status_stage_provider
        elif setup_status_provider is None or setup_status_provider is get_setup_status:
            self.setup_status_stage_provider = get_setup_status_for_stages
        else:
            # Preserve provider injection for tests and embedders. The production default
            # above uses the per-stage entry point and never probes unrelated runtimes.
            def injected_stage_status(
                candidate: Settings, stage_ids: Sequence[str],
            ) -> list[dict[str, Any]]:
                requested = set(stage_ids)
                status = self.setup_status_provider(candidate)
                return [
                    row for row in status.get("stages", [])
                    if isinstance(row, dict) and row.get("stage") in requested
                ]

            self.setup_status_stage_provider = injected_stage_status
        self._setup_status_lock = threading.Lock()
        self._setup_status_snapshot: tuple[str, float, dict[str, Any]] | None = None
        self._setup_status_stage_expiries: dict[str, float] = {}
        self._setup_status_is_complete = False
        self.root = root
        self.actor = actor
        self.instance_id = instance_id
        self.job_queues = job_queues or {}
        self._runtime: _DefaultRuntime | None = None
        if job_runner is None and root is not None:
            runtime = _DefaultRuntime(settings, root)
            self._runtime = runtime
            job_runner = JobRunner(
                lambda project_id: ProjectStore(runtime.project_root(project_id)), settings,
                queue_for=runtime, adapters=runtime.registry,
            )
        self.job_runner = job_runner
        #: Projects this context has already reconciled; later operations skip the call.
        self._reconciled_projects: set[str] = set()

    def manifest_setup_status(self, settings: Settings, *, refresh: bool = False) -> dict[str, Any]:
        """Share readiness probes across manifest requests; explicit setup_status refreshes them."""
        with self._setup_status_lock:
            # Serialized public settings capture even in-place changes to nested stage choices.
            # External changes (e.g. a newly installed runtime) are picked up after the TTL.
            key = settings.model_dump_json()
            cached = self._setup_status_snapshot
            now = time.monotonic()
            if not refresh and cached is not None and cached[0] == key and self._setup_status_is_complete:
                stages = [
                    row.get("stage") for row in cached[2].get("stages", [])
                    if isinstance(row, dict) and isinstance(row.get("stage"), str)
                ]
                if all(
                    self._setup_status_stage_expiries.get(stage, 0.0) > now
                    for stage in stages
                ):
                    return cached[2]
            self._setup_status_snapshot = None
            self._setup_status_stage_expiries = {}
            self._setup_status_is_complete = False
            status = self.setup_status_provider(settings)
            expires = time.monotonic() + _MANIFEST_SETUP_STATUS_TTL_SECONDS
            self._setup_status_stage_expiries = {
                row["stage"]: expires
                for row in status.get("stages", [])
                if isinstance(row, dict) and isinstance(row.get("stage"), str)
            }
            self._setup_status_is_complete = True
            self._setup_status_snapshot = (key, expires, status)
            return status

    def refresh_setup_stages(
        self, settings: Settings, stage_ids: Sequence[str],
    ) -> dict[str, Any]:
        """Freshly check selected stages and merge only those rows into the manifest cache."""
        with self._setup_status_lock:
            key = settings.model_dump_json()
            cached = self._setup_status_snapshot
            if cached is not None and cached[0] == key:
                status = {**cached[2]}
                stage_rows = {
                    row.get("stage"): dict(row)
                    for row in status.get("stages", [])
                    if isinstance(row, dict) and isinstance(row.get("stage"), str)
                }
            else:
                status = {"stages": []}
                stage_rows = {}
                self._setup_status_stage_expiries = {}
                self._setup_status_is_complete = False

            requested = tuple(dict.fromkeys(stage_ids))
            rows = self.setup_status_stage_provider(settings, requested) if requested else []
            provided = {
                row["stage"]: dict(row)
                for row in rows
                if isinstance(row, dict) and isinstance(row.get("stage"), str)
            }
            expires = time.monotonic() + _MANIFEST_SETUP_STATUS_TTL_SECONDS
            for stage_id in requested:
                row = provided.get(stage_id)
                if row is None:
                    row = {
                        "stage": stage_id,
                        "status": "misconfigured",
                        "reason": "setup status did not report this stage",
                        "next_step": f"Call pipeline_setup_status and configure {stage_id}.",
                    }
                stage_rows[stage_id] = row
                self._setup_status_stage_expiries[stage_id] = expires

            status["stages"] = list(stage_rows.values())
            self._setup_status_snapshot = (
                key,
                min(self._setup_status_stage_expiries.values(), default=expires),
                status,
            )
            return status

    def cached_manifest_setup_status(self, settings: Settings) -> dict[str, Any]:
        """Return the current snapshot without probing, for an operation with no stage gate."""
        with self._setup_status_lock:
            cached = self._setup_status_snapshot
            if cached is not None and cached[0] == settings.model_dump_json():
                return cached[2]
            return {"stages": []}

    def _project_root(self, project_id: str, *, create: bool = False) -> ProjectRoot:
        if self.root is None:
            raise RuntimeError("project root is not configured")
        _ensure_project_root_storage_readable(self.root)
        resolved = self.root.resolve(project_id)
        if create:
            self.root.make_dir(project_id)
        else:
            try:
                info = os.stat(resolved)
            except FileNotFoundError as exc:
                # The volume may have disappeared after the first root check.
                _ensure_project_root_storage_readable(self.root)
                raise RecordNotFound(f"project {project_id!r} does not exist") from exc
            except OSError as exc:
                raise ProjectStorageUnavailable(
                    f"project storage unavailable for {project_id!r}: {exc}"
                ) from exc
            import stat
            if not stat.S_ISDIR(info.st_mode):
                raise RecordNotFound(f"project {project_id!r} does not exist")
        return ProjectRoot(
            resolved,
            use_windows_share_delete_reads=self.settings.use_windows_share_delete_reads,
        )

    def _store(self, project_id: str, *, create: bool = False) -> ProjectStore:
        return ProjectStore(self._project_root(project_id, create=create))

    def _require_location_build_ready(self) -> None:
        status_rows = self.setup_status_stage_provider(
            self.settings, ("blender", "location_sandbox"),
        )
        rows = {
            row.get("stage"): row
            for row in status_rows
            if isinstance(row, dict)
        }
        blockers = []
        for stage in ("blender", "location_sandbox"):
            row = rows.get(stage)
            if row is None or row.get("status") not in {"ready", "unverified"}:
                reason = row.get("reason", "readiness status is unavailable") if row else "readiness status is unavailable"
                next_step = row.get("next_step", "") if row else ""
                if stage == "location_sandbox" and "unavailable on this platform" in reason.lower():
                    reason = f"sandbox unavailable on this platform: {reason}"
                blockers.append(f"{stage}: {reason}" + (f" Next step: {next_step}" if next_step else ""))
        if blockers:
            raise AdapterRequestInvalid(
                "build_location cannot be queued because its required stages are not ready. "
                + " ".join(blockers)
            )

    def ensure_project_reconciled(self, operation: str, data: dict[str, Any]) -> None:
        """Reconcile an existing project once per process before its first mutation.

        Reconciliation fails dead jobs, moves Shots and deletes orphan runtimes, so it
        runs ahead of ordinary mutating operations which the HTTP surface authenticates;
        reads stay side-effect free because they need no token. Cancellation routes skip
        whole-project reconciliation and use JobRunner.cancel's bounded per-job checks.
        Reconciliation can wait on job locks, so the HTTP surface calls it from a worker
        thread before other mutations; afterwards it is a cheap no-op.
        """
        project_id = data.get("project_id")
        ensure_reconciled = getattr(self.job_runner, "ensure_project_reconciled", None)
        declared = next((item for item in OPERATIONS if item.name == operation), None)
        if (declared is None
                or not declared.mutating
                or (declared.creator_only
                    and self.actor == "agent"
                    and not self.settings.approvals.agent_may_approve)
                # JobRunner.cancel has its own owner checks and bounded untracked-self
                # recovery. Whole-project reconciliation can wait on unrelated job
                # locks, so cancellation routes leave it to the explicit reconcile API.
                or operation in {
                    "create_project", "reconcile_jobs", "cancel_job", "cancel_h3_candidate",
                }
                or not isinstance(project_id, str)
                or not callable(ensure_reconciled)
                or self.root is None):
            return
        if project_id in self._reconciled_projects:
            project_path = self.root.resolve(project_id)
            if project_path.is_dir() and ProjectStore.has_pending_temp_cleanup(project_path):
                project_root = ProjectRoot(
                    project_path,
                    use_windows_share_delete_reads=self.settings.use_windows_share_delete_reads,
                )
                ProjectStore(project_root).cleanup_stale_temp_files(blocking=False)
            return
        project_path = self.root.resolve(project_id)
        if not project_path.is_dir():
            return
        project_root = ProjectRoot(
            project_path,
            use_windows_share_delete_reads=self.settings.use_windows_share_delete_reads,
        )
        if project_root.resolve("project.json").is_file():
            ensure_reconciled(project_id, store=ProjectStore(project_root))
            self._reconciled_projects.add(project_id)

    def _retained_gpu_slots_status(self) -> list[dict[str, Any]]:
        queues: list[JobQueue] = list(getattr(self, "job_queues", {}).values())
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            queue_for = getattr(self.job_runner, "queue_for", None)
            if isinstance(queue_for, _DefaultRuntime):
                runtime = queue_for
        if runtime is not None:
            queues.extend(getattr(runtime, "_queues", {}).copy().values())
        retained = list_retained_gpu_slots(
            self.root.path if self.root is not None else None,
            additional_roots=(queue.root.path for queue in queues),
        )
        seen_jobs = {entry.get("job_id") for entry in retained}
        for queue in queues:
            slot = getattr(getattr(queue, "lease", None), "execution_slot", None)
            retained_info = getattr(slot, "retained_info", None)
            info = retained_info() if callable(retained_info) else None
            if info is not None and info.get("job_id") not in seen_jobs:
                retained.append(info)
                seen_jobs.add(info.get("job_id"))
        return retained

    def invoke(self, operation: str, data: dict[str, Any]) -> Any:
        declared = next((item for item in OPERATIONS if item.name == operation), None)
        if (
            declared is not None
            and declared.creator_only
            and self.actor == "agent"
            and not self.settings.approvals.agent_may_approve
        ):
            raise CreatorOnly()
        self.ensure_project_reconciled(operation, data)
        if operation == "health":
            lifetime = job_session_lifetime_status()
            retained_slots = self._retained_gpu_slots_status()
            slot_retained = bool(retained_slots)
            if data.get("detailed"):
                report = run_doctor(
                    self.settings,
                    deep=False,
                    include_pins=bool(data.get("include_pins", False)),
                )
                payload = {
                    "service": "shotwright",
                    **report,
                    **lifetime,
                    "gpu_slot_retained": slot_retained,
                    "retained_gpu_slots": retained_slots,
                }
                if slot_retained and payload.get("status") == "ok":
                    payload["status"] = "degraded"
                return payload
            return {
                "service": "shotwright",
                "status": "degraded" if slot_retained else "ok",
                "instance_id": self.instance_id,
                **lifetime,
                "gpu_slot_retained": slot_retained,
                "retained_gpu_slots": retained_slots,
            }
        if operation == "doctor":
            return run_doctor(
                self.settings,
                deep=bool(data.get("deep", False)),
                include_pins=bool(data.get("include_pins", False)),
            )
        if operation == "setup_status":
            return self.manifest_setup_status(self.settings, refresh=True)
        if operation == "get_location_build_report":
            return get_location_build_report(
                self._store(data["project_id"]),
                location_id=data["location_id"],
                run_id=data["run_id"],
                detail=data.get("detail", "summary"),
                include_logs=bool(data.get("include_logs", False)),
                objects_offset=int(data.get("objects_offset", 0)),
                objects_limit=int(data.get("objects_limit", 50)),
            )
        if operation == "generate_episode_sound":
            store = self._store(data["project_id"])
            store.load(Project)
            request = EpisodeSoundRequest.model_validate({
                key: value for key, value in data.items() if key != "project_id"
            })
            return generate_episode_sound(store, request).model_dump(mode="json")
        if operation in _REFERENCE_OPERATIONS:
            return self._reference_operation(operation, data)
        if operation in _PROP_OPERATIONS:
            return self._prop_operation(operation, data)
        if operation == "create_project":
            project = Project.model_validate(data)
            store = self._store(project.project_id, create=True)
            created = create_project(store, project)
            return created.model_dump(mode="json")
        if operation == "list_projects":
            _ensure_project_root_storage_readable(self.root)
            projects = []
            try:
                entries = sorted(self.root.path.iterdir(), key=lambda item: item.name)
            except OSError as exc:
                raise ProjectStorageUnavailable(
                    f"project storage unavailable at {self.root.path}: {exc}"
                ) from exc
            for path in entries:
                try:
                    contained = self.root.resolve(path.name)
                    if not contained.is_dir():
                        continue
                    projects.append(
                        ProjectStore(
                            ProjectRoot(
                                contained,
                                use_windows_share_delete_reads=self.settings.use_windows_share_delete_reads,
                            )
                        ).load(Project).model_dump(mode="json")
                    )
                except RecordNotFound:
                    continue
            return projects
        if operation == "load_project":
            return self._store(data["project_id"]).load(Project).model_dump(mode="json")
        if operation == "install_default_overlay_font":
            return install_default_overlay_font(self._store(data["project_id"]))
        if operation == "create_camera_profile":
            store = self._store(data["project_id"])
            with store._store_lock():
                created = create_camera_profile_from_base(
                    store,
                    data["camera_id"],
                    profile_name=data["profile_name"],
                    based_on=data.get("based_on"),
                    overrides=data.get("overrides", {}),
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                _, token = store.load_with_version(CameraProfile, data["camera_id"])
            return _entity_head(created.profile, token) | {"overlay_fit": created.overlay_fit}
        if operation == "create_post_profile":
            profile = PostProfile.model_validate(data["post_profile"])
            _require_path_match(data, "profile_name", profile.name)
            created = create_post_profile(self._store(data["project_id"]), profile)
            return created.model_dump(mode="json")
        if operation == "create_audio_post_profile":
            creation = AudioPostProfileCreation.model_validate(
                {"audio_post_profile": data["audio_post_profile"]})
            profile = creation.audio_post_profile
            _require_path_match(data, "profile_name", profile.name)
            created = create_audio_post_profile(
                self._store(data["project_id"]), profile,
                ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
            )
            return created.model_dump(mode="json")
        if operation == "create_episode":
            episode = Episode.model_validate(data["episode"])
            _require_path_match(data, "project_id", episode.project_id)
            store = self._store(data["project_id"])
            with store._store_lock():
                created = create_episode(
                    store,
                    episode,
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                _, token = store.load_with_version(Episode, created.episode_id)
            return _entity_head(created, token)
        if operation == "create_location":
            source_info, source_fields = _location_script_source(
                self._store(data["project_id"]),
                target_location_id=data["location"]["location_id"],
                source_location_id=data.get("script_source_location_id"),
                source_version=data.get("script_source_version"),
            )
            location_payload = data["location"]
            location_fields = {**source_fields, **location_payload}
            if data.get("script_patch") is not None:
                source_script = source_fields.get("build_script")
                if not isinstance(source_script, str):
                    raise PatchRequestError("script_patch requires a copied source build_script")
                location_fields["build_script"] = _apply_location_script_patch(
                    source_script, data["script_patch"],
                )
            location = Location.model_validate(location_fields)
            _require_path_match(data, "location_id", location.location_id)
            store = self._store(data["project_id"])
            with store._store_lock():
                created = create_location(store, location)
                _, token = store.load_with_version(Location, created.location_id)
            response = _summarize_location_response(created, expected_version=token)
            if source_info is not None:
                response["script_source"] = source_info
            return response
        if operation == "get_location":
            location, token = self._store(data["project_id"]).load_with_version(
                Location, data["location_id"],
            )
            payload = _summarize_location_response(
                location,
                expected_version=token,
                include_script_source_metadata=True,
            )
            if data.get("include_script"):
                payload["build_script"] = location.build_script
            return payload
        if operation == "get_episode":
            store = self._store(data["project_id"])
            episode, episode_token = store.load_with_version(Episode, data["episode_id"])
            scripts: list[tuple[Script, int]] = []
            for script_id in store.ids(Script, episode_id=episode.episode_id):
                scripts.append(store.load_with_version(
                    Script, script_id, episode_id=episode.episode_id,
                ))
            from orchestrator.service.timeline import _script_ordered_shot_ids
            ordered_shot_ids = _script_ordered_shot_ids(
                episode.shot_ids, [script for script, _token in scripts],
                episode_id=episode.episode_id,
            )
            shot_order = {shot_id: index for index, shot_id in enumerate(ordered_shot_ids)}
            script_heads = []
            for script, token in scripts:
                linked_order = [
                    shot_order[shot_id]
                    for shot_id in script.beat_to_shot.values()
                    if shot_id in shot_order
                ]
                script_heads.append((
                    min(linked_order, default=len(shot_order)), script.script_id,
                    {
                        "script_id": script.script_id,
                        "version": script.version,
                        "logline": script.logline,
                        "expected_version": token,
                    },
                ))
            shot_heads = []
            for shot_id in ordered_shot_ids:
                shot, token = store.load_with_version(
                    Shot, shot_id, episode_id=episode.episode_id,
                )
                latest_visual_id = store.latest_visual_shot_output_id(
                    shot_id, episode_id=episode.episode_id,
                )
                shot_heads.append({
                    "shot_id": shot.shot_id,
                    "version": shot.version,
                    "narrative_beat": shot.narrative_beat,
                    "duration_sec": shot.duration_sec,
                    "location_id": shot.location_id,
                    "camera_profile": shot.camera_profile,
                    "status": shot.status.value,
                    "latest_output_id": latest_visual_id,
                    "expected_version": token,
                })
            script_heads.sort(key=lambda item: (item[0], item[1]))
            return {
                "episode": _entity_head(episode, episode_token),
                "scripts": [item[2] for item in script_heads],
                "shots": shot_heads,
            }
        if operation == "get_script":
            script, token = self._store(data["project_id"]).load_with_version(
                Script, data["script_id"], episode_id=data["episode_id"],
            )
            return _entity_head(script, token)
        if operation == "get_shot":
            store = self._store(data["project_id"])
            shot, token = store.load_with_version(
                Shot, data["shot_id"], episode_id=data["episode_id"],
            )
            camera_profile, camera_token = store.load_with_version(
                CameraProfile, shot.camera_profile,
            )
            location_head = None
            if shot.location_id is not None:
                location, location_token = store.load_with_version(Location, shot.location_id)
                location_head = {
                    "location_id": location.location_id,
                    "version": location.version,
                    "expected_version": location_token,
                }
            return {
                "shot": _entity_head(shot, token),
                "camera_profile": {
                    "camera_id": camera_profile.camera_id,
                    "version": camera_profile.version,
                    "expected_version": camera_token,
                },
                "location": location_head,
            }
        if operation == "get_camera_profile":
            store = self._store(data["project_id"])
            camera_id = data.get("camera_id")
            if camera_id is not None:
                profile, token = store.load_with_version(CameraProfile, camera_id)
                return _entity_head(profile, token)
            profiles = []
            for profile_id in store.ids(CameraProfile):
                profile, token = store.load_with_version(CameraProfile, profile_id)
                profiles.append({
                    "camera_id": profile.camera_id,
                    "profile_name": profile.profile_name,
                    "version": profile.version,
                    "camera_mode": profile.camera_mode,
                    "camera_position": profile.camera_position,
                    "camera_target": profile.camera_target,
                    "field_of_view_mm": profile.field_of_view_mm,
                    "depth_of_field": profile.depth_of_field,
                    "focus_distance_m": profile.focus_distance_m,
                    "exposure_ev": profile.exposure_ev,
                    "expected_version": token,
                })
            return {"profiles": profiles}
        if operation == "revise_location":
            store = self._store(data["project_id"])
            head, current_token = store.load_with_version(Location, data["location_id"])
            if current_token != data["expected_version"]:
                raise VersionConflict(
                    f"locations/{data['location_id']}",
                    data["expected_version"],
                    current_token,
                    head,
                )
            source_info, source_fields = _location_script_source(
                store,
                target_location_id=data["location_id"],
                source_location_id=data.get("script_source_location_id"),
                source_version=data.get("script_source_version"),
            )
            explicit_payload = (
                data["changes"] if data.get("changes") is not None
                else (data.get("location") or {})
            )
            _prepare_revision_script_source(
                head, source_info, source_fields, explicit_payload,
            )
            placement_edits = data.get("placement_edits")
            placement_additions = data.get("placement_additions")
            placement_removals = data.get("placement_removals")
            has_placement_ops = any(value is not None for value in (
                placement_edits, placement_additions, placement_removals,
            ))

            if data.get("script_patch") is not None:
                revised_script = source_fields.get("build_script", head.build_script)
                revised_script = _apply_location_script_patch(revised_script, data["script_patch"])
                changes = {**source_fields, "build_script": revised_script}
                with store._store_lock():
                    result = revise_location_fields(
                        store,
                        data["location_id"],
                        changes=changes,
                        expected_version=data["expected_version"],
                    )
                    current, token = store.load_with_version(Location, data["location_id"])
                response = _location_revision_response(
                    head, current, token, result, placement_indexes=(),
                )
                _attach_revision_script_source(
                    response, source_info, head, current, explicit_payload,
                )
                return response

            if has_placement_ops:
                placements = _apply_location_placement_edits(
                    store,
                    head,
                    edits=placement_edits or [],
                    additions=placement_additions or [],
                    removals=placement_removals or [],
                )
                changes = {**source_fields, **dict(data.get("changes") or {})}
                changes["placements"] = placements
                with store._store_lock():
                    result = revise_location_fields(
                        store,
                        data["location_id"],
                        changes=changes,
                        expected_version=data["expected_version"],
                    )
                    current, token = store.load_with_version(Location, data["location_id"])
                indexes = _location_placement_edit_indexes(
                    head, current,
                    edits=placement_edits or [],
                    additions=placement_additions or [],
                    removals=placement_removals or [],
                )
                response = _location_revision_response(
                    head, current, token, result, placement_indexes=indexes,
                )
                _attach_revision_script_source(
                    response, source_info, head, current, explicit_payload,
                )
                return response

            if data.get("changes") is not None or (
                source_info is not None and data.get("location") is None
            ):
                changes = {**source_fields, **dict(data.get("changes") or {})}
                with store._store_lock():
                    result = revise_location_fields(
                        store,
                        data["location_id"],
                        changes=changes,
                        expected_version=data["expected_version"],
                    )
                    current, token = store.load_with_version(Location, data["location_id"])
                response = _location_revision_response(
                    head,
                    current,
                    token,
                    result,
                    placement_indexes=_location_placement_edit_indexes(
                        head, current, replacement="placements" in changes,
                    ),
                )
                _attach_revision_script_source(
                    response, source_info, head, current, explicit_payload,
                )
                return response

            raw_location = {**source_fields, **dict(data["location"])}
            if "location_id" in raw_location:
                _require_path_match(
                    {"location_id": raw_location["location_id"]},
                    "location_id",
                    data["location_id"],
                )
            else:
                raw_location["location_id"] = data["location_id"]
            head, current_token = store.load_with_version(Location, data["location_id"])
            if current_token != data["expected_version"]:
                raise VersionConflict(
                    f"locations/{data['location_id']}",
                    data["expected_version"],
                    current_token,
                    head,
                )
            supplied_version = raw_location.get("version")
            supplied_supersedes = raw_location.get("supersedes")
            version_is_current = type(supplied_version) is int and supplied_version == head.version
            version_is_next = type(supplied_version) is int and supplied_version == head.version + 1
            has_version = "version" in raw_location
            has_supersedes = "supersedes" in raw_location
            if has_version and not (version_is_current or version_is_next):
                raise PatchRequestError(
                    f"server-managed Location field 'version' must be omitted or equal the "
                    f"current head ({head.version}) or its next version ({head.version + 1})"
                )
            if has_supersedes:
                if has_version and version_is_current:
                    supersedes_matches = (
                        supplied_supersedes == head.supersedes
                        and (supplied_supersedes is None or type(supplied_supersedes) is int)
                    )
                    expected_supersedes = (
                        f"the current head's supersedes ({head.supersedes!r})"
                    )
                else:
                    supersedes_matches = (
                        type(supplied_supersedes) is int
                        and supplied_supersedes == head.version
                    )
                    expected_supersedes = f"the current head version ({head.version})"
                if not supersedes_matches:
                    raise PatchRequestError(
                        f"server-managed Location field 'supersedes' must be omitted or equal "
                        f"{expected_supersedes}"
                    )
            for key in LOCATION_SERVER_MANAGED_KEYS:
                if key not in raw_location:
                    continue
                if key not in {"location_id", "version", "supersedes"} and raw_location[key] != getattr(head, key):
                    raise PatchRequestError(
                        f"server-managed Location field {key!r} must be omitted or match the "
                        "current head; send mutable fields in `changes`"
                    )
                raw_location.pop(key)
            with store._store_lock():
                result = revise_location_fields(
                    store,
                    data["location_id"],
                    changes=raw_location,
                    expected_version=data["expected_version"],
                )
                current, token = store.load_with_version(Location, data["location_id"])
            placement_indexes = _location_placement_edit_indexes(
                head, current, replacement="placements" in raw_location,
            )
            response = _location_revision_response(
                head, current, token, result, placement_indexes=placement_indexes,
            )
            _attach_revision_script_source(
                response, source_info, head, current, explicit_payload,
            )
            return response
        if operation == "draft_script":
            script = _ScriptDraftPayload.model_validate({"script": data["script"]}).script
            _require_path_match(data, "episode_id", script.episode_id)
            store = self._store(data["project_id"])
            with store._store_lock():
                created = draft_script(
                    store,
                    script,
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                _, token = store.load_with_version(
                    Script, created.script_id, episode_id=created.episode_id,
                )
            beat_ids = {beat.beat_id for beat in created.beats}
            scene_ids = {
                scene.location_id if isinstance(scene, Location) else scene.reuse_location_id
                for scene in created.scenes
            }
            missing: list[str] = []
            if not created.beats:
                missing.append("beats")
            if not created.beats or set(created.beat_to_shot) != beat_ids:
                missing.append("a beat_to_shot mapping for every beat")
            if not created.beats or any(beat.scene_direction is None for beat in created.beats):
                missing.append("a structured scene_direction for every beat")
            if any(
                beat.scene_direction is not None
                and beat.scene_direction.location_id not in scene_ids
                for beat in created.beats
            ):
                missing.append("a Location blueprint or reuse reference for each directed Location")
            note = (
                "Still needed for derive_script_scene_plan: " + "; ".join(missing)
                + ". Also send expected_version, expected_episode_version, "
                "expected_shot_versions, and expected_location_versions."
                if missing else
                "Ready for derive_script_scene_plan when you send expected_version, "
                "expected_episode_version, expected_shot_versions, and expected_location_versions."
            )
            return _entity_head(created, token) | {"note": note}
        if operation == "propose_shots":
            shots = _ShotProposalPayload.model_validate({"shots": data["shots"]}).shots
            for shot in shots:
                _require_path_match(data, "episode_id", shot.episode_id)
            store = self._store(data["project_id"])
            with store._store_lock():
                created = propose_shots(
                    store,
                    shots,
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                heads = [
                    _entity_head(shot, store.load_with_version(
                        Shot, shot.shot_id, episode_id=shot.episode_id,
                    )[1])
                    for shot in created
                ]
            return heads
        if operation == "revise_script":
            store = self._store(data["project_id"])
            with store._store_lock():
                result = revise_script_fields(
                    store,
                    data["episode_id"],
                    data["script_id"],
                    changes=data["changes"],
                    expected_version=data["expected_version"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                _, token = store.load_with_version(
                    Script, result.script.script_id, episode_id=result.script.episode_id,
                )
            return {"script": _entity_head(result.script, token), "invalidated": list(result)}
        if operation == "revise_shot":
            store = self._store(data["project_id"])
            with store._store_lock():
                revised = revise_shot_fields(
                    store,
                    data["episode_id"],
                    data["shot_id"],
                    changes=data["changes"],
                    expected_version=data["expected_version"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                _, token = store.load_with_version(
                    Shot, revised.shot_id, episode_id=revised.episode_id,
                )
            return _entity_head(revised, token)
        if operation == "derive_script_scene_plan":
            from orchestrator.service.script_authoring import derive_script_scene_plan
            return derive_script_scene_plan(
                self._store(data["project_id"]),
                episode_id=data["episode_id"],
                script_id=data["script_id"],
                expected_version=data["expected_version"],
                expected_episode_version=data["expected_episode_version"],
                expected_shot_versions=data["expected_shot_versions"],
                expected_location_versions=data["expected_location_versions"],
                ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
            )
        if operation == "list_episode_credits":
            from orchestrator.service.credits import collect_episode_credits
            return collect_episode_credits(
                self._store(data["project_id"]), episode_id=data["episode_id"]
            )
        if operation == "record_review":
            review = record_review(
                self._store(data["project_id"]),
                target_kind=data["target_kind"],
                target_id=data["target_id"],
                target_version=data["target_version"],
                episode_id=data.get("episode_id"),
                actor=self.actor,
                approval_state=ShotStatus(data["approval_state"]),
                comment=data.get("comment", ""),
            )
            return review.model_dump(mode="json")
        if operation == "list_reviews":
            reviews = self._store(data["project_id"]).list_reviews()
            return [
                review.model_dump(mode="json")
                for review in reviews
                if (data.get("target_kind") is None or review.target_kind == data["target_kind"])
                and (data.get("target_id") is None or review.target_id == data["target_id"])
                and (data.get("episode_id") is None or review.episode_id == data["episode_id"])
            ]
        if operation == "approve_framing":
            store = self._store(data["project_id"])
            review_id = data.get("review_id")
            recorded_review = None
            if review_id is None:
                shot = store.load(Shot, data["shot_id"], episode_id=data["episode_id"])
                recorded_review = record_review(
                    store,
                    target_kind="framing",
                    target_id=data["shot_id"],
                    target_version=shot.version,
                    episode_id=data["episode_id"],
                    actor=self.actor,
                    approval_state=ShotStatus.APPROVED,
                    comment=data.get("comment", ""),
                )
                review_id = recorded_review.review_id
            try:
                shot = approve_framing(
                    store,
                    data["shot_id"],
                    episode_id=data["episode_id"],
                    review_id=review_id,
                    expected_version=data["expected_version"],
                    agent_may_approve=self.settings.approvals.agent_may_approve,
                )
            except Exception as exc:
                if recorded_review is not None:
                    _annotate_recorded_review_failure(exc, recorded_review.review_id)
                raise
            return shot.model_dump(mode="json")
        if operation == "approve_shot":
            store = self._store(data["project_id"])
            review_id = data.get("review_id")
            recorded_review = None
            if review_id is None:
                shot = store.load(Shot, data["shot_id"], episode_id=data["episode_id"])
                recorded_review = record_review(
                    store,
                    target_kind="shot",
                    target_id=data["shot_id"],
                    target_version=shot.version,
                    episode_id=data["episode_id"],
                    actor=self.actor,
                    approval_state=ShotStatus.APPROVED,
                    comment=data.get("comment", ""),
                )
                review_id = recorded_review.review_id
            try:
                shot = approve_shot(
                    store,
                    data["shot_id"],
                    episode_id=data["episode_id"],
                    review_id=review_id,
                    expected_version=data["expected_version"],
                    agent_may_approve=self.settings.approvals.agent_may_approve,
                )
            except Exception as exc:
                if recorded_review is not None:
                    _annotate_recorded_review_failure(exc, recorded_review.review_id)
                raise
            return shot.model_dump(mode="json")
        if operation == "approve_cut":
            store = self._store(data["project_id"])
            review_id = data.get("review_id")
            recorded_review = None
            if review_id is None:
                episode_id = data["episode_id"]
                cut = next(
                    (row for row in store.list_episode_outputs(episode_id)
                     if row.output_id == data["cut_output_id"]),
                    None,
                )
                if cut is None:
                    raise RecordNotFound(
                        f"Episode {episode_id!r} has no cut output {data['cut_output_id']!r}"
                    )
                recorded_review = record_review(
                    store,
                    target_kind="episode_cut",
                    target_id=episode_id,
                    target_version=cut.timeline_store_version,
                    episode_id=episode_id,
                    actor=self.actor,
                    approval_state=ShotStatus.APPROVED,
                    comment=data.get("comment", ""),
                )
                review_id = recorded_review.review_id
            try:
                episode = approve_episode(
                    store,
                    data["episode_id"],
                    cut_output_id=data["cut_output_id"],
                    review_id=review_id,
                    expected_version=data["expected_version"],
                    agent_may_approve=self.settings.approvals.agent_may_approve,
                )
            except Exception as exc:
                if recorded_review is not None:
                    _annotate_recorded_review_failure(exc, recorded_review.review_id)
                raise
            return episode.model_dump(mode="json")
        if operation == "resume_invalidations":
            resumed = resume_invalidations(self._store(data["project_id"]))
            return {"resumed": list(resumed)}
        if operation == "revise_camera_profile":
            store = self._store(data["project_id"])
            with store._store_lock():
                invalidated = revise_camera_profile_fields(
                    store,
                    data["camera_id"],
                    changes=data["changes"],
                    expected_version=data["expected_version"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                _, token = store.load_with_version(CameraProfile, data["camera_id"])
            return {
                "camera_profile": _entity_head(invalidated.camera_profile, token),
                "invalidated": list(invalidated),
                "overlay_fit": invalidated.overlay_fit,
            }
        if operation == "cancel_job":
            if self.job_runner is None:
                raise RuntimeError("default JobRunner was not configured")
            store = self._store(data["project_id"])
            previous = read_job_record(store._root, data["job_id"])
            cancel_deadline = data.get("_cancel_deadline")
            if not isinstance(cancel_deadline, (int, float)) or isinstance(cancel_deadline, bool):
                cancel_deadline = time.monotonic() + _CANCEL_WAIT_TIMEOUT_SECONDS
            job = self.job_runner.cancel(
                data["project_id"], data["job_id"],
                wait_timeout=_CANCEL_WAIT_TIMEOUT_SECONDS,
                deadline=float(cancel_deadline),
                job_id_is_canonical=data.get("_canonical_job") == (
                    _CANONICAL_JOB_ID, data["project_id"], data["job_id"],
                ),
            )
            if getattr(job, "current_phase", None) == "finalizing":
                return {
                    "job_id": job.job_id, "state": job.state,
                    "current_phase": job.current_phase, "cancellation_requested": False,
                }
            requested = (
                (previous is not None and previous.get("state") not in TERMINAL_STATES)
                or (previous is None and job.state not in TERMINAL_STATES)
            )
            if job.state == "completed":
                requested = False
            return {
                "job_id": job.job_id,
                "state": job.state,
                "cancellation_requested": requested,
            }
        if operation == "list_shot_outputs":
            outputs = self._store(data["project_id"]).list_shot_outputs(
                data["shot_id"],
                episode_id=data["episode_id"],
                record_version=data.get("record_version"),
                kind=data.get("kind"),
                latest=data.get("latest", False),
            )
            return [output.model_dump(mode="json") for output in outputs]
        if operation == "register_external_master":
            body = MasterImportBody.model_validate({
                key: value for key, value in data.items()
                if key in MasterImportBody.model_fields
            })
            output, token = register_external_master(
                self._store(data["project_id"]), episode_id=data["episode_id"],
                shot_id=data["shot_id"], body=body,
                ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
            )
            return {"output": output.model_dump(mode="json"), "output_version": token}
        if operation == "list_cuts":
            outputs = self._store(data["project_id"]).list_episode_outputs(data["episode_id"])
            return [output.model_dump(mode="json") for output in outputs]
        if operation == "inspect_output":
            at_sec = data.get("at_sec", 0.0)
            valid_at_sec = False
            if not isinstance(at_sec, bool) and isinstance(at_sec, (int, float)):
                try:
                    valid_at_sec = math.isfinite(at_sec) and at_sec >= 0
                except OverflowError:
                    valid_at_sec = False
            if not valid_at_sec:
                raise OutputInspectionInvalid("at_sec must be finite and greater than or equal to zero")
            try:
                return inspect_project_output(
                    self._store(data["project_id"]),
                    episode_id=data["episode_id"],
                    output_id=data["output_id"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                    at_sec=float(at_sec),
                )
            except FrameUnavailable as exc:
                raise OutputInspectionInvalid(str(exc)) from exc
        if operation == "contact_sheet":
            try:
                return build_contact_sheet(
                    self._store(data["project_id"]),
                    episode_id=data["episode_id"],
                    output_id=data["output_id"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                    frames=data.get("frames", 9),
                    times=data.get("times"),
                    mode=data.get("mode", "frames"),
                )
            except PerceptionInvalid as exc:
                raise OutputInspectionInvalid(str(exc)) from exc
        if operation == "measure_output":
            try:
                return measure_project_output(
                    self._store(data["project_id"]),
                    episode_id=data["episode_id"],
                    output_id=data["output_id"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                    samples=data.get("samples", 12),
                )
            except PerceptionInvalid as exc:
                raise OutputInspectionInvalid(str(exc)) from exc
        if operation == "measure_asset":
            try:
                result = measure_project_asset(
                    self._store(data["project_id"]),
                    asset_id=data["asset_id"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                geometry = result.get("model_geometry")
                if isinstance(geometry, dict):
                    front_axis = geometry.get("front_axis")
                    if isinstance(front_axis, str):
                        result["measurement_note"] = (
                            f"model_geometry.front_axis identifies the semantic front as {front_axis} "
                            "in Shotwright Location axes."
                        )
                    else:
                        convention = geometry.get("forward_axis_convention")
                        mapping = (
                            f"{convention}. " if isinstance(convention, str) and convention else ""
                        )
                        result["measurement_note"] = (
                            "Native GLB bounds do not establish the semantic front; it is unknown "
                            "unless the provider/source supplies reliable front metadata. "
                            + mapping
                            + "The glTF-to-Location forward-axis mapping is a coordinate convention, "
                            "not a claim about which side of this model faces forward. Inspect the "
                            "provider source or preview to choose a facing."
                        )
                return result
            except PerceptionInvalid as exc:
                raise OutputInspectionInvalid(str(exc)) from exc
        if operation == "get_audio_review":
            return read_audio_review(self._store(data["project_id"]), data["audio_review_id"])
        if operation == "list_audio_reviews":
            try:
                return read_audio_reviews(
                    self._store(data["project_id"]),
                    target_kind=data.get("target_kind"), target_id=data.get("target_id"),
                )
            except PerceptionInvalid as exc:
                raise OutputInspectionInvalid(str(exc)) from exc
        if operation == "export":
            if self.job_runner is None:
                raise RuntimeError("default JobRunner was not configured")
            request = AdapterRequest(
                kind=AdapterKind.EXPORT,
                payload={"cut_output_id": data["cut_output_id"]},
                record_id=data["episode_id"], episode_id=data["episode_id"],
                record_version=data["expected_version"],
            )
            job = self.job_runner.submit(data["project_id"], request)
            return {"job_id": job.job_id, "state": job.state}
        if operation == "create_asset":
            uploads = data.get("uploads", ())
            if len(uploads) != 1:
                raise AssetRegistrationInvalid("create_asset requires exactly one permitted upload file")
            registration = AssetRegistration.model_validate({
                field: data[field]
                for field in AssetRegistration.model_fields
                if field in data
            })
            upload: UploadedFile = uploads[0]
            source = upload.source_path or upload.stream
            if source is None:
                raise AssetRegistrationInvalid(
                    "the uploaded asset has no readable source file or stream"
                )
            # Registration accepts every upload kind supported by the shared closed
            # extension/magic allowlist. Geometry restrictions are enforced on use.
            validate_upload(
                upload.filename,
                upload.head,
                upload.size_bytes,
                self.settings.upload,
            )
            validate_asset_source(
                source,
                filename=upload.filename,
                license=registration.license,
                source_url=registration.source_url,
                generated=registration.generated,
                voice_consent=registration.voice_consent,
            )
            asset = register_asset(
                self._store(data["project_id"]), source, filename=upload.filename,
                asset_id=registration.asset_id, asset_type=registration.type,
                generated=registration.generated, source_url=registration.source_url,
                provider=registration.provider, license=registration.license,
                model_or_voice_license=registration.model_or_voice_license,
                attribution=registration.attribution,
                attribution_surface_required=registration.attribution_surface_required,
                reuse_scope=registration.reuse_scope,
                expected_version=registration.expected_version,
                voice_consent=registration.voice_consent,
                voice_consent_basis=registration.voice_consent_basis,
            )
            return asset.model_dump(mode="json")
        if operation == "list_asset_categories":
            request = AssetCategoryRequest.model_validate({
                key: value for key, value in data.items()
                if key in AssetCategoryRequest.model_fields
            })
            return source_list_asset_categories(
                self._store(data["project_id"]), self.settings, request
            )
        if operation == "asset_preview":
            request = AssetPreviewRequest.model_validate({
                key: value for key, value in data.items()
                if key in AssetPreviewRequest.model_fields
            })
            return source_preview_asset(
                self._store(data["project_id"]), self.settings, request
            ).model_dump(mode="json")
        if operation in {"search_assets", "asset_browser"}:
            q = data.get("q")
            saved = []
            store = self._store(data["project_id"])
            if operation == "asset_browser":
                assets_dir = self._project_root(data["project_id"]).resolve("assets/registry")
                if assets_dir.is_dir():
                    from orchestrator.domain.entities import Asset
                    for record in sorted(assets_dir.glob("*.json")):
                        saved.append(store.load(Asset, record.stem).model_dump(mode="json"))
            if operation == "asset_browser" and not q:
                return {"project_id": data["project_id"], "provider": data.get("provider", "polyhaven"), "q": "", "asset_type": data.get("asset_type", "model"), "categories": [], "selected_categories": [], "downloadable_only": data.get("downloadable_only", False), "search": None, "assets": saved}
            fields = ("provider", "q", "asset_type", "limit", "page", "categories", "downloadable_only")
            query = AssetSearchRequest.model_validate({key: data[key] for key in fields if key in data})
            result = source_search_assets(store, self.settings, query)
            if operation == "asset_browser":
                category_request = AssetCategoryRequest(provider=query.provider, asset_type=query.asset_type)
                category_result = source_list_asset_categories(store, self.settings, category_request)
                categories = category_result.get("categories", [])
                return {"project_id": data["project_id"], "provider": query.provider, "q": query.q, "asset_type": query.asset_type, "categories": categories, "selected_categories": query.categories, "downloadable_only": query.downloadable_only, "search": result.model_dump(mode="json"), "assets": saved}
            return result.model_dump(mode="json")
        if operation == "acquire_asset":
            request = AssetAcquireRequest.model_validate({key: value for key, value in data.items() if key != "project_id"})
            acquired = source_acquire_asset(self._store(data["project_id"]), self.settings, request)
            if isinstance(acquired, list):
                return {
                    "requested_asset_id": request.asset_id,
                    "asset_id_mappings": [
                        {"requested_asset_id": request.asset_id, "final_asset_id": asset.asset_id}
                        for asset in acquired
                    ],
                    "assets": [asset.model_dump(mode="json") for asset in acquired],
                }
            payload = acquired.model_dump(mode="json")
            if acquired.type == "model":
                if acquired.model_geometry is None:
                    payload["measurement_note"] = (
                        "Native model bounds were not available from GLB accessor metadata. "
                        "Call measure_asset to inspect the GLB geometry. Geometry measurements "
                        "do not establish its semantic front; leave front unknown unless reliable "
                        "provider/source metadata identifies it."
                    )
                else:
                    front_axis = acquired.model_geometry.front_axis
                    if front_axis is not None:
                        front_note = (
                            f"The measured semantic front is {front_axis} in Location axes. "
                        )
                    else:
                        front_note = (
                            "No reliable semantic-front metadata is present in the acquired geometry; "
                            "the semantic front is unknown. "
                        )
                    payload["measurement_note"] = (
                        "model_geometry gives native bounds in Shotwright Location metres. "
                        + front_note
                        + "The glTF +Z to Location -Y mapping is only a forward-axis coordinate "
                        "convention, not a semantic front. Inspect the provider source or preview "
                        "before choosing facing."
                    )
            return payload
        if operation == "search_freesound":
            request = FreesoundSearchRequest.model_validate({
                key: value for key, value in data.items()
                if key in FreesoundSearchRequest.model_fields
            })
            return search_freesound(
                self._store(data["project_id"]), self.settings, request,
            ).model_dump(mode="json")
        if operation == "acquire_freesound_sound":
            request = FreesoundAcquireRequest.model_validate({
                key: value for key, value in data.items()
                if key in FreesoundAcquireRequest.model_fields
            })
            asset = acquire_freesound_sound(
                self._store(data["project_id"]), self.settings, request,
            )
            return asset.model_dump(mode="json")
        if operation == "inspect_h3":
            from orchestrator.adapters.minimax_h3.native import inspect_minimax_h3_runtime
            return inspect_minimax_h3_runtime(self.settings)
        if operation == "list_h3_candidates":
            store = self._store(data["project_id"])
            shot = store.load(Shot, data["shot_id"], episode_id=data["episode_id"])
            return [item.model_dump(mode="json") | {
                "stale": item.shot_version != shot.version or shot.status is ShotStatus.STALE,
            } for item in store.list_h3_candidates(data["shot_id"], episode_id=data["episode_id"])]
        if operation == "promote_h3_candidate":
            from orchestrator.domain.entities import H3Candidate
            from orchestrator.service.minimax_h3 import H3PromoteBody, promote_h3_candidate
            store = self._store(data["project_id"])
            body = H3PromoteBody.model_validate({key: value for key, value in data.items()
                                                 if key in H3PromoteBody.model_fields})
            # The candidate is addressed by id, so the Episode and Shot in the path would
            # otherwise be decorative: without this, any shot's URL could promote any
            # candidate. `cancel_h3_candidate` binds its job the same way.
            try:
                candidate = store.load(H3Candidate, data["candidate_id"])
            except RecordNotFound as exc:
                raise H3RequestError(
                    f"H3 candidate {data['candidate_id']!r} does not exist"
                ) from exc
            if (candidate.shot_id != data["shot_id"]
                    or candidate.episode_id != data["episode_id"]):
                raise H3RequestError("H3 candidate is not bound to this Shot and Episode")
            output = promote_h3_candidate(
                store, candidate_id=data["candidate_id"], review_id=body.review_id,
                expected_version=body.expected_version,
                agent_may_approve=self.settings.approvals.agent_may_approve,
            )
            return output.model_dump(mode="json")
        if operation == "cancel_h3_candidate":
            if self.job_runner is None:
                raise RuntimeError("default JobRunner was not configured")
            store = self._store(data["project_id"])
            body = H3CancelBody.model_validate({key: value for key, value in data.items()
                                                if key in H3CancelBody.model_fields})
            cancel_deadline = data.get("_cancel_deadline")
            if not isinstance(cancel_deadline, (int, float)) or isinstance(cancel_deadline, bool):
                cancel_deadline = time.monotonic() + _CANCEL_WAIT_TIMEOUT_SECONDS
            cancel_deadline = float(cancel_deadline)
            # Keep the version check and cancellation decision in one command.
            # The runner can release it before waiting for journal or recovery locks.
            with contextlib.ExitStack() as command:
                command.enter_context(store.command(deadline=cancel_deadline))
                shot, token = store.load_with_version(Shot, data["shot_id"], episode_id=data["episode_id"])
                if token != body.expected_version:
                    raise VersionConflict(f"episodes/{data['episode_id']}/shots/{data['shot_id']}",
                                          body.expected_version, token, shot)
                from orchestrator.jobs.journal import read_job
                record = read_job(store._root, data["job_id"])
                if (record is None or record.get("type") != AdapterKind.H3_CANDIDATE.value
                        or record.get("shot_id") != data["shot_id"]
                        or record.get("episode_id") != data["episode_id"]):
                    raise H3RequestError("job is not bound to this H3 candidate, Shot, and Episode")
                job = self.job_runner.cancel(
                    data["project_id"], data["job_id"],
                    wait_timeout=_CANCEL_WAIT_TIMEOUT_SECONDS,
                    deadline=cancel_deadline,
                    job_id_is_canonical=data.get("_canonical_job") == (
                        _CANONICAL_JOB_ID, data["project_id"], data["job_id"],
                    ),
                    release_command=command.close,
                )
            return {"job_id": job.job_id, "state": job.state, "cancellation_requested": True}
        if operation == "generate_h3_candidate":
            if self.job_runner is None:
                raise RuntimeError("default JobRunner was not configured")
            effective_h3_settings(self.settings)
            if self._runtime is not None:
                adapter = self._runtime.adapter_for(
                    self._project_root(data["project_id"]), AdapterKind.H3_CANDIDATE,
                )
                if not adapter.inspect().get("runtime_present", False):
                    raise H3SetupError(
                        "MiniMax H3 runtime is not present; restore the pinned local runtime before submitting"
                    )
            body = H3GenerateBody.model_validate({key: value for key, value in data.items()
                                                  if key in H3GenerateBody.model_fields})
            store = self._store(data["project_id"])
            request_model = compose_h3_request(store, shot_id=data["shot_id"],
                episode_id=data["episode_id"], body=body, run_id=uuid.uuid4().hex)
            policy = self.settings.minimax_h3
            request = AdapterRequest(kind=AdapterKind.H3_CANDIDATE,
                payload={"request": request_model, "expected_version": body.expected_version},
                record_id=data["shot_id"], record_version=request_model.shot_version,
                episode_id=data["episode_id"], required_vram_gb=policy.required_vram_gb,
                required_ram_gb=policy.required_ram_gb, required_disk_gb=policy.required_disk_gb)
            job = self.job_runner.submit(data["project_id"], request)
            return {"job_id": job.job_id, "state": job.state, "run_id": request_model.run_id}
        if operation == "inspect_tts":
            return inspect_tts(self.settings)
        if operation == "inspect_stable_audio":
            return inspect_stable_audio(self.settings)
        if operation == "generate_stable_audio":
            return self._submit_stable_audio(data)
        if operation == "generate_indextts2_speech":
            return self._submit_speech(data)
        if operation == "apply_audio_post_profile":
            return self._submit_audio_post(data)
        if operation == "inspect_take_pauses":
            detection = PauseDetection.model_validate(
                {key: data[key] for key in PauseDetection.model_fields if key in data})
            return inspect_take_pauses(self._store(data["project_id"]), data["asset_id"], detection)
        if operation == "apply_performance_edit":
            return self._submit_performance_edit(data)
        if operation == "report_jobs":
            queue = self.job_queues.get(data["project_id"])
            return self._read_job_reports(
                data["project_id"],
                root=queue.root if queue else None,
                job_id=data.get("job_id"),
                state=data.get("state"),
                job_type=data.get("job_type"),
                limit=int(data.get("limit", 20)),
                offset=int(data.get("offset", 0)),
                detail=bool(data.get("detail", False)),
                include_traceback=bool(data.get("include_traceback", False)),
            )
        if operation == "wait_for_job":
            wait_for_job = getattr(self.job_runner, "wait_for_job", None)
            if not callable(wait_for_job):
                raise RuntimeError("default JobRunner was not configured")
            timeout_raw = data.get("timeout_sec", 60.0)
            timeout_sec = 60.0 if timeout_raw is None else float(timeout_raw)
            requested_job_id = data["job_id"]
            if (
                8 <= len(requested_job_id) <= 31
                and re.fullmatch(r"[0-9a-fA-F]+", requested_job_id)
            ):
                retained = getattr(self.job_runner, "unpersisted_job_reports", None)
                retained_records: list[dict[str, Any]] = []
                if callable(retained):
                    snapshots = retained(data["project_id"], job_id=None)
                    retained_records = [item for item in (snapshots or []) if isinstance(item, dict)]
                retained_ids = [
                    item["job_id"] for item in retained_records
                    if isinstance(item.get("job_id"), str)
                ]
                exact_retained = any(job_id == requested_job_id for job_id in retained_ids)
                if exact_retained:
                    resolved_job_id = requested_job_id
                else:
                    try:
                        disk_job_ids = discover_job_ids(self._project_root(data["project_id"]))
                    except (OSError, ProjectStorageUnavailable, RecordNotFound):
                        # Resolve from retained snapshots when possible. If nothing
                        # matches, let JobRunner's exact-ID fallback report the outcome.
                        resolved_job_id = (
                            _resolve_job_id(requested_job_id, retained_ids)
                            if retained_ids else None
                        )
                        if resolved_job_id is None:
                            resolved_job_id = requested_job_id
                    else:
                        known_job_ids = list(dict.fromkeys([*disk_job_ids, *retained_ids]))
                        resolved_job_id = _resolve_job_id(requested_job_id, known_job_ids)
                        if resolved_job_id is None:
                            raise RecordNotFound(
                                f"job id prefix {requested_job_id!r} does not match a job"
                            )
            else:
                # Full IDs and legacy non-hex exact IDs can be served from the runner's
                # retained in-memory terminal snapshot even when project storage is down.
                resolved_job_id = requested_job_id
            record, timed_out = wait_for_job(
                data["project_id"],
                resolved_job_id,
                timeout_sec=timeout_sec,
            )
            try:
                project_root = self._project_root(data["project_id"])
            except (OSError, ProjectStorageUnavailable, RecordNotFound):
                project_root = None
            formatted = _format_job_report(
                record,
                settings=self.settings,
                include_traceback=bool(data.get("include_traceback", False)),
                project_root=project_root,
                detail=bool(data.get("detail", False)),
                jobs_ahead=self._jobs_ahead(project_root, record, project_id=data["project_id"]),
            )
            formatted["timed_out"] = timed_out
            formatted["images"] = []
            result = formatted.get("result")
            if (
                not timed_out
                and formatted.get("state") == "completed"
                and isinstance(result, dict)
                and result.get("output_kind") in {"preview", "still"}
                and isinstance(result.get("output_id"), str)
                and isinstance(result.get("image_path"), str)
                and isinstance(formatted.get("episode_id"), str)
            ):
                image_bytes = inspect_project_output(
                    self._store(data["project_id"]),
                    episode_id=formatted["episode_id"],
                    output_id=result["output_id"],
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
                formatted["images"] = [{
                    "output_id": result["output_id"],
                    "image_path": result["image_path"],
                    "mime_type": "image/png",
                    "data_base64": base64.b64encode(image_bytes).decode("ascii"),
                }]
            return formatted
        if operation == "reconcile_jobs":
            reconcile = getattr(self.job_runner, "reconcile_project", None)
            if not callable(reconcile):
                raise RuntimeError("default JobRunner was not configured")
            return reconcile(data["project_id"])
        if operation == "assemble_cut":
            if self.job_runner is None:
                raise RuntimeError("default JobRunner was not configured")
            episode_id = data["episode_id"]
            store = self._store(data["project_id"])
            _episode, episode_token = store.load_with_version(Episode, episode_id)
            # Fail before creating a job id when the current manifest cannot form a cut:
            # the timeline must compose, and the rights collection assembly runs (each
            # shot's built scene, licences, publication blockers) must pass as well.
            audio_tracks = data.get("audio_tracks")
            if audio_tracks is None:
                try:
                    audio_tracks = store.load(Timeline, episode_id).audio_tracks
                except RecordNotFound:
                    audio_tracks = []
            cut = compose_timeline(store, episode_id=episode_id, audio_tracks=audio_tracks)
            selected = [
                store.load(Shot, shot_id, episode_id=episode_id)
                for shot_id in dict.fromkeys(
                    entry.ref for entry in cut.entries if entry.type == "shot" and entry.ref
                )
            ]
            selected_outputs = {
                shot.shot_id: _delivered_output(store, shot)
                for shot in selected
            }
            credits, cut_blockers = collect_cut_credits_and_blockers(
                store, selected, delivered_outputs=selected_outputs,
            )
            if cut_blockers:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    "episode has unsupported rights metadata: "
                    + "; ".join(cut_blockers),
                )
            credits = _include_audio_credits(
                store, credits, _audio_asset_bindings(store, audio_tracks or ()),
            )
            request = AdapterRequest(
                kind=AdapterKind.ASSEMBLE,
                payload={
                    "credit_card_duration_sec": data.get("credit_card_duration_sec", 5.0),
                    **({"audio_tracks": audio_tracks} if audio_tracks else {}),
                },
                record_id=episode_id,
                record_version=episode_token,
                episode_id=episode_id,
                required_disk_gb=data.get("required_disk_gb", 0.0),
            )
            job = self.job_runner.submit(data["project_id"], request)
            return {
                "job_id": job.job_id,
                "state": job.state,
                "publication_blockers": credits["publication_blockers"],
            }
        if operation == "review_audio":
            return self._submit_audio_review(data)
        if operation in ASYNC_ADAPTER_OPERATIONS:
            if operation == "build_location":
                self._require_location_build_ready()
            if self.job_runner is None:
                raise RuntimeError("default JobRunner was not configured")
            if operation == "build_location":
                store = self._store(data["project_id"])
                body = LocationBuildBody.model_validate({
                    key: data[key]
                    for key in LocationBuildBody.model_fields
                    if key in data
                })
                try:
                    location, current_version = store.load_with_version(Location, data["location_id"])
                except RecordNotFound as exc:
                    raise RecordNotFound(f"Location {data['location_id']!r} does not exist") from exc
                if body.expected_version != current_version:
                    raise VersionConflict(
                        f"locations/{location.location_id}",
                        body.expected_version,
                        current_version,
                        location,
                    )
                try:
                    episode_id = location_owner_episode_id(store, location)
                except ValueError as exc:
                    raise AdapterRequestInvalid(str(exc)) from exc
                run_id = uuid.uuid4().hex
                job = self.job_runner.submit(
                    data["project_id"],
                    AdapterRequest(
                        kind=AdapterKind.LOCATION_BUILD,
                        payload={
                            "run_id": run_id,
                            "preview_views": [
                                view.model_dump(mode="python") for view in body.preview_views
                            ],
                        },
                        record_id=location.location_id,
                        record_version=body.expected_version,
                        episode_id=episode_id,
                        binding="location",
                    ),
                )
                return {"job_id": job.job_id, "run_id": job.run_id, "state": job.state}
            kind = {
                "build_scene": AdapterKind.SCENE,
                "render_preview": AdapterKind.RENDER,
                "render_still": AdapterKind.RENDER,
                "render_master": AdapterKind.RENDER,
                "generate_media": AdapterKind.GENERATE,
                "degrade_media": AdapterKind.DEGRADE,
            }[operation]
            record_id = data.get("shot_id")
            if not record_id:
                raise AdapterRequestInvalid(f"{operation} requires shot_id")
            store = self._store(data["project_id"])
            composed_profile = None
            if operation in {"build_scene", "render_preview", "render_still", "render_master"}:
                # Only build_scene composes its own scene; all renders consume the one
                # it persisted, so neither silently re-derives geometry of its own.
                render_option_names = {
                    "width", "height", "fps", "display_aspect_ratio", "engine", "samples",
                    "frame", "adaptive_sampling", "adaptive_threshold", "max_bounces", "denoise",
                    "denoiser", "eevee_raytracing", "eevee_denoise", "view_transform", "look",
                    "exposure", "gamma",
                }
                payload = compose_render_request(
                    store,
                    shot_id=record_id,
                    episode_id=data.get("episode_id"),
                    run_id=uuid.uuid4().hex,
                    mode={
                        "build_scene": "master",
                        "render_preview": "preview",
                        "render_still": "still",
                        "render_master": "master",
                    }[operation],
                    require_built_scene=operation != "build_scene",
                    render_options={
                        key: data[key] for key in render_option_names if key in data
                    },
                )
                record_version = payload.shot_version
                episode_id = data.get("episode_id")
            else:
                shot = store.load(Shot, record_id, episode_id=data.get("episode_id"))
                payload = data.get("request")
                if payload is None:
                    payload = data
                if operation == "generate_media":
                    if isinstance(payload, dict) and "models" in payload:
                        if "profile" in data:
                            raise AdapterRequestInvalid("profile cannot be supplied alongside request.models")
                    else:
                        request_body = data.get("request")
                        if not isinstance(request_body, dict):
                            raise AdapterRequestInvalid("generate_media requires a request object")
                        allowed_request_keys = {"prompt", "run_id", "width", "height"}
                        unknown_request_keys = set(request_body) - allowed_request_keys
                        if unknown_request_keys:
                            raise AdapterRequestInvalid(
                                f"unsupported composed request keys: {sorted(unknown_request_keys)}"
                            )
                        prompt = request_body.get("prompt")
                        if not isinstance(prompt, str) or not prompt.strip():
                            raise AdapterRequestInvalid("request.prompt is required and must be nonblank")
                        profile_value = data.get("profile", self.settings.image_models.default_profile)
                        valid_profiles = ", ".join(PROFILES)
                        if not isinstance(profile_value, str) or profile_value not in PROFILES:
                            raise AdapterRequestInvalid(
                                f"unknown profile {profile_value!r}; valid profiles: {valid_profiles}"
                            )
                        composed_profile = PROFILES[profile_value]
                        compose_values: dict[str, Any] = {
                            "profile": profile_value,
                            "weights_dir": self.settings.image_models.weights_dir,
                            "shot_id": record_id,
                            "shot_version": shot.version,
                            "degrade_seed": shot.degrade_seed,
                            "run_id": request_body.get("run_id", uuid.uuid4().hex),
                            "prompt": prompt,
                        }
                        if "width" in request_body:
                            compose_values["width"] = request_body["width"]
                        if "height" in request_body:
                            compose_values["height"] = request_body["height"]
                        try:
                            payload = compose_image_request(**compose_values)
                        except (TypeError, ValueError) as exc:
                            raise AdapterRequestInvalid(f"invalid composed generate_media request: {exc}") from exc
                        record_version = shot.version
                if not (operation == "generate_media" and composed_profile is not None):
                    record_version = data.get("record_version")
                    if record_version is None:
                        record_version = getattr(payload, "shot_version", None)
                    if record_version is None and isinstance(payload, dict):
                        record_version = payload.get("shot_version")
                    if record_version is None:
                        record_version = shot.version
                episode_id = shot.episode_id
            if type(record_version) is not int or record_version < 1:
                raise AdapterRequestInvalid("record_version must be a positive content version")
            if operation == "degrade_media":
                if isinstance(payload, dict):
                    payload_shot_id = payload.get("shot_id")
                    if payload_shot_id is not None and payload_shot_id != record_id:
                        raise RequestMismatch("shot_id", record_id, str(payload_shot_id))
                    payload_version = payload.get("shot_version")
                    if payload_version is not None and payload_version != record_version:
                        raise AdapterRequestInvalid("shot_version must match record_version")
                if record_version != shot.version:
                    raise AdapterRequestInvalid(
                        f"degrade request must target current Shot version {shot.version}; "
                        f"got {record_version}"
                    )
            resources = data.get("resources", {})
            if not isinstance(resources, dict):
                raise AdapterRequestInvalid("resources must be an object")
            has_vram_override = "required_vram_gb" in data or "required_vram_gb" in resources
            has_ram_override = "required_ram_gb" in data or "required_ram_gb" in resources
            if operation == "generate_media" and composed_profile is not None and not has_vram_override:
                required_vram = composed_profile.required_vram_gb
            else:
                required_vram = data.get("required_vram_gb", resources.get("required_vram_gb", 0.0))
            if operation == "generate_media" and composed_profile is not None and not has_ram_override:
                required_ram = composed_profile.required_ram_gb
            else:
                required_ram = data.get("required_ram_gb", resources.get("required_ram_gb", 0.0))
            required_disk = data.get("required_disk_gb", resources.get("required_disk_gb", 0.0))
            for field_name, value in (
                ("required_vram_gb", required_vram),
                ("required_ram_gb", required_ram),
                ("required_disk_gb", required_disk),
            ):
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0):
                    raise AdapterRequestInvalid(f"{field_name} must be a finite nonnegative number")
            request = AdapterRequest(
                kind=kind, payload=payload, record_id=record_id,
                record_version=record_version, episode_id=episode_id,
                required_vram_gb=required_vram,
                required_ram_gb=required_ram,
                required_disk_gb=required_disk,
            )
            job = self.job_runner.submit(data["project_id"], request)
            return {"job_id": job.job_id, "state": job.state}
        item = next((route for route in OPERATIONS if route.name == operation), None)
        if item is None:
            raise MissingAdapter(operation)
        raise MissingAdapter(item.adapter)

    def _prop_operation(self, operation: str, data: dict[str, Any]) -> dict[str, Any]:
        from orchestrator.service import props

        store = self._store(data["project_id"])
        if operation == "get_prop_reference":
            return props.get_prop_reference(store, data["asset_id"])
        if operation == "create_texture_from_reference":
            body = props.CreateTextureFromReferenceBody.model_validate({
                key: data[key] for key in props.CreateTextureFromReferenceBody.model_fields if key in data
            })
            asset = props.create_texture_from_reference(store, body=body)
            return asset.model_dump(mode="json")
        if operation == "get_prop_turntable":
            return props.get_prop_turntable(store, data["turntable_run_id"])
        if operation == "get_surface_map_preview":
            return props.get_surface_map_preview(store, data["material_asset_id"])
        if operation == "register_prop":
            body = props.RegisterPropBody.model_validate({
                key: data[key] for key in props.RegisterPropBody.model_fields if key in data
            })
            asset = props.register_prop(store, mesh_run_id=data["run_id"], body=body)
            return asset.model_dump(mode="json")
        if self.job_runner is None:
            raise RuntimeError("default JobRunner was not configured")
        if operation == "generate_prop_reference":
            body = props.PropReferenceBody.model_validate({
                key: data[key] for key in props.PropReferenceBody.model_fields if key in data
            })
            job, payload = props.submit_prop_reference(
                self.job_runner, data["project_id"], store, self.settings,
                body=body, run_id=uuid.uuid4().hex,
            )
            image_request = getattr(payload, "image_request", None)
            run_id = getattr(payload, "run_id", None) or getattr(image_request, "run_id", None)
        elif operation == "generate_prop_mesh":
            body = props.PropMeshBody.model_validate({
                key: data[key] for key in props.PropMeshBody.model_fields if key in data
            })
            job, payload = props.submit_prop_mesh(
                self.job_runner, data["project_id"], store, self.settings,
                body=body, run_id=uuid.uuid4().hex,
            )
            run_id = payload.run_id
        elif operation == "render_prop_turntable":
            turntable_run_id = uuid.uuid4().hex
            job, payload = props.submit_prop_turntable(
                self.job_runner, data["project_id"], store, self.settings,
                mesh_run_id=data["run_id"], turntable_run_id=turntable_run_id,
            )
            run_id = payload.turntable_run_id
        else:
            body = props.SurfaceMapsBody.model_validate({
                key: data[key] for key in props.SurfaceMapsBody.model_fields if key in data
            })
            job, payload = props.submit_surface_maps(
                self.job_runner, data["project_id"], store, self.settings,
                body=body, run_id=uuid.uuid4().hex,
            )
            run_id = payload.run_id
        response = {
            "job_id": job.job_id,
            "state": job.state,
            "target_id": job.target_id,
            "shot_id": job.shot_id,
            "episode_id": job.episode_id,
        }
        if isinstance(run_id, str):
            response["run_id"] = run_id
        return response

    def _validated_reference_upload(self, data: dict[str, Any]) -> tuple[UploadedFile, ValidatedUpload]:
        """Reject a bad reference file before touching the project, as every upload route does."""
        uploads = data.get("uploads", [])
        if len(uploads) != 1:
            raise ReferenceRequestError("upload_reference requires exactly one image or video file")
        upload = uploads[0]
        validated = validate_upload(upload.filename, upload.head, upload.size_bytes, self.settings.upload)
        if validated.kind not in {"image", "video"}:
            raise ReferenceRequestError("reference uploads must contain an image or a video")
        return upload, validated

    def _reference_operation(self, operation: str, data: dict[str, Any]) -> dict[str, Any]:
        checked_upload = self._validated_reference_upload(data) if operation == "upload_reference" else None
        store = self._store(data["project_id"])
        project = store.load(Project)
        if operation == "list_references":
            return {"references": [
                {"reference": reference.model_dump(mode="json"), "expected_version": token}
                for reference, token in list_references(store, owner_scope=data.get("owner_scope"))
            ]}
        if operation == "sample_references":
            return sample_reference(
                store, reference_id=data["reference_id"],
                ffmpeg_exe=self.settings.binaries.ffmpeg_exe, max_frames=data.get("max_frames", 6),
            )
        if operation == "get_style_bible":
            bible, token = store.load_with_version(
                StyleBible, project.project_id, version=data.get("version"),
            )
            return {"style_bible": bible.model_dump(mode="json"), "expected_version": token}
        if operation == "write_style_bible":
            bible = StyleBible.model_validate(data["style_bible"])
            _require_path_match(data, "project_id", bible.project_id)
            bible, token = write_style_bible(store, bible=bible, expected_version=data["expected_version"])
            return {"style_bible": bible.model_dump(mode="json"), "expected_version": token}
        if operation == "approve_style_bible":
            bible = approve_style_bible(
                store, project.project_id, review_id=data["review_id"],
                expected_version=data["expected_version"],
                agent_may_approve=self.settings.approvals.agent_may_approve,
            )
            return bible.model_dump(mode="json")
        if operation == "get_reference":
            reference, token = get_reference(
                store, reference_id=data["reference_id"], version=data.get("version"),
            )
        elif operation == "remove_reference":
            reference, token = remove_reference(
                store, reference_id=data["reference_id"], expected_version=data["expected_version"],
            )
        elif operation == "upload_reference":
            if checked_upload is None:
                raise RuntimeError("upload_reference reached the store without a validated upload")
            upload, validated = checked_upload
            request = ReferenceUpload.model_validate({
                "reference_json": data["reference_json"],
                "expected_version": data.get("expected_version", 0),
            })
            reference = Reference.model_validate_json(request.reference_json)
            if reference.inspection_tier == 3 and self.settings.hosted_video_tier != 3:
                raise ReferenceRequestError("tier 3 reference uploads require hosted_video_tier=3 in settings")
            source = upload.stream if upload.stream is not None else upload.source_path
            if source is None:
                raise ReferenceRequestError("reference upload has no readable media source")
            reference, token = create_reference(
                store, reference=reference, expected_version=request.expected_version,
                source=source, source_size=upload.size_bytes, source_head=upload.head,
                filename=validated.safe_filename,
                upload_limits=self.settings.upload, ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
            )
        elif operation == "revise_reference":
            reference = Reference.model_validate(data["reference"])
            _require_path_match(data, "reference_id", reference.reference_id)
            reference, token = revise_reference(
                store, reference=reference, expected_version=data["expected_version"],
            )
        else:
            reference, token = create_reference(
                store, reference=Reference.model_validate(data["reference"]),
                expected_version=data.get("expected_version", 0),
            )
        return {"reference": reference.model_dump(mode="json"), "expected_version": token}

    def _submit_speech(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate a speech request, then submit it as a job bound to its Shot."""
        if self.job_runner is None:
            raise RuntimeError("default JobRunner was not configured")
        kind = AdapterKind.TTS_INDEXTTS2
        # Settings first, as for H3: a disabled engine names its section before anything
        # about the body is judged.
        effective_indextts2_settings(self.settings)
        if self._runtime is not None:
            adapter = self._runtime.adapter_for(self._project_root(data["project_id"]), kind)
            adapter.require_ready()
        body = IndexTts2SpeechBody.model_validate({
            key: value for key, value in data.items()
            if key in IndexTts2SpeechBody.model_fields
        })
        store = self._store(data["project_id"])
        run_id = uuid.uuid4().hex
        speech = compose_indextts2_request(
            store, shot_id=data["shot_id"], episode_id=data["episode_id"],
            body=body, run_id=run_id,
        )
        policy = self.settings.indextts2
        request = AdapterRequest(
            kind=kind, payload={"request": speech, "expected_version": body.expected_version},
            record_id=data["shot_id"], record_version=speech.shot_version,
            episode_id=data["episode_id"],
            required_vram_gb=policy.required_vram_gb,
            required_ram_gb=policy.required_ram_gb,
            required_disk_gb=policy.required_disk_gb,
        )
        job = self.job_runner.submit(data["project_id"], request)
        return {"job_id": job.job_id, "state": job.state, "run_id": run_id,
                "asset_id": f"tts-{run_id}"}

    def _submit_stable_audio(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.job_runner is None:
            raise RuntimeError("default JobRunner was not configured")
        effective_stable_audio_settings(self.settings)
        body = StableAudioBody.model_validate({
            key: value for key, value in data.items()
            if key in StableAudioBody.model_fields
        })
        store = self._store(data["project_id"])
        job, request = submit_stable_audio(
            self.job_runner,
            data["project_id"],
            store,
            self.settings,
            shot_id=data["shot_id"],
            episode_id=data["episode_id"],
            body=body,
            run_id=uuid.uuid4().hex,
        )
        return {
            "job_id": job.job_id,
            "state": job.state,
            "run_id": request.run_id,
            "asset_id": request.asset_id,
        }

    def _submit_audio_review(self, data: dict[str, Any]) -> dict[str, Any]:
        """Recheck backend readiness, verify the target, then queue one review."""
        if self.job_runner is None:
            raise RuntimeError("default JobRunner was not configured")
        from .routes import AudioReviewRequest

        body = AudioReviewRequest.model_validate({
            key: data[key] for key in AudioReviewRequest.model_fields if key in data
        })
        setup_rows = self.setup_status_stage_provider(
            self.settings, ("ffmpeg", "agy_review", "qwen_review"),
        )
        rows = {
            row.get("stage"): row for row in setup_rows
            if isinstance(row, dict) and isinstance(row.get("stage"), str)
        }

        def stage_status(stage_id: str) -> tuple[bool, dict[str, Any]]:
            row = rows.get(stage_id)
            if row is None:
                return False, {
                    "status": "misconfigured",
                    "reason": "setup status did not report this stage",
                    "next_step": f"Call pipeline_setup_status and configure {stage_id}.",
                }
            return row.get("status") == "ready", row

        ffmpeg_row = rows.get("ffmpeg")
        if ffmpeg_row is None:
            ffmpeg_ready = False
            ffmpeg_row = {
                "status": "misconfigured",
                "reason": "setup status did not report this stage",
                "next_step": "Call pipeline_setup_status and configure ffmpeg.",
            }
        else:
            ffmpeg_ready = ffmpeg_row.get("status") in {"ready", "unverified"}
        if not ffmpeg_ready:
            reason = str(ffmpeg_row.get("reason", ffmpeg_row.get("status", "unavailable")))
            next_step = str(ffmpeg_row.get("next_step", "configure ffmpeg"))
            raise AudioReviewSetupError(
                f"Audio review requires ready ffmpeg ({reason}). Next step: {next_step}.",
                stage="ffmpeg",
                reason=reason,
                next_step=next_step,
            )

        agy_ready, agy_row = stage_status("agy_review")
        qwen_ready, qwen_row = stage_status("qwen_review")
        if body.backend == "auto":
            if agy_ready:
                backend = "agy"
                backend_selection_reason = "auto selected agy_review because its setup stage was ready."
            elif qwen_ready:
                backend = "qwen"
                backend_selection_reason = (
                    "auto selected qwen_review because agy_review was not ready: "
                    f"{agy_row.get('reason', agy_row.get('status', 'unknown status'))}; "
                    "qwen_review was ready."
                )
            else:
                alternatives = [
                    {
                        "stage": stage_id,
                        "status": str(row.get("status", "misconfigured")),
                        "reason": str(row.get("reason", "setup status did not report this stage")),
                        "next_step": str(row.get("next_step", f"configure {stage_id}")),
                    }
                    for stage_id, row in (("agy_review", agy_row), ("qwen_review", qwen_row))
                ]
                raise AudioReviewSetupError(
                    "No audio review backend is ready. "
                    + " ".join(
                        f"{item['stage']}: {item['reason']}; next step: {item['next_step']}."
                        for item in alternatives
                    ),
                    alternatives=alternatives,
                )
        else:
            backend = body.backend
            ready, row = agy_ready, agy_row
            stage_id = "agy_review"
            if backend == "qwen":
                ready, row, stage_id = qwen_ready, qwen_row, "qwen_review"
            if not ready:
                reason = str(row.get("reason", row.get("status", "unavailable")))
                next_step = str(row.get("next_step", "configure the requested backend stage"))
                raise AudioReviewSetupError(
                    f"Requested review backend {backend!r} is not ready ({stage_id}: "
                    f"{reason}). Next step: {next_step}.",
                    stage=stage_id,
                    reason=reason,
                    next_step=next_step,
                )
            backend_selection_reason = f"explicitly selected backend={backend}."

        max_interval_seconds = 1800.0 if backend == "agy" else self.settings.qwen_review.max_interval_seconds
        store = self._store(data["project_id"])
        try:
            snapshot = resolve_audio_review_snapshot(
                store,
                target=body.target.model_dump(mode="python"),
                brief=body.brief,
                mode=body.mode,
                start_sec=body.start_sec,
                duration_sec=body.duration_sec,
                max_interval_seconds=max_interval_seconds,
                ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
            )
        except PerceptionInvalid as exc:
            raise OutputInspectionInvalid(str(exc)) from exc
        snapshot = with_brief_actor(snapshot, self.actor)
        snapshot.update({
            "backend": backend,
            "requested_backend": body.backend,
            "backend_selection_reason": backend_selection_reason,
            "expected_events": (
                [item.model_dump(mode="json") for item in body.expected_events]
                if body.expected_events is not None else None
            ),
        })
        audio_review_id = uuid.uuid4().hex
        output_episode_id = (
            snapshot["target"].get("episode_id") if snapshot["target"]["kind"] == "output" else None
        )
        if backend == "agy":
            kind = AdapterKind.AGY_AUDIO_REVIEW
            required_vram_gb = required_ram_gb = required_disk_gb = 0.0
        else:
            policy = self.settings.qwen_review
            kind = AdapterKind.AUDIO_REVIEW
            required_vram_gb = policy.required_vram_gb
            required_ram_gb = policy.required_ram_gb
            required_disk_gb = policy.required_disk_gb
        request = AdapterRequest(
            kind=kind,
            payload={"audio_review_id": audio_review_id, "snapshot": snapshot},
            record_id=audio_review_id,
            record_version=0,
            episode_id=output_episode_id,
            required_vram_gb=required_vram_gb,
            required_ram_gb=required_ram_gb,
            required_disk_gb=required_disk_gb,
        )
        job = self.job_runner.submit(data["project_id"], request)
        return {"job_id": job.job_id, "state": job.state}

    def _submit_audio_post(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate an audio post request, then submit it as a CPU job bound to its Shot."""
        if self.job_runner is None:
            raise RuntimeError("default JobRunner was not configured")
        body = AudioPostApplyBody.model_validate({key: value for key, value in data.items()
                                                  if key in AudioPostApplyBody.model_fields})
        run_id = uuid.uuid4().hex
        post = compose_audio_post_request(
            self._store(data["project_id"]), shot_id=data["shot_id"], episode_id=data["episode_id"],
            body=body, run_id=run_id,
        )
        request = AdapterRequest(
            kind=AdapterKind.AUDIO_POST,
            payload={"request": post, "expected_version": body.expected_version},
            record_id=data["shot_id"], record_version=post.shot_version,
            episode_id=data["episode_id"],
        )
        job = self.job_runner.submit(data["project_id"], request)
        return {"job_id": job.job_id, "state": job.state, "run_id": run_id,
                "asset_id": f"audiopost-{run_id}"}

    def _submit_performance_edit(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate a performance edit, including pause detection, then submit it as a CPU job."""
        if self.job_runner is None:
            raise RuntimeError("default JobRunner was not configured")
        body = PerformanceEditBody.model_validate({key: value for key, value in data.items()
                                                   if key in PerformanceEditBody.model_fields})
        run_id = uuid.uuid4().hex
        edit = compose_performance_edit_request(
            self._store(data["project_id"]), shot_id=data["shot_id"], episode_id=data["episode_id"],
            body=body, run_id=run_id,
        )
        request = AdapterRequest(
            kind=AdapterKind.PERFORMANCE_EDIT,
            payload={"request": edit, "expected_version": body.expected_version},
            record_id=data["shot_id"], record_version=edit.shot_version,
            episode_id=data["episode_id"],
        )
        job = self.job_runner.submit(data["project_id"], request)
        return {"job_id": job.job_id, "state": job.state, "run_id": run_id,
                "asset_id": f"perfedit-{run_id}"}

    def _jobs_ahead(
        self,
        project_root: ProjectRoot | None,
        record: dict[str, Any],
        *,
        project_id: str | None = None,
    ) -> int | None:
        """Queue depth for a still-queued job; None when it is not queued or storage is down."""
        if project_root is None or record.get("state") != "queued":
            return None
        try:
            records = read_job_records(project_root, discover_job_ids(project_root))
        except (OSError, ProjectStorageUnavailable):
            return None
        return _jobs_ahead_by_id(
            records,
            project_root=project_root,
            turn_owner_id=_project_turn_owner_id(getattr(self, "job_runner", None), project_id),
        ).get(record.get("job_id"))

    def _read_job_reports(
        self,
        project_id: str,
        *,
        root: ProjectRoot | None = None,
        job_id: str | None = None,
        state: str | None = None,
        job_type: list[str] | None = None,
        limit: int = 20,
        offset: int = 0,
        detail: bool = False,
        include_traceback: bool = False,
    ) -> dict[str, Any]:
        known_job_types = {kind.value for kind in AdapterKind}
        selected_types = list(dict.fromkeys(job_type or ()))
        unknown_types = sorted(set(selected_types) - known_job_types)
        if unknown_types:
            known = ", ".join(sorted(known_job_types))
            raise PatchRequestError(
                f"unknown job_type {', '.join(repr(item) for item in unknown_types)}; "
                f"known types: {known}"
            )
        try:
            project_root = root or self._project_root(project_id)
            records = read_job_records(project_root, discover_job_ids(project_root))
        except (OSError, ProjectStorageUnavailable):
            retained = getattr(self.job_runner, "unpersisted_job_reports", None)
            if not callable(retained):
                raise
            records = retained(project_id, job_id=None)
            if records is None:
                raise
            project_root = None
        overlay = getattr(self.job_runner, "untracked_self_report_overlay", None)
        if callable(overlay):
            records = [overlay(project_id, record) for record in records]
        all_records = list(records)
        if job_id is not None:
            resolved_job_id = _resolve_job_id(job_id, [
                str(record.get("job_id")) for record in records
                if isinstance(record.get("job_id"), str)
            ])
            if resolved_job_id is None:
                records = []
            else:
                records = [record for record in records if record.get("job_id") == resolved_job_id]
        records = [
            record for record in records
            if state is None or record.get("state") == state
            if not selected_types or record.get("type") in selected_types
        ]
        ahead = _jobs_ahead_by_id(
            all_records,
            project_root=project_root,
            turn_owner_id=_project_turn_owner_id(getattr(self, "job_runner", None), project_id),
        )
        records.sort(key=_job_report_order_key, reverse=True)
        total = len(records)
        page = records[offset:offset + limit]
        settings = getattr(self, "settings", None)
        jobs = [
            _format_job_report(
                record,
                settings=settings,
                include_traceback=include_traceback,
                project_root=project_root,
                detail=detail,
                jobs_ahead=ahead.get(record.get("job_id")),
            )
            for record in page
        ]
        if job_id is None and not detail:
            jobs = [
                _slim_job_list_row(
                    job, raw_result=record.get("result"),
                    raw_record=record,
                    include_traceback=include_traceback,
                )
                for job, record in zip(jobs, page)
            ]
        next_offset = offset + len(jobs)
        return {
            "jobs": jobs,
            "total": total,
            "returned": len(jobs),
            "offset": offset,
            "limit": limit,
            "omitted": max(0, total - len(jobs)),
            "next_offset": next_offset if next_offset < total else None,
            "detail_hint": "Use job_id with report_jobs or wait_for_job; detail=true returns the full record.",
        }


def _expected_duration_hint(
    job_type: Any, *, settings: Settings | None = None
) -> str | None:
    del settings
    if not isinstance(job_type, str):
        return None
    if job_type == "prop_mesh":
        return (
            "TRELLIS GGUF Q8_0 (observed ~5 min on benchmark; scales with mesh complexity, "
            "runs until done or cancelled)."
        )
    if job_type == "generate_audio":
        return (
            "Stable Audio (~186s cold for a 5s take measured; scales with duration and model load, "
            "runs until done or cancelled)."
        )
    if job_type == "scene":
        return (
            "Blender scene assembly duration grows with placed prop count, mesh complexity, and checked frames "
            "(builds with placed props can take several minutes; runs until done or cancelled)."
        )
    if job_type == "location_build":
        return "Sandboxed Blender location build (single-attempt, runs until done or cancelled)."
    if job_type == "render":
        return (
            "Blender render (measured master ~488-1047s by engine; scales with resolution, samples, "
            "and frame count, runs until done or cancelled)."
        )
    return None


def _project_relative_or_basename(path_text: str, project_root: ProjectRoot | None) -> str:
    """Hide absolute server paths, retaining project-relative paths when possible."""
    if ntpath.isabs(path_text):
        if project_root is not None:
            root_text = str(project_root.path)
            try:
                normalized_path = ntpath.normcase(ntpath.abspath(path_text))
                normalized_root = ntpath.normcase(ntpath.abspath(root_text))
                if ntpath.commonpath((normalized_path, normalized_root)) == normalized_root:
                    return ntpath.relpath(normalized_path, normalized_root).replace("\\", "/")
            except (OSError, ValueError):
                pass
        return ntpath.basename(path_text.rstrip("\\/"))
    if posixpath.isabs(path_text):
        if project_root is not None:
            root_text = str(project_root.path)
            if posixpath.isabs(root_text):
                try:
                    normalized_path = posixpath.normpath(path_text)
                    normalized_root = posixpath.normpath(root_text)
                    if posixpath.commonpath((normalized_path, normalized_root)) == normalized_root:
                        return posixpath.relpath(normalized_path, normalized_root)
                except (OSError, ValueError):
                    pass
        return posixpath.basename(path_text.rstrip("/"))
    return path_text


def _sanitize_job_error_paths(message: str, project_root: ProjectRoot | None) -> str:
    def replace(match: re.Match[str]) -> str:
        quoted_path = match.groupdict().get("quoted_path")
        path_text = quoted_path if quoted_path is not None else match.group("plain_path")
        if path_text is None:
            return match.group(0)
        path_without_punctuation = path_text.rstrip(",;:.)]}")
        suffix = path_text[len(path_without_punctuation):]
        replacement = _project_relative_or_basename(path_without_punctuation, project_root)
        if quoted_path is not None:
            quote = match.group("quote") or ""
            return f"{quote}{replacement}{suffix}{quote}"
        return replacement + suffix

    # Only extension-bounded unquoted paths are safe to distinguish from following
    # prose. Quoted paths have an explicit boundary in the legacy matcher.
    message = _SPACED_ABSOLUTE_PATH_TEXT.sub(replace, message)

    def replace_legacy(match: re.Match[str]) -> str:
        if match.groupdict().get("quoted_path") is None:
            prefix = match.string[:match.start("plain_path")]
            if re.search(r"https?:/?$", prefix, re.IGNORECASE):
                return match.group(0)
            path_end = match.end("plain_path")
            remainder = match.string[path_end:]
            continuation = re.match(r"\s+([^\s'\"<>|]+)", remainder)
            if continuation is not None and re.search(r"[\\/]", continuation.group(1)):
                # This may be the first token of an extensionless path with spaces.
                # Leave the full message intact instead of returning a partial path.
                return match.group(0)
        return replace(match)

    return _ABSOLUTE_PATH_TEXT.sub(replace_legacy, message)


def _resolve_job_id(job_id: str, known_ids: Sequence[str]) -> str | None:
    """Resolve exact IDs and unambiguous hexadecimal prefixes without guessing."""
    exact = [candidate for candidate in known_ids if candidate.casefold() == job_id.casefold()]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        matches = sorted(exact)
        raise StarletteHTTPException(
            status_code=409,
            detail=f"job_id {job_id!r} is ambiguous; matches: {', '.join(matches)}",
        )
    folded = job_id.casefold()
    if 8 <= len(folded) <= 31 and re.fullmatch(r"[0-9a-f]+", folded):
        matches = sorted(
            candidate for candidate in known_ids
            if candidate.casefold().startswith(folded)
        )
        if len(matches) > 1:
            raise StarletteHTTPException(
                status_code=409,
                detail=f"job_id prefix {job_id!r} is ambiguous; matches: {', '.join(matches)}",
            )
        return matches[0] if matches else None
    # Full UUIDs and legacy exact IDs that are not hexadecimal retain their current
    # exact-match behavior, including in-memory jobs whose journal is not visible yet.
    return job_id


def _job_report_order_key(record: dict[str, Any]) -> tuple[int, float, str, str]:
    """Sort valid ISO creation times newest-first; put malformed times last deterministically."""
    created_at = record.get("created_at")
    job_id = str(record.get("job_id") or "")
    if isinstance(created_at, str) and created_at:
        try:
            parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return (1, parsed.timestamp(), "", job_id)
        except (OverflowError, OSError, ValueError):
            pass
    fallback = str(created_at) if created_at is not None else ""
    return (0, 0.0, fallback, job_id)


_JOB_WARNING_FRAME = re.compile(r"\b(?:at\s+)?frame\s+(\d+)\b", re.IGNORECASE)


def _canonical_warning_message(message: str) -> tuple[str, set[int]]:
    frames = {int(match.group(1)) for match in _JOB_WARNING_FRAME.finditer(message)}
    canonical = _JOB_WARNING_FRAME.sub("", message)
    canonical = re.sub(r"\s+([,.;:])", r"\1", canonical)
    canonical = re.sub(r"\s+", " ", canonical).strip(" \t\r\n,;:")
    return canonical or message.strip(), frames


def _job_warnings_summary(
    record: dict[str, Any], *, max_items: int | None = 50,
) -> dict[str, Any]:
    """Deduplicate warning messages and retain frame counts from detailed reports."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    message_codes: dict[str, str] = {}

    def add(code: str, message: str, frames: set[int] | None = None) -> None:
        canonical, embedded_frames = _canonical_warning_message(message)
        all_frames = set(frames or ()) | embedded_frames
        key = (code, canonical)
        entry = groups.setdefault(key, {"frames": set(), "unframed": False})
        entry["frames"].update(all_frames)
        if not all_frames:
            entry["unframed"] = True
        message_codes.setdefault(canonical, code)

    result = record.get("result")
    result = result if isinstance(result, dict) else {}
    details = result.get("warning_details")
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict) or not isinstance(item.get("message"), str):
                continue
            code = item.get("code") if isinstance(item.get("code"), str) else "warning"
            frame = item.get("frame")
            frame_set = {frame} if type(frame) is int and frame >= 0 else set()
            add(code, item["message"], frame_set)

    string_sources: list[Any] = [record.get("warnings"), result.get("warnings")]
    for source in string_sources:
        if not isinstance(source, list):
            continue
        for message in source:
            if not isinstance(message, str) or not message.strip():
                continue
            canonical, _frames = _canonical_warning_message(message)
            add(message_codes.get(canonical, "warning"), message)

    items: list[dict[str, Any]] = []
    for (code, message), entry in groups.items():
        frames = sorted(entry["frames"])
        shown_message = message if len(message) <= 500 else message[:497] + "..."
        item: dict[str, Any] = {"code": code, "message": shown_message}
        if frames:
            item["frame_count"] = len(frames)
            if len(frames) > 1:
                item["frame_range"] = [frames[0], frames[-1]]
            else:
                item["first_frame"] = frames[0]
        else:
            item["count"] = 1
        items.append(item)
    items.sort(key=lambda item: (
        item.get("first_frame", item.get("frame_range", [float("inf")])[0]),
        item["code"],
        item["message"],
    ))
    total = sum(
        item.get("frame_count", item.get("count", 1)) for item in items
    )
    visible_items = items if max_items is None else items[:max_items]
    summary: dict[str, Any] = {"total": total, "unique": len(items), "items": visible_items}
    if max_items is not None and len(items) > max_items:
        summary["omitted"] = len(items) - max_items
    return summary


def _compact_job_result(result: Any) -> Any:
    """Project only small identifiers and paths from a persisted result dict."""
    if not isinstance(result, dict):
        return result
    compact: dict[str, Any] = {}
    for key, value in result.items():
        if key == "output_kind":
            compact[key] = value
        elif key.endswith(("_id", "_path", "_paths", "_sha256")):
            if isinstance(value, (str, int, float, bool)) or value is None:
                compact[key] = value
            elif key.endswith("_paths") and isinstance(value, list):
                string_paths = [item for item in value if isinstance(item, str)]
                compact[key] = (
                    string_paths if len(string_paths) <= 20 else {
                        "items": string_paths[:20], "count": len(string_paths),
                        "omitted": len(string_paths) - 20,
                    }
                )
    for key in ("publication_blockers", "render_settings", "size_bytes"):
        # A licence protection, the real render parameters and the file size stay visible.
        if key in result:
            compact[key] = result[key]
    for key in ("partial_occlusion", "figure_framing_checks"):
        checks = result.get(key)
        if isinstance(checks, list):
            compact[key] = {"checks": len(checks), "flagged": sum(_check_is_flagged(item) for item in checks)}
    compact["detail_available"] = True
    return compact


def _check_is_flagged(check: Any) -> bool:
    """Whether one per-frame geometry check reports a problem (per-frame data stays in detail)."""
    if not isinstance(check, dict):
        return False
    return (
        check.get("valid") is False
        or any(check.get(name) is True for name in (
            "minimum_distance_exceeded", "behind_camera", "projected_height_exceeded",
        ))
        or check.get("occluder_intersects_camera_to_figure_ray") is False
    )


def _wait_timings(record: dict[str, Any]) -> dict[str, float]:
    """Seconds spent queued and since submission; ``elapsed_sec`` counts only the run."""
    created = parse_utc_iso(record.get("created_at"))
    if created is None:
        return {}
    now = datetime.now(timezone.utc)
    started = parse_utc_iso(record.get("started_at"))
    finished = parse_utc_iso(record.get("finished_at"))
    queued_until = started or finished or now
    return {
        "queued_sec": round(max(0.0, (queued_until - created).total_seconds()), 1),
        "since_submitted_sec": round(max(0.0, ((finished or now) - created).total_seconds()), 1),
    }


def _project_turn_owner_id(job_runner: Any, project_id: str | None) -> str | None:
    if project_id is None or job_runner is None:
        return None
    owner = getattr(job_runner, "project_turn_owner", None)
    return owner(project_id) if callable(owner) else None


def _jobs_ahead_by_id(
    records: Sequence[dict[str, Any]],
    *,
    project_root: ProjectRoot | None = None,
    turn_owner_id: str | None = None,
) -> dict[str, int]:
    """For each queued job, count unfinished jobs scheduled before it.

    Running work is never interrupted. A queued job that already owns the project turn
    (for example, while retrying) runs first. Among other queued work, short jobs
    (turntables, location/scene builds, stills, previews) run before long jobs; submission
    order is preserved within both classes. An agy audio review has its own lane and does
    not affect this project's queue count.
    """
    classified: list[tuple[dict[str, Any], JobQueueClass]] = []
    for record in records:
        if record.get("state") not in {"queued", "running"} or not isinstance(record.get("job_id"), str):
            continue
        queue_class = classify_job(
            record.get("type"),
            root=project_root,
            job_id=record["job_id"],
        )
        if queue_class is JobQueueClass.AUDIO_REVIEW:
            continue
        classified.append((record, queue_class))
    classified.sort(key=lambda item: (
        str(item[0].get("created_at") or ""),
        str(item[0]["job_id"]),
    ))
    running = [record for record, _ in classified if record.get("state") == "running"]
    queued = [
        (record, queue_class) for record, queue_class in classified
        if record.get("state") == "queued"
    ]
    queued.sort(key=lambda item: (
        not (
            item[0]["job_id"] == turn_owner_id
            or parse_utc_iso(item[0].get("started_at")) is not None
        ),
        item[1] is not JobQueueClass.SHORT,
        str(item[0].get("created_at") or ""),
        str(item[0]["job_id"]),
    ))
    ahead = len(running)
    result: dict[str, int] = {}
    for record, _ in queued:
        result[record["job_id"]] = ahead
        ahead += 1
    return result


def _format_job_report(
    record: dict[str, Any],
    *,
    settings: Settings | None = None,
    include_traceback: bool = False,
    project_root: ProjectRoot | None = None,
    detail: bool = False,
    jobs_ahead: int | None = None,
) -> dict[str, Any]:
    payload = dict(record)
    payload.setdefault("created_at", None)
    payload.setdefault("started_at", None)
    payload.setdefault("finished_at", None)
    payload.setdefault("current_phase", None)
    payload.setdefault("warnings", [])
    # Always now minus start (or finish), never the last persisted heartbeat.
    payload["elapsed_sec"] = elapsed_seconds(payload)
    payload.update(_wait_timings(payload))
    if jobs_ahead is not None and payload.get("state") == "queued":
        payload["jobs_ahead"] = jobs_ahead
    phase_started = (payload.get("resource_metrics") or {}).get("phase_started_epoch")
    if payload.get("state") == "running" and isinstance(phase_started, (int, float)):
        payload["time_in_phase_sec"] = round(max(0.0, time.time() - phase_started), 1)
        typical = payload["resource_metrics"].get("typical_phase_sec")
        if isinstance(typical, (int, float)):
            payload["typical_phase_sec"] = typical
    hint = _expected_duration_hint(payload.get("type"), settings=settings)
    if hint is not None:
        payload["expected_duration_hint"] = hint
    error_kind = payload.get("error_kind")
    if isinstance(error_kind, str):
        try:
            payload["retryable"] = (
                JobErrorKind(error_kind).policy.retry is not None
                and not payload.get("admission_refused")
            )
        except ValueError:
            payload["retryable"] = False
    else:
        payload["retryable"] = None
    payload.setdefault("gpu_slot_retained", False)
    job_id = payload.get("job_id")
    if project_root is not None and isinstance(job_id, str):
        live_slot_state = retained_gpu_slot_status(project_root.path, job_id)
        if live_slot_state == "retained":
            payload["gpu_slot_retained"] = True
            payload["gpu_slot_recovery"] = "watching_worker_exit"
        elif live_slot_state == "released":
            payload["gpu_slot_retained"] = False
            payload["gpu_slot_recovery"] = "released"
            payload["lease_holder_pid"] = None
        elif payload.get("gpu_slot_retained"):
            owner_pid = payload.get("owner_pid")
            owner_create_time = payload.get("owner_create_time")
            if owner_pid != os.getpid() and process_identity_status(owner_pid, owner_create_time) == "dead":
                payload["gpu_slot_retained"] = False
                payload["gpu_slot_recovery"] = "released"
                payload["lease_holder_pid"] = None
            else:
                payload["gpu_slot_recovery"] = "watching_worker_exit"
    if not include_traceback:
        if isinstance(payload.get("error_message"), str):
            payload["error_message"] = _sanitize_job_error_paths(
                payload["error_message"], project_root,
            )
        cause = payload.get("error_cause")
        if isinstance(cause, dict) and isinstance(cause.get("message"), str):
            payload["error_cause"] = {
                **cause,
                "message": _sanitize_job_error_paths(cause["message"], project_root),
            }
        had_traceback = bool(payload.pop("error_traceback", None))
        payload.pop("error_traceback_truncated", None)
        if had_traceback:
            payload["traceback_omitted"] = True
    warnings_summary = _job_warnings_summary(payload)
    if detail:
        payload["warnings_summary"] = warnings_summary
        payload["detail_available"] = isinstance(payload.get("result"), dict)
        return payload

    compact_fields = (
        "job_id", "type", "state", "progress", "current_phase", "elapsed_sec",
        "created_at", "started_at", "finished_at", "shot_id", "episode_id",
        "run_id", "target_id", "error_kind", "error_message", "error_cause",
        "error_origin", "retryable", "traceback_omitted", "expected_duration_hint",
        "resource_metrics", "gpu_slot_retained", "gpu_slot_recovery", "lease_holder_pid",
        "log_path", "attempts", "required_vram_gb", "required_ram_gb", "required_disk_gb", "queued_sec", "since_submitted_sec", "waiting_for", "jobs_ahead",
        "time_in_phase_sec", "typical_phase_sec",
    )
    compact = {name: payload[name] for name in compact_fields if name in payload}
    compact["warnings_summary"] = warnings_summary
    compact["detail_available"] = isinstance(payload.get("result"), dict)
    if "result" in payload:
        compact["result"] = _compact_job_result(payload["result"])
    if include_traceback and "error_traceback" in payload:
        compact["error_traceback"] = payload["error_traceback"]
        if "error_traceback_truncated" in payload:
            compact["error_traceback_truncated"] = payload["error_traceback_truncated"]
    return compact


def _slim_job_list_row(
    record: dict[str, Any], *, raw_result: Any = None,
    raw_record: Any = None,
    include_traceback: bool = False,
) -> dict[str, Any]:
    """Keep list rows small while retaining job identity, wait context, and result pointers."""
    result = record.get("result")
    result = result if isinstance(result, dict) else {}
    result_sources = [result]
    if isinstance(raw_result, dict):
        result_sources.append(raw_result)
    output_ids: list[str] = []
    explicit_multiple_outputs = False
    for source in result_sources:
        for key in (
            "output_id", "output_ids", "candidate_id", "asset_id", "material_asset_id",
            "export_id", "cut_output_id", "turntable_run_id",
        ):
            value = source.get(key)
            values = value if isinstance(value, list) else [value]
            if isinstance(value, list) and len({item for item in values if isinstance(item, str) and item}) > 1:
                explicit_multiple_outputs = True
            for item in values:
                if isinstance(item, str) and item and item not in output_ids:
                    output_ids.append(item)
        for key, value in source.items():
            if key.endswith("_output_id"):
                values = value if isinstance(value, list) else [value]
                if isinstance(value, list) and len({item for item in values if isinstance(item, str) and item}) > 1:
                    explicit_multiple_outputs = True
                for item in values:
                    if isinstance(item, str) and item and item not in output_ids:
                        output_ids.append(item)
    if not explicit_multiple_outputs:
        output_ids = output_ids[:1]
    main_path = None
    for source in result_sources:
        for key in (
            "output_path", "image_path", "video_path", "file_path", "relative_path",
        ):
            value = source.get(key)
            if isinstance(value, str) and value:
                main_path = value
                break
        if main_path is None:
            main_path = next((
                value for key, value in source.items()
                if key.endswith("_path") and key != "log_path"
                and isinstance(value, str) and value
            ), None)
        if main_path is None:
            for key in ("output_paths", "image_paths", "file_paths"):
                value = source.get(key)
                if isinstance(value, list):
                    main_path = next((item for item in value if isinstance(item, str) and item), None)
                    if main_path is not None:
                        break
        if main_path is not None:
            break
    if main_path in output_ids:
        main_path = None
    error_kind = record.get("error_kind")
    raw_error_message = record.get("error_message")
    error_message = raw_error_message
    error_truncated = isinstance(raw_error_message, str) and len(raw_error_message) > 250
    if error_truncated:
        error_message = raw_error_message[:247] + "..."
    error: dict[str, Any] = {}
    if error_kind not in (None, ""):
        error["error_kind"] = error_kind
    if error_message not in (None, ""):
        if isinstance(raw_error_message, str) and len(raw_error_message) > 80:
            error["message"] = raw_error_message[:77] + "..."
            error["truncated"] = True
        else:
            error["message"] = error_message
    elapsed_sec = record.get("elapsed_sec")
    if isinstance(elapsed_sec, (int, float)) and not isinstance(elapsed_sec, bool):
        elapsed_sec = round(elapsed_sec, 2) if math.isfinite(elapsed_sec) else elapsed_sec
    row: dict[str, Any] = {}
    for key, value in (
        ("job_id", record.get("job_id")),
        ("type", record.get("type")),
        ("state", record.get("state")),
        ("created_at", record.get("created_at")),
        ("started_at", record.get("started_at")),
        ("finished_at", record.get("finished_at")),
        ("elapsed_sec", elapsed_sec),
        ("progress", record.get("progress")),
        ("current_phase", record.get("current_phase")),
        ("run_id", record.get("run_id")),
        ("episode_id", record.get("episode_id")),
        ("shot_id", record.get("shot_id")),
        ("target_id", record.get("target_id")),
        ("queued_sec", record.get("queued_sec")),
        ("jobs_ahead", record.get("jobs_ahead")),
        ("waiting_for", record.get("waiting_for")),
        ("error_kind", error_kind),
        ("error_message", error_message),
        ("attempts", record.get("attempts")),
        ("required_vram_gb", record.get("required_vram_gb")),
        ("required_ram_gb", record.get("required_ram_gb")),
        ("required_disk_gb", record.get("required_disk_gb")),
        ("resource_metrics", record.get("resource_metrics")),
        ("output_ids", output_ids[:2] or None),
        ("output_path", main_path),
    ):
        if value is None or value == "" or value == [] or value == {}:
            continue
        if key in {"attempts", "required_vram_gb", "required_ram_gb", "required_disk_gb"} and value == 0:
            continue
        row[key] = value
    row["error"] = error or None
    if len(output_ids) > 2:
        row["output_ids_omitted"] = len(output_ids) - 2
    warning_counts: dict[str, int] = {}
    if isinstance(raw_record, dict):
        warning_summary = _job_warnings_summary(raw_record, max_items=None)
    else:
        warning_summary = record.get("warnings_summary")
    if isinstance(warning_summary, dict) and isinstance(warning_summary.get("items"), list):
        for item in warning_summary["items"]:
            if not isinstance(item, dict):
                continue
            code = item.get("code") if isinstance(item.get("code"), str) else "warning"
            count = item.get("frame_count", item.get("count", 1))
            if type(count) is int and count > 0:
                warning_counts[code] = warning_counts.get(code, 0) + count
    elif (
        isinstance(warning_summary, dict)
        and type(warning_summary.get("total")) is int
        and warning_summary["total"] > 0
    ):
        warning_counts["warning"] = warning_summary["total"]
    if warning_counts:
        row["warnings_summary"] = warning_counts
    if include_traceback and isinstance(record.get("error_traceback"), str):
        if record["error_traceback"]:
            row["error_traceback"] = record["error_traceback"]
    return row


def _summarize_location_response(
    location: Location,
    *,
    expected_version: int | None = None,
    include_script_source_metadata: bool = False,
) -> dict[str, Any]:
    """Return a Location response dict without echoing the full build_script source."""
    payload = location.model_dump(mode="json")
    script = payload.pop("build_script", None)
    if isinstance(script, str):
        digest = hashlib.sha256(script.encode("utf-8")).hexdigest()
        payload["build_script_fingerprint"] = digest[:12]
        payload["build_script_length"] = len(script)
        if include_script_source_metadata:
            payload["build_script_sha256"] = digest
            payload["build_script_path"] = (
                f"locations/{location.location_id}/v{location.version:04d}.json#/build_script"
            )
    if expected_version is not None:
        payload["expected_version"] = expected_version
    return payload


def _location_script_fingerprint(location: Location) -> str:
    return hashlib.sha256(location.build_script.encode("utf-8")).hexdigest()[:12]


def _location_script_source(
    store: ProjectStore,
    *,
    target_location_id: str,
    source_location_id: str | None,
    source_version: int | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Load one same-project script source and its build-time asset bindings."""
    if source_location_id is None:
        return None, {}
    if source_location_id == target_location_id:
        raise PatchRequestError(
            f"script_source_location_id {source_location_id!r} must identify another Location"
        )
    try:
        source = (
            store.load(Location, source_location_id, version=source_version)
            if source_version is not None
            else store.load(Location, source_location_id)
        )
    except RecordNotFound as exc:
        version_label = f"version {source_version}" if source_version is not None else "current version"
        raise PatchRequestError(
            f"script source Location {source_location_id!r} {version_label} does not exist"
        ) from exc
    fields = source.model_dump(
        mode="python",
        include={"build_script", "structure_asset_ids", "material_overrides"},
    )
    return {"location_id": source.location_id, "version": source.version}, fields


def _prepare_revision_script_source(
    head: Location,
    source_info: dict[str, Any] | None,
    source_fields: dict[str, Any],
    explicit_payload: Mapping[str, Any],
) -> None:
    """Keep target-only structure_asset_ids after the source's list unless overridden."""
    if source_info is None or "structure_asset_ids" in explicit_payload:
        return
    source_ids = list(dict.fromkeys(source_fields.get("structure_asset_ids") or ()))
    seen = set(source_ids)
    kept = [asset_id for asset_id in head.structure_asset_ids if asset_id not in seen and not seen.add(asset_id)]
    source_fields["structure_asset_ids"] = [*source_ids, *kept]
    if kept:
        source_info["kept_structure_asset_ids"] = kept


def _attach_revision_script_source(
    response: dict[str, Any],
    source_info: dict[str, Any] | None,
    head: Location,
    current: Location,
    explicit_payload: Mapping[str, Any],
) -> None:
    """Attach script_source metadata, naming any target material overrides dropped by the copy."""
    if source_info is None:
        return
    if "material_overrides" not in explicit_payload:
        dropped = [name for name in head.material_overrides if name not in current.material_overrides]
        if dropped:
            source_info["dropped_material_overrides"] = dropped
    response["script_source"] = source_info


def _apply_location_script_patch(script: str, replacements: list[Any]) -> str:
    """Apply ordered exact-text replacements to one copied or current Location script."""
    revised_script = script
    for index, replacement in enumerate(replacements, start=1):
        old_text = (
            replacement.old_text if hasattr(replacement, "old_text")
            else replacement.get("old_text") if isinstance(replacement, dict)
            else None
        )
        new_text = (
            replacement.new_text if hasattr(replacement, "new_text")
            else replacement.get("new_text") if isinstance(replacement, dict)
            else None
        )
        if not isinstance(old_text, str) or not old_text:
            raise PatchRequestError(f"script_patch[{index - 1}].old_text must be a non-empty exact string")
        match_offsets = []
        search_from = 0
        while True:
            match_offset = revised_script.find(old_text, search_from)
            if match_offset < 0:
                break
            match_offsets.append(match_offset)
            # Advance by one character so overlapping matches are treated as ambiguous
            # too (e.g. "aba" in "ababa").
            search_from = match_offset + 1
        if len(match_offsets) != 1:
            reason = "missing" if not match_offsets else f"ambiguous ({len(match_offsets)} matches)"
            raise PatchRequestError(
                f"script_patch[{index - 1}] {reason}: old_text must occur exactly once in the current script"
            )
        if not isinstance(new_text, str) or "\x00" in old_text or "\x00" in new_text:
            raise PatchRequestError(f"script_patch[{index - 1}] replacement text must be strings without NUL")
        match_offset = match_offsets[0]
        revised_script = (
            revised_script[:match_offset]
            + new_text
            + revised_script[match_offset + len(old_text):]
        )
    return revised_script


def _location_revision_response(
    before: Location,
    after: Location,
    expected_version: int,
    invalidated: tuple[str, ...],
    *,
    placement_indexes: tuple[int, ...] | list[int],
) -> dict[str, Any]:
    """Return the compact head and only placements edited or added by this call."""
    changed_fields = [
        name for name in Location.model_fields
        if name not in LOCATION_SERVER_MANAGED_KEYS
        and getattr(before, name) != getattr(after, name)
    ]
    return {
        "location": {
            "location_id": after.location_id,
            "version": after.version,
            "expected_version": expected_version,
            "changed_fields": changed_fields,
            "build_script_fingerprint": _location_script_fingerprint(after),
            "placement_count": len(after.placements),
            "changed_placements": [
                {
                    "index": index,
                    "placement": after.placements[index].model_dump(mode="json"),
                }
                for index in placement_indexes
            ],
        },
        "invalidated": list(invalidated),
    }


def _location_placement_edit_indexes(
    before: Location,
    after: Location,
    *,
    edits: list[Any] | None = None,
    additions: list[Any] | None = None,
    removals: list[int] | None = None,
    replacement: bool = False,
) -> tuple[int, ...]:
    if replacement:
        return tuple(
            index for index, placement in enumerate(after.placements)
            if index >= len(before.placements) or before.placements[index] != placement
        )
    removed = set(removals or [])
    edited = {
        item.index if hasattr(item, "index") else item["index"]
        for item in (edits or [])
    }
    indexes = {
        index - sum(1 for removed_index in removed if removed_index < index)
        for index in edited
    }
    first_added = len(before.placements) - len(removed)
    indexes.update(range(first_added, first_added + len(additions or [])))
    return tuple(sorted(indexes))


def _entity_head(entity: Any, expected_version: int) -> dict[str, Any]:
    """Serialize one persisted head with its store mutation token."""
    return entity.model_dump(mode="json") | {"expected_version": expected_version}


def _apply_location_placement_edits(
    store: ProjectStore,
    head: Location,
    *,
    edits: list[Any],
    additions: list[Any],
    removals: list[Any],
) -> list[dict[str, Any]]:
    """Apply placement directives against one original head list and return its JSON form."""
    current = list(head.placements)
    edited: dict[int, AssetPlacement] = {}
    for edit_index, edit in enumerate(edits):
        if hasattr(edit, "model_dump"):
            edit = edit.model_dump(mode="python")
        if not isinstance(edit, dict):
            raise PatchRequestError(f"placement_edits[{edit_index}] must be an object")
        index = edit.get("index")
        patch = edit.get("set")
        if type(index) is not int or index < 0 or index >= len(current):
            raise PatchRequestError(
                f"placement_edits[{edit_index}].index must identify an existing placement "
                f"from 0 through {len(current) - 1}"
            )
        if index in edited:
            raise PatchRequestError(f"placement index {index} is edited more than once")
        if not isinstance(patch, dict) or not patch:
            raise PatchRequestError(f"placement_edits[{edit_index}].set must be a non-empty object")
        new_asset_id = patch.get("asset_id")
        if (
            isinstance(new_asset_id, str) and new_asset_id != current[index].asset_id
            and "dimensions" not in patch
        ):
            # A swapped asset takes its registered nominal (else measured) dimensions; one with
            # neither keeps the old placement's dimensions.
            try:
                swapped = store.load(Asset, new_asset_id)
            except RecordNotFound:
                swapped = None
            nominal = None
            if swapped is not None:
                nominal = (
                    swapped.model_frame.nominal_dimensions_m if swapped.model_frame is not None
                    else swapped.model_geometry.dimensions_m if swapped.model_geometry is not None
                    else None
                )
            if nominal is not None:
                patch = {**patch, "dimensions": list(nominal)}
        edited[index] = merge_entity_patch(
            current[index], patch, entity_label=f"Location placement {index}",
        )

    removal_indices: set[int] = set()
    for removal_index, index in enumerate(removals):
        if type(index) is not int or index < 0 or index >= len(current):
            raise PatchRequestError(
                f"placement_removals[{removal_index}] must identify an existing placement "
                f"from 0 through {len(current) - 1}"
            )
        if index in removal_indices:
            raise PatchRequestError(f"placement index {index} is removed more than once")
        if index in edited:
            raise PatchRequestError(f"placement index {index} cannot be edited and removed in one revision")
        removal_indices.add(index)

    revised = [
        edited.get(index, placement)
        for index, placement in enumerate(current)
        if index not in removal_indices
    ]
    for addition_index, addition in enumerate(additions):
        if hasattr(addition, "model_dump"):
            addition = addition.model_dump(mode="python")
        if not isinstance(addition, dict):
            raise PatchRequestError(f"placement_additions[{addition_index}] must be an object")
        payload = dict(addition)
        if "dimensions" not in payload:
            asset_id = payload.get("asset_id")
            if not isinstance(asset_id, str) or not asset_id:
                raise PatchRequestError(
                    f"placement_additions[{addition_index}] needs asset_id to infer dimensions"
                )
            asset = store.load(Asset, asset_id)
            dimensions = (
                asset.model_frame.nominal_dimensions_m
                if asset.model_frame is not None
                else asset.model_geometry.dimensions_m
                if asset.model_geometry is not None
                else None
            )
            if dimensions is None:
                raise PatchRequestError(
                    f"placement_additions[{addition_index}] needs dimensions; asset {asset_id!r} "
                    "has no registered nominal or measured model dimensions. Call measure_asset "
                    "or provide dimensions explicitly."
                )
            payload["dimensions"] = list(dimensions)
        revised.append(AssetPlacement.model_validate(payload))

    return [placement.model_dump(mode="json") for placement in revised]


def _require_path_match(data: dict[str, Any], field: str, body_value: str) -> None:
    """Refuse a body whose identifier contradicts the URL that addressed it.

    This is request validation, not a business rule: it decides nothing about the
    record, only that the request describes the record it claims to.
    """
    supplied = data.get(field)
    if supplied is not None and supplied != body_value:
        raise RequestMismatch(field, str(supplied), str(body_value))


#: Chunk used only when the parser did not report a size, to measure without buffering.
_MEASURE_CHUNK_BYTES = 64 * 1024


async def _describe_upload(item: UploadFile) -> UploadedFile:
    """Read a file's magic-byte header and establish its true size, nothing more.

    The size comes from the multipart parser, which counted the bytes as it wrote them.
    Where it did not report one the file is measured in chunks and the bytes discarded,
    so memory stays bounded by the chunk no matter how large the upload is.
    """
    head = await item.read(MAGIC_HEADER_BYTES)
    size = item.size
    if size is None:
        size = len(head)
        while chunk := await item.read(_MEASURE_CHUNK_BYTES):
            size += len(chunk)
    await item.seek(0)
    return UploadedFile(
        filename=item.filename or "", head=head, size_bytes=size, stream=item.file
    )


def _error(status: int, code: str, message: str, **details: Any) -> JSONResponse:
    """Emit a transport-only failure in the shared error shape."""
    return JSONResponse(status_code=status, content=error_body(code, message, **details))


async def _mapped_exception(_request: Request, exc: Exception) -> JSONResponse:
    """Answer any exception the shared table maps; let anything else stay a 500."""
    mapped = describe(exc)
    if mapped is None:
        raise exc
    status, body = mapped
    return JSONResponse(status_code=status, content=body)


def _asset_browser_html(data: dict[str, Any]) -> str:
    """Render escaped search cards, local previews, categories and visible credits."""
    search = data.get("search")
    rows: list[str] = []
    project_id = quote(str(data.get("project_id", "")), safe="")
    browser_action = html.escape(f"/projects/{project_id}/assets/browser", quote=True)
    if isinstance(search, dict):
        credit_url = search.get("credit_url", "")
        if _safe_asset_href(credit_url):
            rows.append(f'<p class="provider-credit"><a rel="noopener" href="{html.escape(credit_url, quote=True)}">{html.escape(str(search.get("credit", "")))}</a></p>')
        for item in search.get("results", []):
            provider = str(item.get("provider", data.get("provider", "polyhaven")))
            asset_id = str(item.get("source_asset_id", ""))
            title = html.escape(str(item.get("name", "")))
            source = item.get("source_url", "")
            if _safe_asset_href(source):
                title = f'<a rel="noopener" href="{html.escape(source, quote=True)}">{title}</a>'
            preview = ""
            if provider in {"polyhaven", "sketchfab"} and asset_id:
                local_url = (f'/projects/{project_id}/assets/preview?provider={quote(provider, safe="")}'
                             f'&amp;source_asset_id={quote(asset_id, safe="")}')
                preview = f'<img src="{local_url}" alt="Preview of {html.escape(str(item.get("name", "asset")), quote=True)}" loading="lazy"> '
            availability = ""
            if item.get("downloadable") is False:
                reason = html.escape(str(item.get("download_note") or "This result cannot be acquired with the current provider configuration."))
                availability = f' <span class="download-note">Not downloadable: {reason}</span>'
            maps = item.get("available_maps")
            map_note = ""
            if isinstance(maps, list):
                map_note = f' <span class="texture-maps">Maps accepted by acquire_asset: {html.escape(", ".join(str(name) for name in maps))}</span>'
            rows.append(f'<li>{preview}{title} <span class="license">{html.escape(str(item.get("license", "")))}</span> <span class="creator">{html.escape(str(item.get("attribution", "")))}</span>{availability}{map_note}</li>')
    for item in data.get("assets", []):
        item_provider = item.get("provider")
        provider_credit = ('<a class="provider-credit" href="https://polyhaven.com" rel="noopener">Assets from Poly Haven</a> '
                           if item_provider == "polyhaven" else "")
        title = html.escape(str(item.get("asset_id", "")))
        source = item.get("source_url")
        if _safe_asset_href(source):
            title = f'<a rel="noopener" href="{html.escape(source, quote=True)}">{title}</a>'
        license_name = str(item.get("license", ""))
        license_url = {"CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
                       "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/"}.get(license_name)
        shown_license = html.escape(license_name)
        if license_url and _safe_asset_href(license_url):
            shown_license = f'<a rel="noopener" href="{license_url}">{shown_license}</a>'
        rows.append(f'<li class="saved">{provider_credit}{title} <span class="license">{shown_license}</span> <span class="creator">{html.escape(str(item.get("attribution", "")))}</span></li>')
    provider = html.escape(str(data.get("provider", "polyhaven")), quote=True)
    selected = str(data.get("asset_type", "model"))
    types = "".join(f'<option value="{name}"{" selected" if selected == name else ""}>{label}</option>' for name, label in (("model", "Model"), ("texture", "Texture"), ("hdri", "HDRI")))
    provs = "".join(f'<option value="{name}"{" selected" if provider == name else ""}>{label}</option>' for name, label in (("polyhaven", "Poly Haven"), ("sketchfab", "Sketchfab")))
    category_controls = ""
    if data.get("q"):
        selected_categories = set(data.get("selected_categories", []))
        options = []
        for category in data.get("categories", []):
            slug = str(category.get("slug", ""))
            label = html.escape(str(category.get("name", slug)))
            checked = " checked" if slug in selected_categories else ""
            count = category.get("count")
            count_text = f' ({int(count)})' if isinstance(count, int) and not isinstance(count, bool) else ""
            options.append(f'<label><input type="checkbox" name="categories" value="{html.escape(slug, quote=True)}"{checked}>{label}{count_text}</label>')
        category_controls = '<fieldset><legend>Categories</legend>' + "".join(options) + "</fieldset>"
    downloadable_checked = " checked" if data.get("downloadable_only") else ""
    return ('<!doctype html><html><head><meta charset=\"utf-8\"><title>Asset browser</title></head><body>'
            f'<form method="get" action="{browser_action}"><label>Provider <select name="provider">{provs}</select></label><label>Search <input name="q" value="{html.escape(str(data.get("q", "")), quote=True)}"></label><label>Type <select name="asset_type">{types}</select></label>{category_controls}<label><input type="checkbox" name="downloadable_only" value="true"{downloadable_checked}>Only downloadable results</label><button type="submit">Search</button></form><ul>{"".join(rows)}</ul></body></html>')


def _safe_asset_href(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme == "https" and parsed.port in {None, 443} and parsed.hostname and parsed.hostname.casefold() in {
            "polyhaven.com", "www.polyhaven.com", "sketchfab.com", "www.sketchfab.com",
            "creativecommons.org", "www.creativecommons.org",
        } and not parsed.username and not parsed.password and not parsed.fragment
    except ValueError:
        return False


class _ServerActivity:
    """Thread-safe tracker of active HTTP requests and most recent activity."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_requests = 0
        self._last_activity = time.monotonic()

    def begin_request(self) -> None:
        with self._lock:
            self._active_requests += 1
            self._last_activity = time.monotonic()

    def end_request(self) -> None:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            self._last_activity = time.monotonic()

    def idle_seconds(self, *, has_active_jobs: bool) -> float:
        now = time.monotonic()
        with self._lock:
            if self._active_requests > 0 or has_active_jobs:
                self._last_activity = now
                return 0.0
            return max(0.0, now - self._last_activity)


def _sweep_startup_temp_files(root: ProjectRoot, settings: Settings) -> None:
    """Clean stale store temp files across existing projects before serving commands."""
    if not root.path.is_dir():
        return
    try:
        entries = list(os.scandir(root.path))
    except OSError as exc:
        _LOGGER.warning("startup store temp-file scan failed for %s: %s", root.path, exc)
        return
    for entry in entries:
        entry_path = Path(entry.path)
        if is_symlink_or_junction(entry_path) or not entry.is_dir(follow_symlinks=False):
            continue
        try:
            project_path = root.resolve(entry.name)
            project_root = ProjectRoot(
                project_path,
                use_windows_share_delete_reads=settings.use_windows_share_delete_reads,
            )
            if project_root.resolve("project.json").is_file():
                ProjectStore(project_root).cleanup_stale_temp_files(blocking=True)
        except Exception as exc:  # noqa: BLE001 - startup cleanup failure must be logged without masking other projects.
            _LOGGER.warning(
                "startup store temp-file cleanup failed for project %r: %s", entry.name, exc,
            )


def create_app(
    settings: Settings,
    token: str,
    *,
    job_queues: dict[str, JobQueue] | None = None,
    job_runner: JobRunner | None = None,
    instance_id: str | None = None,
    settings_path: Path | None = None,
    idle_shutdown: bool = False,
    setup_status_provider: Callable[[Settings], dict[str, Any]] | None = None,
) -> FastAPI:
    """Create an app; invalid/non-loopback settings fail immediately at startup."""
    configured = settings
    if not token:
        raise ValueError("a loopback token must be provided")
    configured.register_runtime_secret(token)
    root = ProjectRoot(
        configured.project_root,
        use_windows_share_delete_reads=configured.use_windows_share_delete_reads,
    )
    _sweep_startup_temp_files(root, configured)
    if job_runner is None:
        runtime = _DefaultRuntime(configured, root)
        job_runner = JobRunner(
            lambda project_id: ProjectStore(runtime.project_root(project_id)), configured,
            queue_for=runtime, adapters=runtime.registry,
        )
    runner = job_runner
    status_provider = (
        get_setup_status if setup_status_provider is None else setup_status_provider
    )
    if not callable(status_provider):
        raise TypeError("setup_status_provider must be callable")
    context = OperationContext(
        configured, root, job_queues=job_queues, job_runner=runner, actor="agent",
        instance_id=instance_id, setup_status_provider=status_provider,
    )
    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            shutdown = getattr(runner, "shutdown", None)
            if callable(shutdown):
                await run_in_threadpool(shutdown)
            else:
                close = getattr(runner, "close", None)
                if callable(close):
                    await run_in_threadpool(close)

    app = FastAPI(
        title="Shotwright API",
        version="0.1.0",
        lifespan=lifespan,
    )
    activity = _ServerActivity()
    app.state.settings = configured
    app.state.settings_path = (
        settings_path.expanduser().resolve(strict=False) if settings_path is not None else None
    )
    app.state.settings_file_signature = _settings_file_signature(app.state.settings_path)
    app.state.idle_shutdown_enabled = bool(idle_shutdown)
    app.state.boot_id = secrets.token_hex(8)

    def _settings_changed() -> bool:
        path = app.state.settings_path
        return path is not None and _settings_file_signature(path) != app.state.settings_file_signature

    app.state.loopback_token = token
    app.state.instance_id = instance_id
    app.state.context = context
    app.state.operations = OPERATIONS
    app.state.setup_status_provider = context.manifest_setup_status
    app.state.activity = activity
    app.state.runner = runner

    # All three checks live in one middleware so their order is explicit in the code
    # rather than implied by registration order, which Starlette inverts.
    allowed_hosts = frozenset(
        {name.lower() for name in _LOOPBACK_HOSTNAMES}
        | {"::1"}
        | {f"{name.lower()}:{configured.server.port}" for name in _LOOPBACK_HOSTNAMES}
    )
    # The token is checked in middleware, which runs before routing and so cannot read
    # the operation table; it keys on the verb instead. That the two agree is therefore
    # an invariant, checked here at startup so they cannot drift apart unnoticed.
    for declared in OPERATIONS:
        if declared.mutating != (declared.method in _MUTATING_METHODS):
            raise ValueError(
                f"operation {declared.name!r} is marked mutating={declared.mutating} but "
                f"uses {declared.method}; the loopback-token check keys on the verb"
            )

    @app.middleware("http")
    async def enforce_loopback_policy(request: Request, call_next: Any) -> Any:
        if (
            request.method == "POST"
            and any(
                operation.name in {"cancel_job", "cancel_h3_candidate"}
                and _path_template_matches(operation.path, request.url.path)
                for operation in OPERATIONS
            )
        ):
            # The budget covers path/project validation and the subsequent cancellation
            # wait, including time spent behind a held project store lock.
            request.state.cancel_deadline = time.monotonic() + _CANCEL_WAIT_TIMEOUT_SECONDS
        # Amendment 2 (DNS rebinding). A cross-site simple GET carries no Origin and
        # reads need no token, so an Origin-only check leaves every read exposed: a
        # page whose DNS re-points to 127.0.0.1 is same-origin to the browser, so CORS
        # never engages, and binding to loopback does not help because the attacker's
        # own browser is on loopback. Validating Host is what makes a missing Origin
        # safe, so it runs on every request, reads included, before routing.
        #
        # Starlette's TrustedHostMiddleware cannot serve here, though the contract
        # offers it: it matches on headers["host"].split(":")[0], which reduces both
        # "[::1]" and "[::1]:8765" to "[", so an IPv6 loopback literal can never
        # match, and it answers 400 where this contract requires 403.
        # Exactly one Host is required. HTTP/1.1 permits only one, and accepting the
        # first of several lets an attacker append a header a proxy or the application
        # may disagree about which to honour.
        hosts = request.headers.getlist("host")
        if len(hosts) != 1 or hosts[0].strip().lower() not in allowed_hosts:
            return _error(403, "host_denied",
                          "the Host header is not a configured loopback address")
        origins = request.headers.getlist("origin")
        if len(origins) > 1:
            return _error(403, "origin_denied", "a request carries more than one Origin")
        if origins:
            target = request.url
            try:
                # urlsplit itself raises on a malformed authority such as "http://[",
                # so it has to be inside the guard; it previously sat outside and made
                # a crafted Origin a 500.
                source = urlsplit(origins[0])
                source_port = source.port or (443 if source.scheme == "https" else 80)
                target_port = target.port or (443 if target.scheme == "https" else 80)
            except ValueError:
                return _error(403, "origin_denied", "cross-origin requests are not allowed")
            if (source.scheme.lower(), (source.hostname or "").lower(), source_port) != (
                target.scheme.lower(), (target.hostname or "").lower(), target_port
            ):
                return _error(403, "origin_denied", "cross-origin requests are not allowed")
        # Authentication belongs here, ahead of routing. Inside a route handler it runs
        # after the framework has already read and parsed the body, so an unauthenticated
        # request with a malformed body answered 422 instead of 401, and an
        # unauthenticated multipart request got its parts spooled to disk first.
        expected_settings = request.headers.get("X-Shotwright-Expected-Settings-File")
        expected_project_root = request.headers.get("X-Shotwright-Expected-Project-Root")
        has_expected_identity = expected_settings is not None or expected_project_root is not None
        if request.method in _MUTATING_METHODS or _read_spawns_processes(request) or has_expected_identity:
            supplied = request.headers.get("X-Loopback-Token", "")
            # Compared as bytes: compare_digest rejects a str containing non-ASCII,
            # which a client controls, and that would be a 500 instead of a 401.
            header_valid = hmac.compare_digest(
                supplied.encode("utf-8"), str(app.state.loopback_token).encode("utf-8"),
            )
            cookie_valid = (
                _valid_asset_browser_cookie(request, str(app.state.loopback_token))
                if not header_valid and not has_expected_identity else False
            )
            if not header_valid and not cookie_valid:
                return _error(401, "unauthorized", "a valid loopback token is required")
            request.state.loopback_token_authenticated = header_valid
        if has_expected_identity:
            if expected_settings is None or expected_project_root is None:
                return _error(
                    400,
                    "server_identity_invalid",
                    "both expected settings file and project root are required",
                )
            expected_settings_path = _decode_identity_path(expected_settings)
            expected_root_path = _decode_identity_path(expected_project_root)
            actual_settings_path = app.state.settings_path
            actual_root_path = root.path
            if (
                not _same_resolved_path(expected_settings_path, actual_settings_path)
                or not _same_resolved_path(expected_root_path, actual_root_path)
            ):
                return _error(
                    409, "server_identity_mismatch", "this server uses different files",
                )
        activity.begin_request()
        try:
            response = await call_next(request)
            if has_expected_identity and _settings_changed():
                response.headers["X-Shotwright-Settings-Changed"] = app.state.boot_id
            return response
        finally:
            activity.end_request()

    # Every exception the contract's table covers is mapped by the shared module, so
    # the CLI cannot answer the same failure differently. Registered per concrete type
    # rather than on Exception, so an unmapped error stays a 500 and a visible bug.
    for mapped_type in MAPPED:
        app.add_exception_handler(mapped_type, _mapped_exception)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Framework-raised failures — 404, 405, a missing multipart boundary — otherwise
        # answer Starlette's own {"detail": ...}, so a client would have to parse two
        # error formats from one API. An unmapped *exception* is still a 500 and a bug;
        # this only covers failures the framework itself has already classified.
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "validation_error", str(exc), field="payload")

    for operation in OPERATIONS:
        _register_operation(app, operation, context)

    @app.get("/server-info", include_in_schema=False)
    def server_info() -> dict[str, Any]:
        settings_path_value: Path | None = app.state.settings_path
        return {
            "service": "shotwright",
            "settings_file": str(settings_path_value) if settings_path_value is not None else None,
            "project_root": str(root.path),
            "settings_changed": _settings_changed(),
            "idle_shutdown_enabled": app.state.idle_shutdown_enabled,
        }

    @app.post("/shutdown", include_in_schema=False)
    async def shutdown_server() -> dict[str, Any]:
        unfinished_fn = getattr(runner, "unfinished_job_snapshots", None)
        unfinished: list[dict[str, Any]] = []
        shutdown_fn = getattr(runner, "shutdown", None)
        unconfirmed: list[str] = []
        shutdown_errors: list[str] = []
        if callable(unfinished_fn):
            try:
                snapshots = await run_in_threadpool(unfinished_fn)
                if isinstance(snapshots, list):
                    unfinished = snapshots
            except Exception as exc:  # noqa: BLE001 - still stop the server below.
                shutdown_errors.append(f"unfinished-job snapshot failed: {type(exc).__name__}: {exc}")
        if callable(shutdown_fn):
            try:
                result = await run_in_threadpool(shutdown_fn)
                if isinstance(result, list):
                    unconfirmed = result
            except Exception as exc:  # noqa: BLE001 - still stop the server below.
                shutdown_errors.append(f"runner shutdown failed: {type(exc).__name__}: {exc}")
        try:
            signal_fn = getattr(app.state, "shutdown_signal", None)
            if callable(signal_fn):
                signal_fn()
        except Exception as exc:  # noqa: BLE001 - return the failure instead of masking it.
            shutdown_errors.append(f"server shutdown signal failed: {type(exc).__name__}: {exc}")
        payload = {
            "shutting_down": True,
            "unfinished_jobs": unfinished,
            "unconfirmed_job_ids": unconfirmed,
        }
        if shutdown_errors:
            _LOGGER.error("Shotwright shutdown completed with errors: %s", "; ".join(shutdown_errors))
            payload["shutdown_error"] = "; ".join(shutdown_errors)
        return payload

    # The manifest is deliberately NOT built or cached here. It is derived from the
    # route table on demand by build_manifest(), and storing a copy on app.state would
    # be the duplicated source of truth this contract forbids. This meta-route builds it
    # per request for the same reason; like /openapi.json it is transport, not an
    # operation, so it is outside OPERATIONS and the schema.
    @app.get("/tool-manifest", include_in_schema=False)
    def tool_manifest(request: Request) -> dict[str, Any]:
        # An expired readiness snapshot can run external probes. Use a worker thread
        # so concurrent liveness checks can still answer immediately.
        setup_status_override = None
        fresh_header = request.headers.get(_FRESH_SETUP_STATUS_HEADER, "").lower() == "true"
        fresh_requested = fresh_header or request.query_params.get("fresh") == "true"
        operation_header = request.headers.get(_REFRESH_SETUP_OPERATION_HEADER)
        has_operation_selector = (
            operation_header is not None or "refresh_operation" in request.query_params
        )
        if has_operation_selector:
            operation_name = (
                unquote(operation_header)
                if operation_header is not None
                else request.query_params.get("refresh_operation")
            )
            operation = next(
                (item for item in OPERATIONS if item.name == operation_name),
                None,
            )
            if operation is not None:
                required_stages = tuple(dict.fromkeys((
                    *operation.requires_stages,
                    *operation.requires_any_stages,
                )))
                if required_stages:
                    # A cold stage-gated call asks for a fresh first manifest and gives
                    # its operation hint. Keep that first call narrow to its own stages.
                    setup_status_override = context.refresh_setup_stages(
                        configured, required_stages,
                    )
                elif fresh_requested:
                    setup_status_override = context.manifest_setup_status(
                        configured, refresh=True,
                    )
                else:
                    setup_status_override = context.refresh_setup_stages(configured, ())
            elif fresh_requested:
                setup_status_override = context.manifest_setup_status(configured, refresh=True)
            else:
                setup_status_override = context.cached_manifest_setup_status(configured)
        elif fresh_requested:
            setup_status_override = context.manifest_setup_status(configured, refresh=True)
        return build_manifest(app, setup_status_override=setup_status_override)

    return app


def _register_operation(app: FastAPI, operation: Operation, context: OperationContext) -> None:
    from inspect import Parameter, Signature

    async def endpoint(request: Request, **values: Any) -> Any:
        # No authentication here: the middleware has already enforced the token before
        # the body was read.
        payload = values.pop("payload", None)
        files: list[UploadFile] = values.pop("files", None) or []
        data: dict[str, Any] = (
            payload.model_dump(
                mode="python",
                exclude_unset=operation.exclude_unset,
            )
            if payload is not None else {}
        )
        # Path values are always present; optional form fields are dropped when unset so
        # the operation can tell "not supplied" from a real value.
        data.update({key: value for key, value in values.items() if value is not None})
        if operation.name in {"cancel_job", "cancel_h3_candidate"}:
            data["_cancel_deadline"] = getattr(
                request.state,
                "cancel_deadline",
                time.monotonic() + _CANCEL_WAIT_TIMEOUT_SECONDS,
            )
        if files:
            data["uploads"] = [await _describe_upload(item) for item in files]
        # Reject traversal and path aliases before project reconciliation, locking or
        # dispatch. Existing project ids are replaced with the identifier in project.json
        # so all HTTP state and lock keys use one canonical spelling.
        await run_in_threadpool(
            _validate_and_canonicalize_path_ids,
            context,
            operation,
            data,
            data.get("_cancel_deadline") if operation.name in {
                "cancel_job", "cancel_h3_candidate",
            } else None,
        )
        # First-use reconciliation for ordinary mutations can wait on job locks and
        # delete orphan runtimes; keep it off the event loop. Cancellation skips it so
        # the request deadline covers only the targeted job's bounded cancel path.
        await run_in_threadpool(context.ensure_project_reconciled, operation.name, data)
        if operation.name == "wait_for_job":
            return await _run_wait_operation(operation.invoke, context, data)
        try:
            # OperationContext.dispatch is synchronous. Keep every operation off the
            # event loop by default, including newly added operations, and opt into
            # custom bounded execution only for the long-poll wait operation above.
            result = await run_in_threadpool(operation.invoke, context, data)
        except JobError as exc:
            if (operation.name == "get_audio_review"
                    and exc.kind is JobErrorKind.CORRUPT_ARTIFACT):
                return _error(422, JobErrorKind.CORRUPT_ARTIFACT.value, exc.message)
            raise
        if operation.name in {"inspect_output", "contact_sheet"}:
            if not isinstance(result, bytes):
                raise RuntimeError(f"{operation.name} service returned non-binary image data")
            return Response(
                content=result,
                media_type="image/png",
                headers={"X-Content-Type-Options": "nosniff"},
            )
        if operation.name == "asset_browser":
            response = HTMLResponse(content=_asset_browser_html(result), media_type="text/html")
            if getattr(request.state, "loopback_token_authenticated", False):
                project_id = str(data.get("project_id", ""))
                response.set_cookie(
                    _ASSET_BROWSER_COOKIE,
                    _asset_browser_cookie_value(str(app.state.loopback_token), project_id),
                    max_age=_ASSET_BROWSER_COOKIE_TTL_SECONDS,
                    path=f"/projects/{quote(project_id, safe='')}/assets",
                    httponly=True,
                    samesite="strict",
                )
            return response
        if operation.name == "asset_preview":
            try:
                image_bytes = base64.b64decode(result["data_base64"], validate=True)
            except (KeyError, TypeError, binascii.Error) as exc:
                raise RuntimeError("asset preview service returned invalid encoded image data") from exc
            media_type = result.get("media_type")
            if media_type not in {"image/jpeg", "image/png", "image/webp"}:
                raise RuntimeError("asset preview service returned an unsupported media type")
            return Response(content=image_bytes, media_type=media_type,
                            headers={"X-Content-Type-Options": "nosniff"})
        if operation.name in ASYNC_ADAPTER_OPERATIONS:
            return JSONResponse(status_code=202, content=result)
        return result

    path_names = [part[1:-1] for part in operation.path.split("/") if part.startswith("{")]
    params = [Parameter(name, Parameter.POSITIONAL_OR_KEYWORD, annotation=str)
              for name in path_names]
    params.append(Parameter("request", Parameter.POSITIONAL_OR_KEYWORD, annotation=Request))
    if operation.upload:
        # A multipart surface, so uploaded bytes can be validated by extension, magic
        # bytes and the section 6.1 caps (FR-25). The file list is optional: a caller
        # that sends no file still reaches the operation, and an adapter-absent
        # operation still answers 501 rather than a validation error.
        params.append(Parameter(
            "files", Parameter.POSITIONAL_OR_KEYWORD, default=[],
            annotation=Annotated[list[UploadFile], File()],
        ))
        if operation.request_model is not None:
            for name, model_field in operation.request_model.model_fields.items():
                default = (
                    Parameter.empty if model_field.is_required()
                    else model_field.default_factory() if model_field.default_factory is not None
                    else model_field.default
                )
                params.append(Parameter(
                    name,
                    Parameter.POSITIONAL_OR_KEYWORD,
                    default=default,
                    annotation=Annotated[model_field.annotation, Form()],
                ))
    elif operation.name in {"health", "doctor", "get_reference", "list_references", "get_style_bible",
                            "get_location",
                            "get_camera_profile",
                            "get_location_build_report",
                            "search_assets", "asset_browser", "list_asset_categories",
                            "asset_preview", "search_freesound", "inspect_take_pauses", "list_reviews",
                            "list_shot_outputs", "inspect_output", "contact_sheet",
                                "measure_output", "list_audio_reviews", "report_jobs", "wait_for_job"}:
        for name, model_field in operation.request_model.model_fields.items():
            default = (
                Parameter.empty if model_field.is_required()
                else model_field.default_factory() if model_field.default_factory is not None
                else model_field.default
            )
            query_options: dict[str, Any] = {
                key: value
                for key in ("title", "description", "deprecated")
                if (value := getattr(model_field, key, None)) is not None
            }
            # FastAPI Query supports bounds and allow_inf_nan, but not Pydantic's strict flag.
            constraints = (
                "gt", "ge", "lt", "le", "multiple_of", "allow_inf_nan",
                "min_length", "max_length", "pattern", "max_digits",
                "decimal_places",
            )
            for key in constraints:
                value = getattr(model_field, key, None)
                if value is not None:
                    query_options[key] = value
            for metadata in model_field.metadata:
                for key in constraints:
                    value = getattr(metadata, key, None)
                    if value is not None:
                        query_options[key] = value
            params.append(Parameter(name, Parameter.POSITIONAL_OR_KEYWORD, default=default,
                                    annotation=Annotated[
                                        model_field.annotation, Query(**query_options),
                                    ]))
    elif operation.request_model is not None:
        # Keep a direct model schema for mutating bodies. Models with required fields
        # require the body; models whose fields all default use a default model instance
        # so callers can omit the body without publishing a model-or-null union.
        if operation.mutating and any(
            model_field.is_required()
            for model_field in operation.request_model.model_fields.values()
        ):
            params.append(Parameter(
                "payload", Parameter.POSITIONAL_OR_KEYWORD,
                annotation=Annotated[operation.request_model, Body()],
            ))
        elif operation.mutating:
            # Keep the model as the request schema, but default it at the route
            # boundary so clients may omit a body with no required fields.
            params.append(Parameter(
                "payload", Parameter.POSITIONAL_OR_KEYWORD,
                default=operation.request_model(),
                annotation=Annotated[operation.request_model, Body()],
            ))
        else:
            params.append(Parameter(
                "payload", Parameter.POSITIONAL_OR_KEYWORD, default=None,
                annotation=Annotated[operation.request_model | None, Body()],
            ))
    # A parameter without a default may not follow one that has a default. The
    # upload surface appends a defaulted `files` before the request model's own
    # fields, so a single required model field previously raised
    # "non-default argument follows default argument" and broke construction of
    # every route at once, not just this one. A stable partition keeps each
    # group's declared order while making the signature legal.
    params = (
        [p for p in params if p.default is Parameter.empty]
        + [p for p in params if p.default is not Parameter.empty]
    )
    endpoint.__signature__ = Signature(params, return_annotation=Any)  # type: ignore[attr-defined]
    endpoint.__name__ = operation.name
    endpoint.__doc__ = operation.summary
    app.add_api_route(operation.path, endpoint, methods=[operation.method],
                      name=operation.name, operation_id=operation.name,
                      summary=operation.summary, response_model=None, include_in_schema=True,
                      status_code=202 if operation.name in ASYNC_ADAPTER_OPERATIONS else 200,
                      # These two answer with image bytes, not JSON; say so in OpenAPI so a
                      # generated client picks the right decoder. A plain Response class
                      # stops FastAPI adding its default application/json entry beside them.
                      response_class=(Response if operation.name in {"inspect_output", "contact_sheet", "asset_preview"}
                                      else JSONResponse),
                      responses=({200: {"content": {"image/png": {}}}}
                                 if operation.name in {"inspect_output", "contact_sheet"}
                                 else {200: {"content": {"image/jpeg": {}, "image/png": {}, "image/webp": {}}}}
                                 if operation.name == "asset_preview" else None),
                      openapi_extra={"parameters": [{
                          "name": "X-Loopback-Token",
                          "in": "header",
                          "required": True,
                          "schema": {"type": "string"},
                          "description": "Loopback token required for mutations.",
                      }]} if operation.mutating else None)


class _CpuWorker:
    """Worker identity for CPU-only PostProfile work; it never acquires a GPU lease."""

    def unload(self) -> None:
        return None

    def terminate(self) -> bool:
        return True

    def respawn(self) -> int:
        return 0

    def pid(self) -> int | None:
        return None

    def confirm_stopped(self) -> bool:
        return True


class _RuntimeAdapter:
    def __init__(self, runtime: _DefaultRuntime, kind: AdapterKind) -> None:
        self.runtime, self.kind = runtime, kind
        # Per calling thread: the runner installs the check on the thread that then calls
        # `invoke`, so jobs running concurrently on this adapter keep their own.
        self._local = threading.local()

    def set_cancel_check(self, check: Any) -> None:
        self._local.cancel_check = check

    def set_project_lock(self, lock: Any) -> None:
        self._local.project_lock = lock

    def set_finalization_check(self, check: Any) -> None:
        self._local.finalization_check = check

    def invoke(self, request: Any, job: Any, *, queue: JobQueue) -> Any:
        adapter = self.runtime.adapter_for(queue.root, self.kind)
        from orchestrator.service.runner import _AdapterShim

        shim = _AdapterShim(self.kind, adapter, self.runtime.settings)
        shim.cancel_check = getattr(self._local, "cancel_check", None)
        shim.project_lock = getattr(self._local, "project_lock", None)
        shim.begin_finalization = getattr(self._local, "finalization_check", None)
        try:
            return shim.invoke(request, job, queue=queue)
        finally:
            self._local.cancel_check = None
            self._local.project_lock = None
            self._local.finalization_check = None

    def close(self) -> None:
        self.runtime.close()


class _DefaultRuntime:
    """Lazily build project/kind adapter queues after HTTP/CLI submission returns."""

    def __init__(self, settings: Settings, root: ProjectRoot) -> None:
        self.settings, self.root = settings, root
        self._lock = __import__("threading").RLock()
        self._queues: dict[tuple[str, AdapterKind], JobQueue] = {}
        self._adapters: dict[tuple[str, AdapterKind], Any] = {}
        #: One canonical ProjectRoot per path. `MinimaxH3Adapter.generate_managed`
        #: compares `queue.root is self.root`, so an adapter and the queue that drives it
        #: must hold the SAME instance, not merely equal paths. Both this class and
        #: `OperationContext` previously minted a fresh ProjectRoot on every call while
        #: `adapter_for` cached by path string and stored whichever instance reached it
        #: first -- so the runtime-presence pre-check in `generate_h3_candidate` cached an
        #: adapter against the context's instance, `for_kind` then built the queue around
        #: a different one, and every H3 job failed its identity guard before generating.
        self._roots: dict[str, ProjectRoot] = {}
        self._nvml: Any = None
        self.registry = AdapterRegistry({kind: _RuntimeAdapter(self, kind) for kind in AdapterKind})

    def _canonical_root(self, path: Any) -> ProjectRoot:
        """The single ProjectRoot instance this runtime uses for `path`."""
        key = str(path)
        with self._lock:
            root = self._roots.get(key)
            if root is None:
                root = ProjectRoot(
                    path,
                    use_windows_share_delete_reads=self.settings.use_windows_share_delete_reads,
                )
                self._roots[key] = root
            return root

    def project_root(self, project_id: str) -> ProjectRoot:
        try:
            root_info = os.stat(self.root.path)
        except FileNotFoundError as exc:
            raise ProjectStorageUnavailable(
                f"project storage unavailable: configured project_root {self.root.path} does not exist"
            ) from exc
        except OSError as exc:
            raise ProjectStorageUnavailable(
                f"project storage unavailable at {self.root.path}: {exc}"
            ) from exc
        import stat
        if not stat.S_ISDIR(root_info.st_mode):
            raise ProjectStorageUnavailable(
                f"project storage unavailable: configured project_root {self.root.path} is not a directory"
            )
        path = self.root.resolve(project_id)
        try:
            info = os.stat(path)
        except FileNotFoundError as exc:
            # Distinguish an unknown project on a readable volume from a drive
            # that vanished after the initial configured-root check.
            _ensure_project_root_storage_readable(self.root)
            raise RecordNotFound(f"project {project_id!r} does not exist") from exc
        except OSError as exc:
            raise ProjectStorageUnavailable(
                f"project storage unavailable for {project_id!r}: {exc}"
            ) from exc
        if not stat.S_ISDIR(info.st_mode):
            raise RecordNotFound(f"project {project_id!r} does not exist")
        return self._canonical_root(path)

    def adapter_for(self, project_root: ProjectRoot, kind: AdapterKind) -> Any:
        # Canonicalised so a caller that built its own ProjectRoot for the same path --
        # `OperationContext._project_root` does -- still yields an adapter whose `root`
        # is the instance `for_kind` will put in the queue.
        project_root = self._canonical_root(project_root.path)
        key = (str(project_root.path), kind)
        with self._lock:
            if key not in self._adapters:
                if kind is AdapterKind.LOCATION_BUILD:
                    from orchestrator.adapters.blender.location_builder import LocationBuildAdapter
                    adapter = LocationBuildAdapter(project_root, self.settings)
                elif kind in {AdapterKind.SCENE, AdapterKind.RENDER}:
                    from orchestrator.adapters.blender.runner import BlenderAdapter
                    adapter = BlenderAdapter(project_root, self.settings)
                elif kind in {AdapterKind.GENERATE, AdapterKind.PROP_REFERENCE}:
                    from orchestrator.adapters.comfyui.runner import ComfyAdapter
                    adapter = ComfyAdapter(project_root, self.settings)
                elif kind is AdapterKind.PROP_MESH:
                    from orchestrator.adapters.comfyui.trellis_runner import TrellisAdapter
                    adapter = TrellisAdapter(project_root, self.settings)
                elif kind is AdapterKind.PROP_TURNTABLE:
                    from orchestrator.adapters.blender.runner import BlenderAdapter
                    adapter = BlenderAdapter(project_root, self.settings)
                elif kind is AdapterKind.SURFACE_MAPS:
                    from orchestrator.adapters.matfuse.runner import MatFuseAdapter
                    adapter = MatFuseAdapter(project_root, self.settings)
                elif kind is AdapterKind.H3_CANDIDATE:
                    from orchestrator.adapters.minimax_h3 import MinimaxH3Adapter
                    adapter = MinimaxH3Adapter(project_root, effective_h3_settings(self.settings))
                elif kind is AdapterKind.TTS_INDEXTTS2:
                    from orchestrator.adapters.tts import IndexTTS2Adapter
                    adapter = IndexTTS2Adapter(project_root, effective_indextts2_settings(self.settings))
                elif kind is AdapterKind.GENERATE_AUDIO:
                    from orchestrator.adapters.comfyui.audio_runner import StableAudioAdapter
                    adapter = StableAudioAdapter(
                        project_root, effective_stable_audio_settings(self.settings),
                    )
                elif kind is AdapterKind.AUDIO_POST:
                    from orchestrator.adapters.audiopost import AudioPostAdapter
                    adapter = AudioPostAdapter(project_root, self.settings)
                elif kind is AdapterKind.PERFORMANCE_EDIT:
                    from orchestrator.adapters.perfedit import PerformanceEditAdapter
                    adapter = PerformanceEditAdapter(project_root, self.settings)
                elif kind is AdapterKind.DEGRADE:
                    from orchestrator.adapters.postprofile.runner import PostProfileAdapter
                    adapter = PostProfileAdapter(project_root, self.settings)
                elif kind is AdapterKind.ASSEMBLE:
                    from orchestrator.adapters.timeline.job import CutAssemblyAdapter
                    adapter = CutAssemblyAdapter(project_root, self.settings)
                elif kind is AdapterKind.EXPORT:
                    from orchestrator.adapters.export.package import ProjectExportAdapter
                    adapter = ProjectExportAdapter(project_root, self.settings)
                elif kind is AdapterKind.AUDIO_REVIEW:
                    from orchestrator.adapters.qwen.job import QwenAudioReviewAdapter
                    adapter = QwenAudioReviewAdapter(project_root, self.settings)
                elif kind is AdapterKind.AGY_AUDIO_REVIEW:
                    from orchestrator.adapters.agy.job import AgyAudioReviewAdapter
                    adapter = AgyAudioReviewAdapter(project_root, self.settings)
                else:
                    raise ValueError(f"no adapter is defined for {kind.value}")
                self._adapters[key] = adapter
            return self._adapters[key]

    def queue_for(self, project_id: str) -> JobQueue:
        return self.for_kind(project_id, AdapterKind.RENDER)

    def __call__(self, project_id: str) -> JobQueue:
        return self.queue_for(project_id)

    def for_kind(self, project_id: str, kind: AdapterKind) -> JobQueue:
        root = self.project_root(project_id)
        key = (str(root.path), kind)
        with self._lock:
            if key in self._queues:
                return self._queues[key]
            adapter = self.adapter_for(root, kind)
            queue_settings = (adapter.settings if kind in {
                AdapterKind.H3_CANDIDATE, AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_REVIEW,
                AdapterKind.AGY_AUDIO_REVIEW,
                AdapterKind.GENERATE_AUDIO,
            }
                              else self.settings)
            if self._nvml is None:
                self._nvml = LazyNvmlProbe(PynvmlProbe)
            worker = getattr(adapter, "worker", _CpuWorker())
            repo_root = ProjectRoot(__import__("pathlib").Path(__file__).resolve().parents[2])
            lease = GpuLease(root, queue_settings, nvml=self._nvml, worker=worker,
                             execution_slot=GpuExecutionSlot(repo_root))
            queue = JobQueue(root, queue_settings, lease, ProjectStore(root), nvml=self._nvml,
                             host=SystemHostResources(), quarantine=ProjectQuarantine(root),
                             admission_wait_seconds=queue_settings.resources.admission_wait_seconds,
                             reclaim_idle_workers=lambda: self.reclaim_idle_workers(keep=worker),
                             # Audio reviews write one immutable project report per job ID, and
                             # single-attempt GPU generation / location-build kinds must never
                             # automatically retry.
                             attempt_limit=1 if kind in {
                                 AdapterKind.AUDIO_REVIEW, AdapterKind.AGY_AUDIO_REVIEW,
                                 AdapterKind.LOCATION_BUILD,
                                 AdapterKind.GENERATE_AUDIO, AdapterKind.TTS_INDEXTTS2,
                                 AdapterKind.H3_CANDIDATE,
                                 AdapterKind.PROP_REFERENCE, AdapterKind.PROP_MESH,
                                 AdapterKind.PROP_TURNTABLE, AdapterKind.SURFACE_MAPS,
                             } else None)
            self._queues[key] = queue
            return queue

    def reclaim_idle_workers(self, *, keep: object) -> list[tuple[str, float]]:
        """Stop Shotwright's own idle resident ComfyUI servers except ``keep``'s.

        The caller holds the shared GPU slot, so no other GPU worker is serving a job;
        ``OwnedComfyWorker.stop_if_idle`` still refuses any worker with an active epoch or
        attempt, and only touches the child process Shotwright started.
        """
        from orchestrator.adapters.comfyui.runtime import OwnedComfyWorker

        with self._lock:
            candidates = [(kind, adapter) for (_root, kind), adapter in self._adapters.items()]
        stopped: list[tuple[str, float]] = []
        for kind, adapter in candidates:
            worker = getattr(adapter, "worker", None)
            if not isinstance(worker, OwnedComfyWorker) or worker is keep:
                continue
            freed_gb = worker.stop_if_idle()
            if freed_gb is not None:
                stopped.append((f"{kind.value} ComfyUI server", freed_gb))
        return stopped

    def close(self) -> None:
        with self._lock:
            adapters = tuple(self._adapters.values())
            self._adapters.clear()
            self._queues.clear()
        first: Exception | None = None
        for adapter in adapters:
            close = getattr(adapter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - close every adapter, then report first failure.
                    first = first or exc
        if first is not None:
            raise first


def get_tool_manifest(app: FastAPI) -> dict[str, Any]:
    """Return the generated agent tool manifest."""
    return build_manifest(app)


def serve(
    settings: Settings,
    token: str,
    *,
    job_queues: dict[str, JobQueue] | None = None,
    instance_id: str | None = None,
    settings_path: Path | None = None,
    exit_on_stdin_eof: bool = False,
    idle_shutdown: bool = False,
    idle_shutdown_seconds: float | None = None,
) -> None:
    """Run the local server at the validated bind address and port from Settings."""
    import sys

    import uvicorn

    try:
        faulthandler.enable(all_threads=True)
    except Exception:  # noqa: BLE001 - captured streams in tests may lack fileno().
        pass
    ensure_process_job_object()
    idle_timeout = (
        float(settings.server.idle_shutdown_seconds)
        if idle_shutdown_seconds is None
        else float(idle_shutdown_seconds)
    )
    if not math.isfinite(idle_timeout) or idle_timeout <= 0:
        raise ValueError("idle_shutdown_seconds must be a positive finite number")

    app = create_app(
        settings,
        token,
        job_queues=job_queues,
        instance_id=instance_id,
        settings_path=settings_path,
        idle_shutdown=idle_shutdown,
    )
    if not exit_on_stdin_eof and not idle_shutdown:
        app.state.shutdown_signal = lambda: signal.raise_signal(signal.SIGINT)
        uvicorn.run(
            app,
            host=settings.server.host,
            port=settings.server.port,
        )
        return

    config = uvicorn.Config(
        app,
        host=settings.server.host,
        port=settings.server.port,
    )
    server = uvicorn.Server(config=config)
    stop_event = threading.Event()
    activity: _ServerActivity = app.state.activity
    runner = app.state.runner

    def _request_exit() -> None:
        stop_event.set()
        server.should_exit = True

    app.state.shutdown_signal = _request_exit

    if exit_on_stdin_eof:
        stdin_stream = getattr(sys.stdin, "buffer", sys.stdin)

        def _watch_stdin_eof() -> None:
            try:
                if stdin_stream is not None:
                    while not stop_event.is_set():
                        chunk = stdin_stream.read(4096)
                        if not chunk:
                            break
            except (OSError, ValueError):
                pass
            finally:
                _request_exit()

        threading.Thread(
            target=_watch_stdin_eof, name="stdin-eof-watcher", daemon=True
        ).start()

    if idle_shutdown:

        def _watch_idle() -> None:
            poll_interval = min(1.0, max(0.05, idle_timeout / 10.0))
            while not stop_event.wait(poll_interval):
                has_jobs_fn = getattr(runner, "has_active_or_pending_jobs", None)
                has_jobs = bool(has_jobs_fn()) if callable(has_jobs_fn) else False
                if activity.idle_seconds(has_active_jobs=has_jobs) >= idle_timeout:
                    _request_exit()
                    return

        threading.Thread(
            target=_watch_idle, name="idle-shutdown-watcher", daemon=True
        ).start()

    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
    if not server.started:
        sys.exit(3)
