"""Asynchronous adapter dispatch with append-only, version-bound outputs."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from orchestrator.adapters.blender.runner import RenderRequest
from orchestrator.adapters.comfyui.workflow import ImageRequest
from orchestrator.adapters.postprofile.profile import PostProfileSpec, ProfileValidationError
from orchestrator.adapters.postprofile.runner import DegradeRequest
from orchestrator.domain.base import Invalidation, ShotStatus
from orchestrator.domain.entities import (
    CameraProfile,
    Episode,
    EpisodeOutput,
    GenerationRun,
    Job,
    Location,
    PostStage,
    Script,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.domain.invalidation import field_invalidation
from orchestrator.domain.state import (
    TransitionContext,
    TransitionError,
    check_transition,
)
from orchestrator.jobs.journal import (
    JOB_DIRECTORY,
    TERMINAL_STATES,
    append_job,
    canonical_job_id,
    discover_job_ids,
    job_record_lock,
    read_job,
    read_job_records,
    stamp_job_state,
    utc_now_iso,
)
from orchestrator.jobs.lease import (
    ProcessLockBusy,
    current_process_identity,
    process_identity_status,
    reclaim_stale_gpu_lease,
)
from orchestrator.jobs.queue import AdmissionShortage, JobQueue
from orchestrator.jobs.runtime_ownership import cleanup_orphan_runtimes
from orchestrator.platform.containment import (
    AppendDeadlineExceeded,
    ContainmentError,
    ProjectRoot,
)
from orchestrator.platform.errors import JobError, JobErrorKind, failure_diagnostics
from orchestrator.platform.settings import Settings
from orchestrator.service.compose import camera_profile_for_render, compose_degrade_request
from orchestrator.store.json_store import (
    CommandDeadlineExceeded,
    ProjectStore,
    RecordNotFound,
    VersionConflict,
)

_LOGGER = logging.getLogger(__name__)

# Location previews are flagged when most pixels are near black, or the median
# Rec. 709 luma is at or below this 8-bit sRGB threshold.
_LOCATION_PREVIEW_NEAR_BLACK_LUMA = 16.0
_LOCATION_PREVIEW_NEAR_BLACK_FRACTION = 0.75


class ResultNotFinished(RuntimeError):
    """The requested run or job exists and has not finished yet."""

    def __init__(
        self,
        message: str,
        *,
        run_id: str | None = None,
        job_id: str | None = None,
        state: str | None = None,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.job_id = job_id
        self.state = state
        self.remediation = remediation


class AdapterKind(StrEnum):
    LOCATION_BUILD = "location_build"
    SCENE = "scene"
    RENDER = "render"
    GENERATE = "generate"
    DEGRADE = "degrade"
    H3_CANDIDATE = "h3_candidate"
    TTS_INDEXTTS2 = "tts_indextts2"
    GENERATE_AUDIO = "generate_audio"
    AUDIO_POST = "audio_post"
    PERFORMANCE_EDIT = "performance_edit"
    ASSEMBLE = "cut_assembly"
    EXPORT = "export"
    AUDIO_REVIEW = "qwen_audio_review"
    AGY_AUDIO_REVIEW = "agy_audio_review"
    PROP_REFERENCE = "prop_reference"
    PROP_MESH = "prop_mesh"
    PROP_TURNTABLE = "prop_turntable"
    SURFACE_MAPS = "surface_maps"


#: Both operations bind an Episode mutation token without changing a Shot.
_EPISODE_KINDS = frozenset({AdapterKind.ASSEMBLE, AdapterKind.EXPORT})
#: Kinds that never take the GPU lease: they pass CPU admission and run outside the GPU lock.
_CPU_KINDS = frozenset({
    AdapterKind.SCENE, AdapterKind.DEGRADE, AdapterKind.AUDIO_POST,
    AdapterKind.PERFORMANCE_EDIT, *_EPISODE_KINDS, AdapterKind.AGY_AUDIO_REVIEW,
})
#: Kinds that run under the GPU lease and shared execution slot.
_GPU_KINDS = frozenset({
    AdapterKind.LOCATION_BUILD,
    AdapterKind.RENDER, AdapterKind.GENERATE, AdapterKind.H3_CANDIDATE,
    AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_REVIEW,
    AdapterKind.GENERATE_AUDIO,
    AdapterKind.PROP_REFERENCE, AdapterKind.PROP_MESH, AdapterKind.PROP_TURNTABLE,
    AdapterKind.SURFACE_MAPS,
})
_AUDIO_REVIEW_KINDS = frozenset({AdapterKind.AUDIO_REVIEW, AdapterKind.AGY_AUDIO_REVIEW})
_SHORT_KINDS = frozenset({
    AdapterKind.PROP_TURNTABLE,
    AdapterKind.LOCATION_BUILD,
    AdapterKind.SCENE,
})
_SHORT_RENDER_MODES = frozenset({"preview", "still"})


class JobQueueClass(StrEnum):
    SHORT = "short"
    LONG = "long"
    AUDIO_REVIEW = "audio_review"


def _saved_request_payload(root: ProjectRoot, job_id: str) -> Any:
    try:
        record = json.loads(root.read_text(f"{JOB_DIRECTORY}/requests/{job_id}.json", encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, ContainmentError):
        return None
    if isinstance(record, Mapping):
        return record.get("payload")
    return None


def classify_job(
    kind: AdapterKind | str | None,
    payload: Any = None,
    *,
    root: ProjectRoot | None = None,
    job_id: str | None = None,
) -> JobQueueClass:
    """Classify a job into short (first class), long (second class), or audio_review.

    First class (``SHORT``): prop turntables, location builds, scene builds, single
    stills, and previews. Second class (``LONG``): master renders and everything else.
    Agy audio reviews keep their own lane.
    """
    if isinstance(kind, AdapterKind):
        adapter_kind = kind
    elif isinstance(kind, str):
        try:
            adapter_kind = AdapterKind(kind)
        except ValueError:
            return JobQueueClass.LONG
    else:
        return JobQueueClass.LONG
    if adapter_kind is AdapterKind.AGY_AUDIO_REVIEW:
        return JobQueueClass.AUDIO_REVIEW
    if adapter_kind in _SHORT_KINDS:
        return JobQueueClass.SHORT
    if adapter_kind is AdapterKind.RENDER:
        effective_payload = payload
        if effective_payload is None and root is not None and isinstance(job_id, str) and job_id:
            effective_payload = _saved_request_payload(root, job_id)
        body = (
            effective_payload.get("request", effective_payload)
            if isinstance(effective_payload, Mapping)
            else effective_payload
        )
        mode = body.get("mode") if isinstance(body, Mapping) else getattr(body, "mode", None)
        if isinstance(mode, Enum):
            mode = mode.value
        if isinstance(mode, str) and mode in _SHORT_RENDER_MODES:
            return JobQueueClass.SHORT
    return JobQueueClass.LONG


def classify_request(request: AdapterRequest) -> JobQueueClass:
    """Classify an in-memory ``AdapterRequest`` via ``classify_job``."""
    return classify_job(request.kind, request.payload)
#: Kinds whose output is a candidate/take beside the Shot: payload `{"request": ..., "expected_version": ...}`,
#: a `run_id` of their own, and no change to the Shot, its status or its ShotOutputs.
_SIDECAR_KINDS = frozenset({
    AdapterKind.H3_CANDIDATE, AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_POST,
    AdapterKind.PERFORMANCE_EDIT,
    AdapterKind.GENERATE_AUDIO,
})
#: Kinds whose success registers a take Asset, so a cancel must resolve to exactly one outcome.
_TAKE_KINDS = frozenset({
    AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_POST,
    AdapterKind.PERFORMANCE_EDIT,
    AdapterKind.GENERATE_AUDIO,
})
_PROP_KINDS = frozenset({
    AdapterKind.PROP_REFERENCE, AdapterKind.PROP_MESH, AdapterKind.PROP_TURNTABLE,
    AdapterKind.SURFACE_MAPS,
})
_PROP_ASSET_KINDS = frozenset({AdapterKind.PROP_REFERENCE, AdapterKind.SURFACE_MAPS})
#: GPU kinds that never automatically retry (single queue attempt).
_SINGLE_ATTEMPT_GPU_KINDS = frozenset({
    AdapterKind.LOCATION_BUILD,
    AdapterKind.GENERATE_AUDIO,
    AdapterKind.TTS_INDEXTTS2,
    AdapterKind.H3_CANDIDATE,
    AdapterKind.AUDIO_REVIEW,
    *_PROP_KINDS,
})


@dataclass(frozen=True)
class AdapterRequest:
    kind: AdapterKind
    payload: Any
    record_id: str
    record_version: int
    episode_id: str | None = None
    required_vram_gb: float = 0.0
    required_ram_gb: float = 0.0
    required_disk_gb: float = 0.0
    binding: Literal["shot", "project", "location"] = "shot"

    @property
    def is_analog_degrade(self) -> bool:
        return (
            self.kind is AdapterKind.DEGRADE
            and isinstance(self.payload, DegradeRequest)
            and self.payload.camera_profile.analog_artifacts.active
        )


@dataclass(frozen=True)
class AdapterResult:
    artifact_path: str
    value: Any = None


class Adapter(Protocol):
    def invoke(self, request: AdapterRequest, job: Job, *, queue: JobQueue) -> AdapterResult: ...
    def close(self) -> None: ...


class AdapterRegistry:
    def __init__(self, adapters: Mapping[AdapterKind, Adapter] | None = None) -> None:
        self._adapters = dict(adapters or {})

    def register(self, kind: AdapterKind, adapter: Adapter) -> None:
        if kind in self._adapters:
            raise ValueError(f"adapter already registered for {kind.value}")
        self._adapters[kind] = adapter

    def get(self, kind: AdapterKind) -> Adapter:
        try:
            return self._adapters[kind]
        except KeyError as exc:
            raise KeyError(f"no adapter registered for {kind.value}") from exc

    def close(self) -> None:
        first: Exception | None = None
        for adapter in self._adapters.values():
            try:
                adapter.close()
            except Exception as exc:  # noqa: BLE001 - close every adapter, then report first failure.
                first = first or exc
        if first is not None:
            raise first


class _AdapterShim:
    def __init__(self, kind: AdapterKind, adapter: Any, settings: Settings) -> None:
        self.kind, self.adapter, self.settings = kind, adapter, settings
        self.cancel_check: Callable[[], bool] | None = None
        self.project_lock: Any | None = None
        self.begin_finalization: Callable[[], bool] | None = None

    def invoke(self, request: AdapterRequest, job: Job, *, queue: JobQueue) -> AdapterResult:
        payload = request.payload
        if self.kind is AdapterKind.LOCATION_BUILD:
            from orchestrator.adapters.blender.location_builder import (
                LocationBuildRequest,
                LocationPreviewView,
            )

            if not isinstance(payload, dict):
                raise JobError(JobErrorKind.INVALID_MANIFEST, "Location build payload must be an object")
            views = tuple(
                item if isinstance(item, LocationPreviewView)
                else LocationPreviewView(**item)
                for item in payload.get("preview_views", ())
            )
            model = LocationBuildRequest(
                location_id=request.record_id,
                location_version=request.record_version,
                run_id=job.run_id or payload.get("run_id", ""),
                preview_views=views,
            )
            result = self.adapter.build_managed(
                model, job, queue=queue,
                cancel=self.cancel_check or _cancel_callback(payload),
            )
            return AdapterResult(artifact_path=result.report_path, value=result)
        if self.kind is AdapterKind.H3_CANDIDATE:
            from orchestrator.adapters.minimax_h3 import H3Request
            model = H3Request.model_validate(payload.get("request") if isinstance(payload, dict) else payload)
            result = self.adapter.generate_managed(
                model, job, queue=queue,
                cancel=self.cancel_check or _cancel_callback(request.payload),
            )
            return AdapterResult(artifact_path=result.av_path, value=result)
        if self.kind in _TAKE_KINDS:
            return self.adapter.invoke(request, job, queue=queue, cancel=self.cancel_check)
        if self.kind is AdapterKind.EXPORT:
            result = self.adapter.invoke(
                request, job, queue=queue,
                cancel=self.cancel_check or _cancel_callback(request.payload),
                begin_finalization=self.begin_finalization,
            )
            return AdapterResult(artifact_path=result["output_path"], value=result)
        if self.kind is AdapterKind.ASSEMBLE:
            receipt = self.adapter.invoke(
                request,
                job,
                queue=queue,
                cancel=self.cancel_check or _cancel_callback(request.payload),
            )
            if not isinstance(receipt, EpisodeOutput):
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               "cut assembly adapter returned no EpisodeOutput receipt")
            return AdapterResult(artifact_path=receipt.relative_path, value=receipt)
        if self.kind is AdapterKind.AGY_AUDIO_REVIEW:
            return self.adapter.invoke(
                request, job, queue=queue,
                cancel=self.cancel_check or _cancel_callback(request.payload),
                project_lock=self.project_lock,
                begin_finalization=self.begin_finalization,
            )
        if self.kind is AdapterKind.AUDIO_REVIEW:
            return self.adapter.invoke(
                request, job, queue=queue,
                cancel=self.cancel_check or _cancel_callback(request.payload),
            )
        if self.kind in _PROP_KINDS:
            prop_request = _payload_body(payload)
            cancel = self.cancel_check or _cancel_callback(request.payload)
            if self.kind is AdapterKind.PROP_REFERENCE:
                image_request = getattr(prop_request, "image_request", None)
                if image_request is None:
                    raise JobError(JobErrorKind.INVALID_MANIFEST,
                                   "prop reference payload has no PropImageRequest")
                result = self.adapter.generate_managed(image_request, job, queue=queue, cancel=cancel)
                if not result.image_paths:
                    raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                                   "ComfyUI returned no prop reference image")
                return AdapterResult(artifact_path=result.image_paths[0], value=result)
            if self.kind is AdapterKind.PROP_TURNTABLE:
                result = self.adapter.render_turntable_managed(
                    prop_request, job, queue=queue, cancel=cancel,
                )
                return AdapterResult(artifact_path=result.image_path, value=result)
            result = self.adapter.invoke(prop_request, job, queue=queue, cancel=cancel)
            artifact = (
                result.mesh_path if self.kind is AdapterKind.PROP_MESH
                else result.result_path
            )
            return AdapterResult(artifact_path=artifact, value=result)
        if isinstance(payload, dict):
            payload = payload.get("request", payload)
        if self.kind is AdapterKind.SCENE:
            model = RenderRequest.model_validate(payload)

            last_persisted_progress = float(job.progress)
            last_persisted_at = time.monotonic()

            def persist_scene_progress(progress: float) -> None:
                nonlocal last_persisted_progress, last_persisted_at
                now = time.monotonic()
                if progress > last_persisted_progress and (
                    progress - last_persisted_progress >= 0.05
                    or progress >= 1.0
                    or now - last_persisted_at >= 2.0
                ):
                    queue._persist(job)
                    last_persisted_progress = progress
                    last_persisted_at = now

            result = self.adapter.assemble_scene(
                model, job,
                cancel=self.cancel_check or _cancel_callback(request.payload),
                progress_callback=persist_scene_progress,
            )
            artifact = result.scene_path
        elif self.kind is AdapterKind.RENDER:
            model = RenderRequest.model_validate(payload)
            render_managed = getattr(self.adapter, "render_managed", None)
            render = render_managed if callable(render_managed) else self.adapter.render
            result = render(model, job, queue=queue,
                            cancel=self.cancel_check or _cancel_callback(request.payload))
            if model.mode == "master":
                artifact = result.master_path
                if not artifact:
                    raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                                   "master render returned no assembled master file",
                                   job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
            else:
                artifact = result.frame_paths[0] if result.frame_paths else result.blend_path
        elif self.kind is AdapterKind.GENERATE:
            result = self.adapter.generate_managed(
                ImageRequest.model_validate(payload), job, queue=queue,
                cancel=self.cancel_check or _cancel_callback(request.payload),
            )
            if not result.image_paths:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI returned no image outputs")
            artifact = result.image_paths[0]
        else:
            degradation = DegradeRequest.model_validate(payload)
            mapped = postprofile_spec_from_camera(degradation.camera_profile, degradation.profile)
            degradation = degradation.model_copy(update={"profile": mapped})
            result = self.adapter.degrade(
                degradation,
                cancel=self.cancel_check or _cancel_callback(request.payload),
            )
            artifact = result.output_path
        return AdapterResult(artifact_path=artifact, value=result)

    def close(self) -> None:
        close = getattr(self.adapter, "close", None)
        if callable(close):
            close()


def _cancel_callback(payload: Any) -> Callable[[], bool] | None:
    # The contract's request is frozen and deliberately contains no runner state.
    return payload.get("cancel_check") if isinstance(payload, dict) else None


class JobRunner:
    """Persist immediately, run one adapter at a time, and record without rebinding."""

    def __init__(self, store_for: Callable[[str], ProjectStore], settings: Settings,
                 *, queue_for: Callable[[str], JobQueue], adapters: AdapterRegistry,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store_for, self.settings = store_for, settings
        self.queue_for, self.adapters, self.clock = queue_for, adapters, clock
        self.owner_pid, self.owner_create_time = current_process_identity()
        # Lock order: a per-job OS lock is acquired before this condition. Never take
        # a job lock or write a journal while holding the condition; lock-free read_job
        # snapshots are allowed here.
        self._condition = threading.Condition()
        self._pending: deque[tuple[str, AdapterRequest, Job]] = deque()
        # Also reserves a queued cancellation while its terminal snapshot is written.
        self._submitting: set[tuple[str, str]] = set()
        self._submitting_jobs: dict[tuple[str, str], Job] = {}
        self._cancelled: set[tuple[str, str]] = set()
        #: Jobs whose result is being registered; a cancel no longer applies to them.
        self._finalizing: set[tuple[str, str]] = set()
        self._active: dict[tuple[str, str], AdapterRequest] = {}
        self._active_jobs: dict[tuple[str, str], Job] = {}
        # Threads are launched per queued job. Separate per-project class tickets preserve
        # submission order within short and long work. The project owner gate gives
        # queued short jobs priority without relying on unfair lock acquisition.
        self._kind_start_assigned: dict[str, int] = {}
        self._kind_start_next: dict[str, int] = {}
        self._kind_start_skipped: dict[str, set[int]] = {}
        self._project_owner: dict[str, tuple[str, str]] = {}
        self._turn_locked_owners: dict[str, tuple[str, str]] = {}
        # Terminal snapshots retained after a journal failure, including exports
        # whose package rename succeeded before the completed append failed.
        self._failed_unpersisted: dict[tuple[str, str], Job] = {}
        self._project_locks: dict[str, threading.Lock] = {}
        self._reconcile_lock = threading.Lock()
        self._reconciled_projects: set[str] = set()
        self._closed = False
        self._closing = False
        self._shutdown_lock = threading.Lock()
        self._adapters_closed = False
        self._gpu_lock = threading.Lock()
        self._worker = threading.Thread(target=self._dispatch, name="adapter-job-runner", daemon=True)
        self._worker.start()

    def _job_is_tracked_locked(self, key: tuple[str, str]) -> bool:
        """Whether this runner has reserved or currently owns the job in memory."""
        return (
            key in self._submitting
            or key in self._active
            or key in self._finalizing
            or any((project_id, job.job_id) == key for project_id, _request, job in self._pending)
        )

    @staticmethod
    def _append_job_before_deadline(
        root: ProjectRoot,
        job: Job,
        deadline: float,
    ) -> bool:
        """Append a snapshot while retrying the per-job lock only until deadline."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                with job_record_lock(root, job.job_id, blocking=False):
                    if time.monotonic() >= deadline:
                        return False
                    append_job(root, job, lock_held=True, append_deadline=deadline)
                return True
            except AppendDeadlineExceeded:
                return False
            except ProcessLockBusy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(0.01, remaining))

    @contextmanager
    def _timed_recovery_locks(
        self,
        root: ProjectRoot,
        project_lock: threading.Lock,
        job_id: str,
        deadline: float,
    ) -> Iterator[bool]:
        """Acquire per-job and project locks before ``deadline`` without disturbing incumbents."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield False
                return
            try:
                with job_record_lock(root, job_id, blocking=False):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        yield False
                        return
                    if not project_lock.acquire(
                        timeout=min(remaining, threading.TIMEOUT_MAX),
                    ):
                        yield False
                        return
                    try:
                        if time.monotonic() >= deadline:
                            yield False
                            return
                        yield True
                        return
                    finally:
                        project_lock.release()
            except ProcessLockBusy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    yield False
                    return
                time.sleep(min(0.01, remaining))

    def _job_owner_conflict(self, job: Job, message: str) -> VersionConflict:
        conflict = VersionConflict(
            f"job {job.job_id!r} owner",
            job.owner_pid if type(job.owner_pid) is int else -1,
            self.owner_pid,
            job,
        )
        conflict.args = (message,)
        return conflict

    def _recover_job_locked(
        self,
        project_store: ProjectStore,
        job: Job,
        *,
        owner_status: str,
        project_lock: threading.Lock | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """Replay a job's saved terminal hook and append its failed snapshot.

        The caller holds this job's per-record process lock and has checked that the
        current runner is not tracking it.
        """
        if deadline is not None and time.monotonic() >= deadline:
            raise CommandDeadlineExceeded("job recovery deadline expired before recovery started")
        root = project_store._root
        latest = read_job(root, job.job_id)
        if latest is None:
            raise RecordNotFound(f"job {job.job_id!r} does not exist")
        job = Job.model_validate(latest)
        if job.state in {"completed", "failed", "cancelled"}:
            return {"status": "terminal", "job": job, "receipts_replayed": False}

        if owner_status == "untracked_self":
            message = (
                f"job owner PID {job.owner_pid} matches this process, but the job is untracked; "
                "the job was recovered as failed"
            )
        else:
            message = (
                f"owning orchestrator process PID {job.owner_pid} created at "
                f"{job.owner_create_time} is dead; the in-flight job was reconciled as failed"
            )
        error = JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            message,
            job_id=job.job_id,
            shot_id=job.shot_id,
            run_id=job.run_id,
            cause=RuntimeError(message),
        )
        recovery_failure: str | None = None
        shot_protectors: list[dict[str, Any]] = []
        receipts_replayed = False
        try:
            with project_store.command_deadline(deadline):
                saved_request = _read_recovery_request(root, job.job_id)
                recovered_request = _restore_adapter_request(saved_request)
                if deadline is not None and time.monotonic() >= deadline:
                    raise CommandDeadlineExceeded("job recovery deadline expired while loading its saved request")
                if owner_status == "dead" and recovered_request.kind is AdapterKind.LOCATION_BUILD:
                    from orchestrator.adapters.blender.location_builder import (
                        recover_location_run_from_durable_artifacts,
                    )

                    recover_location_run_from_durable_artifacts(
                        project_store, job, recovered_request,
                    )
                if _recovery_applies_shot_failure(recovered_request):
                    shot_protectors = _other_jobs_protecting_shot(
                        root, job, recovered_request,
                    )
                self._persist_recovered_terminal(
                    project_store,
                    job,
                    recovered_request,
                    error,
                    apply_shot_failure=not shot_protectors,
                    project_lock=project_lock,
                )
                if deadline is not None and time.monotonic() >= deadline:
                    raise CommandDeadlineExceeded("job recovery deadline expired before terminal state persistence")
                receipts_replayed = True
        except (CommandDeadlineExceeded, AppendDeadlineExceeded):
            raise
        except Exception as exc:  # noqa: BLE001 - keep recovery failure visible and retryable.
            recovery_failure = f"terminal recovery hook failed: {type(exc).__name__}: {exc}"

        notes = list(getattr(error, "__notes__", ()))
        if notes:
            note_message = "; ".join(notes)
            recovery_failure = (
                f"{recovery_failure}; {note_message}"
                if recovery_failure else note_message
            )
        if recovery_failure is not None:
            if job.state != "running":
                job.state = "running"
                try:
                    append_job(root, job, lock_held=True, append_deadline=deadline)
                except AppendDeadlineExceeded:
                    raise
                except Exception as exc:  # noqa: BLE001 - previous nonterminal snapshot stays retryable.
                    recovery_failure += (
                        f"; could not retain running state: {type(exc).__name__}: {exc}"
                    )
            return {
                "status": "recovery_failed",
                "job": job,
                "message": recovery_failure,
                "receipts_replayed": receipts_replayed,
            }

        _apply_job_failure(job, error, self.settings)
        append_job(root, job, lock_held=True, append_deadline=deadline)
        return {
            "status": "failed",
            "job": job,
            "error_kind": error.kind.value,
            "owner_pid": job.owner_pid,
            "owner_create_time": job.owner_create_time,
            "owner_status": owner_status,
            "shot_protectors": shot_protectors,
            "receipts_replayed": receipts_replayed,
        }

    def ensure_project_reconciled(self, project_id: str, *, store: ProjectStore | None = None) -> None:
        """Reconcile a project once when this service process first encounters it."""
        # Lock-free fast path: once a project is reconciled, never wait behind another
        # project's reconciliation (the HTTP event loop reaches this through `invoke`).
        if project_id in self._reconciled_projects:
            project_store = store or self.store_for(project_id)
            if project_store.temp_cleanup_pending():
                project_store.cleanup_stale_temp_files(blocking=False)
            return
        with self._reconcile_lock:
            if project_id in self._reconciled_projects:
                project_store = store or self.store_for(project_id)
                if project_store.temp_cleanup_pending():
                    project_store.cleanup_stale_temp_files(blocking=False)
                return
            self.reconcile_project(project_id, store=store)
            self._reconciled_projects.add(project_id)

    def reconcile_project(
        self,
        project_id: str,
        *,
        store: ProjectStore | None = None,
    ) -> dict[str, Any]:
        """Fail jobs owned by a provably dead process and safely clean its runtimes."""
        from orchestrator.domain.entities import Job

        project_store = store or self.store_for(project_id)
        root = project_store._root
        report: dict[str, Any] = {
            "project_id": project_id,
            "failed_jobs": [],
            "protected_jobs": [],
            "shot_failure_skipped": [],
            "recovery_failed": [],
            "runtime_removed": [],
            "runtime_skipped": [],
            "stale_gpu_lease_released": False,
            "errors": [],
        }
        job_ids = discover_job_ids(root)
        if job_ids:
            snapshots = read_job_records(root, job_ids)
            for record in snapshots:
                try:
                    job = Job.model_validate(record)
                except Exception as exc:  # noqa: BLE001 - malformed legacy rows are reported without mutation.
                    report["errors"].append({
                        "job_id": str(record.get("job_id", "unknown")),
                        "message": f"job snapshot could not be validated: {type(exc).__name__}: {exc}",
                    })
                    continue
                if job.state not in {"queued", "running"}:
                    continue
                with job_record_lock(root, job.job_id):
                    latest = read_job(root, job.job_id)
                    if latest is None:
                        continue
                    job = Job.model_validate(latest)
                    if job.state not in {"queued", "running"}:
                        continue
                    owner_pid = latest.get("owner_pid")
                    owner_create_time = latest.get("owner_create_time")
                    owner_state = process_identity_status(owner_pid, owner_create_time)
                    key = (project_id, job.job_id)
                    with self._condition:
                        tracked = self._job_is_tracked_locked(key)
                        submission_reserved = key in self._submitting
                        retained = self._failed_unpersisted.get(key)
                    if retained is not None and retained.state == "completed":
                        # The export was published. Do not recover a stale running
                        # snapshot as an interrupted job after a journal outage.
                        try:
                            append_job(root, retained, lock_held=True)
                        except Exception as exc:  # noqa: BLE001 - preserve the result for another flush.
                            report["errors"].append({
                                "job_id": job.job_id,
                                "message": f"could not journal published export: {type(exc).__name__}: {exc}",
                            })
                            continue
                        with self._condition:
                            self._failed_unpersisted.pop(key, None)
                        continue
                    owner_is_self = (
                        owner_pid == self.owner_pid
                        and owner_create_time == self.owner_create_time
                    )
                    recovery_owner_status = (
                        "untracked_self" if owner_is_self and not tracked else owner_state
                    )
                    if tracked or (owner_state != "dead" and not owner_is_self):
                        if tracked:
                            reason = (
                                "job is reserved by this runner while submission is in progress"
                                if submission_reserved
                                else "job is pending, active, or finalizing in this runner"
                            )
                        else:
                            reason = (
                                "owner process is alive" if owner_state == "alive"
                                else "owner identity is missing or cannot be verified"
                            )
                        protected = {
                            "job_id": job.job_id,
                            "state": job.state,
                            "owner_pid": owner_pid,
                            "owner_create_time": owner_create_time,
                            "reason": reason,
                        }
                        if tracked:
                            protected["tracking_status"] = (
                                "submitting" if submission_reserved else "tracked"
                            )
                        if owner_state == "ambiguous":
                            if owner_pid is None or owner_create_time is None:
                                protected["recovery_hint"] = (
                                    "This nonterminal job cannot be recovered automatically "
                                    "because its complete owner identity was never recorded."
                                )
                            else:
                                protected["recovery_hint"] = (
                                    "The recorded owner identity is ambiguous. Cancel through "
                                    "the owning process or wait; reconciliation cannot "
                                    "verify the recorded owner identity."
                                )
                        report["protected_jobs"].append(protected)
                        _LOGGER.warning("leaving job %s %s during reconciliation: %s",
                                        job.job_id, job.state, reason)
                        continue
                    outcome = self._recover_job_locked(
                        project_store,
                        job,
                        owner_status=recovery_owner_status,
                        project_lock=self._project_lock_for(project_id),
                    )
                    if outcome["status"] == "recovery_failed":
                        item = {"job_id": job.job_id, "message": outcome["message"]}
                        report["recovery_failed"].append(item)
                        report["errors"].append(item)
                        _LOGGER.warning(
                            "leaving job %s nonterminal after recovery failure: %s",
                            job.job_id,
                            outcome["message"],
                        )
                        continue
                    if outcome["status"] == "terminal":
                        continue
                    shot_protectors = outcome["shot_protectors"]
                    failed_report: dict[str, Any] = {
                        "job_id": job.job_id,
                        "error_kind": outcome["error_kind"],
                        "owner_pid": owner_pid,
                        "owner_create_time": owner_create_time,
                    }
                    if recovery_owner_status == "untracked_self":
                        failed_report["owner_status"] = "untracked_self"
                    if shot_protectors:
                        blocker_ids = [item["job_id"] for item in shot_protectors]
                        reason = (
                            "another nonterminal job with a live or ambiguous owner is "
                            "bound to this Shot (record_version matched when available)"
                        )
                        skipped = {
                            "job_id": job.job_id,
                            "reason": reason,
                            "protected_by": blocker_ids,
                        }
                        failed_report["shot_failure_skipped"] = skipped
                        report["shot_failure_skipped"].append(skipped)
                    report["failed_jobs"].append(failed_report)

        # Staging ownership is adjudicated only after the job pass above has applied
        # the same process-identity rules. The staging lock also fences this sweep
        # against another process registering a new Location build directory.
        try:
            from orchestrator.adapters.blender.location_builder import recover_location_staging

            recover_location_staging(root)
        except Exception as exc:  # noqa: BLE001 - staging recovery is reported and retried before the next build.
            report["errors"].append({
                "location_staging_recovery": f"{type(exc).__name__}: {exc}",
            })

        try:
            project_store.cleanup_stale_temp_files(blocking=False)
            if project_store.temp_cleanup_pending():
                report["store_temp_cleanup_skipped"] = True
        except Exception as exc:  # noqa: BLE001 - report temp cleanup failures safely.
            report["errors"].append({
                "resource": "store_temp_files",
                "message": f"store temp cleanup failed: {type(exc).__name__}: {exc}",
            })

        runtime_report = cleanup_orphan_runtimes(root)
        report["runtime_removed"] = runtime_report["removed"]
        report["runtime_skipped"] = runtime_report["skipped"]
        try:
            report["stale_gpu_lease_released"] = reclaim_stale_gpu_lease(root)
        except Exception as exc:  # noqa: BLE001 - report the exact lease failure to the operator.
            report["errors"].append({
                "resource": "gpu_lease",
                "message": f"stale lease check failed: {type(exc).__name__}: {exc}",
            })
        return report

    def submit(self, project_id: str, request: AdapterRequest) -> Job:
        with self._condition:
            closing = self._closed or self._closing
        if closing:
            raise RuntimeError("job runner is closed")
        request = AdapterRequest(
            kind=AdapterKind(request.kind), payload=request.payload,
            record_id=request.record_id, record_version=request.record_version,
            episode_id=request.episode_id, required_vram_gb=request.required_vram_gb,
            required_ram_gb=request.required_ram_gb, required_disk_gb=request.required_disk_gb,
            binding=request.binding,
        )
        if request.binding not in {"shot", "project", "location"}:
            raise ValueError("AdapterRequest.binding must be 'shot', 'project', or 'location'")
        if request.binding == "project" and request.kind not in _PROP_KINDS:
            raise ValueError("project binding is supported only for prop-generation jobs")
        if request.binding == "location" and request.kind is not AdapterKind.LOCATION_BUILD:
            raise ValueError("location binding is supported only for Location build jobs")
        if request.kind is AdapterKind.LOCATION_BUILD and request.binding != "location":
            raise ValueError("Location build jobs require binding='location'")
        if request.kind is AdapterKind.LOCATION_BUILD:
            run_id = request.payload.get("run_id") if isinstance(request.payload, dict) else None
            if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
                raise ValueError("Location build payload requires a safe run_id")
        if request.binding == "shot" and request.kind in _PROP_KINDS:
            raise ValueError("prop-generation jobs require binding='project'")
        store = self.store_for(project_id)
        self.ensure_project_reconciled(project_id, store=store)
        if request.kind is AdapterKind.DEGRADE:
            from orchestrator.service.dependencies import _pending_error

            with store.command():
                _pending_error(store)
        if request.kind in _EPISODE_KINDS:
            episode_id = request.episode_id or request.record_id
            if request.record_id != episode_id:
                raise ValueError("Episode job record_id must match its episode_id")
            request = AdapterRequest(
                kind=request.kind,
                payload=request.payload,
                record_id=episode_id,
                record_version=request.record_version,
                episode_id=episode_id,
                binding=request.binding,
                required_vram_gb=request.required_vram_gb,
                required_ram_gb=request.required_ram_gb,
                required_disk_gb=request.required_disk_gb,
            )
        if request.kind in _AUDIO_REVIEW_KINDS:
            payload = request.payload
            if not isinstance(payload, dict) or not isinstance(payload.get("snapshot"), dict):
                raise ValueError("audio review request must contain a validated snapshot")
            audio_review_id = payload.get("audio_review_id")
            if (not isinstance(audio_review_id, str) or not audio_review_id
                    or request.record_id != audio_review_id or request.record_version != 0):
                raise ValueError("audio review record_id/run_id token must match its new audio_review_id")
            target = payload["snapshot"].get("target", {})
            expected_episode = target.get("episode_id") if target.get("kind") == "output" else None
            if request.episode_id != expected_episode:
                raise ValueError("audio review episode_id must match an output target, or be absent for an Asset")
        if request.kind is AdapterKind.DEGRADE:
            raw_payload = _payload_body(request.payload)
            raw_shot_id = _payload_value(raw_payload, "shot_id")
            raw_version = _payload_value(raw_payload, "shot_version")
            if raw_shot_id is not None and raw_shot_id != request.record_id:
                raise ValueError("adapter payload shot_id must match AdapterRequest.record_id")
            if raw_version is not None and raw_version != request.record_version:
                raise ValueError("adapter payload shot_version must match AdapterRequest.record_version")
            try:
                bound_shot = store.load(Shot, request.record_id, episode_id=request.episode_id)
            except RecordNotFound as exc:
                raise RecordNotFound(f"bound Shot {request.record_id!r} does not exist") from exc
            episode_id = bound_shot.episode_id
            try:
                degradation = compose_degrade_request(
                    store,
                    shot_id=request.record_id,
                    episode_id=episode_id,
                    run_id=uuid.uuid4().hex,
                    ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                )
            except JobError as exc:
                if exc.kind is JobErrorKind.INVALID_MANIFEST and "has no master output" in exc.message:
                    pending_master = self._find_pending_master_render(
                        project_id,
                        store._root,
                        shot_id=request.record_id,
                        shot_version=bound_shot.version,
                    )
                    if pending_master is not None:
                        master_job_id, master_state = pending_master
                        raise ResultNotFinished(
                            f"Shot {request.record_id!r} version {bound_shot.version} master render "
                            f"job {master_job_id!r} is still {master_state}; wait for it to finish before degrading",
                            job_id=master_job_id,
                            state=master_state,
                            remediation="Wait for the master render job to complete with wait_for_job, then retry degrade_media.",
                        ) from exc
                raise
            if request.record_version != degradation.shot_version:
                raise ValueError(
                    f"degrade request must target current Shot version {degradation.shot_version}; "
                    f"got {request.record_version}"
                )
            request = AdapterRequest(
                kind=request.kind,
                payload=degradation,
                record_id=request.record_id,
                record_version=degradation.shot_version,
                episode_id=episode_id,
                binding=request.binding,
                required_vram_gb=request.required_vram_gb,
                required_ram_gb=request.required_ram_gb,
                required_disk_gb=request.required_disk_gb,
            )
        with store.command():
            if request.kind is AdapterKind.DEGRADE:
                from orchestrator.service.dependencies import _pending_error

                _pending_error(store)
            if request.binding == "project":
                if request.record_version != 0 or request.episode_id is not None:
                    raise ValueError("project-bound prop jobs use record_version=0 and no episode_id")
                from orchestrator.domain.entities import Asset, GenerationRun

                target_type = Asset if request.kind in _PROP_ASSET_KINDS else GenerationRun
                try:
                    existing_target = store.load(target_type, request.record_id)
                except RecordNotFound:
                    existing_target = None
                if existing_target is not None:
                    target_path = (
                        "assets/registry" if target_type is Asset else "generations"
                    )
                    raise VersionConflict(
                        f"{target_path}/{request.record_id}", 0, 1, existing_target,
                    )
                job = Job(
                    job_id=uuid.uuid4().hex, type=request.kind.value,
                    required_vram_gb=request.required_vram_gb,
                    required_ram_gb=request.required_ram_gb,
                    required_disk_gb=request.required_disk_gb,
                    shot_id=None, episode_id=None, target_id=request.record_id,
                    run_id=_job_run_id(request),
                    created_at=utc_now_iso(),
                )
            elif request.binding == "location":
                try:
                    location, current_token = store.load_with_version(Location, request.record_id)
                except RecordNotFound as exc:
                    raise RecordNotFound(f"bound Location {request.record_id!r} does not exist") from exc
                if request.record_version != current_token:
                    raise VersionConflict(
                        f"locations/{request.record_id}",
                        request.record_version,
                        current_token,
                        location,
                    )
                episode_id = location_owner_episode_id(store, location)
                if request.episode_id != episode_id:
                    raise ValueError(
                        "Location build episode_id must match its owner Script's Episode, "
                        "or be absent for a standalone Location"
                    )
                job = Job(
                    job_id=uuid.uuid4().hex, type=request.kind.value,
                    required_vram_gb=request.required_vram_gb,
                    required_ram_gb=request.required_ram_gb,
                    required_disk_gb=request.required_disk_gb,
                    shot_id=None, episode_id=episode_id, target_id=location.location_id,
                    run_id=_job_run_id(request),
                    created_at=utc_now_iso(),
                )
            elif request.kind in _AUDIO_REVIEW_KINDS:
                payload = request.payload
                audio_review_id = payload["audio_review_id"]
                job = Job(
                    job_id=uuid.uuid4().hex, type=request.kind.value,
                    required_vram_gb=request.required_vram_gb,
                    required_ram_gb=request.required_ram_gb,
                    required_disk_gb=request.required_disk_gb,
                    shot_id=None, episode_id=request.episode_id,
                    run_id=audio_review_id,
                    created_at=utc_now_iso(),
                )
            elif request.kind in _EPISODE_KINDS:
                # AdapterRequest.record_id identifies the Episode and record_version binds
                # its current mutation token; this kind has no Shot binding.
                episode_id = request.record_id
                try:
                    episode, current_token = store.load_with_version(Episode, episode_id)
                except RecordNotFound as exc:
                    raise RecordNotFound(f"bound Episode {episode_id!r} does not exist") from exc
                if request.record_version != current_token:
                    raise VersionConflict(
                        f"episodes/{episode_id}/episode.json",
                        request.record_version,
                        current_token,
                        episode,
                    )
                job = Job(
                    job_id=uuid.uuid4().hex, type=request.kind.value,
                    required_vram_gb=request.required_vram_gb,
                    required_ram_gb=request.required_ram_gb,
                    required_disk_gb=request.required_disk_gb,
                    shot_id=None, episode_id=episode_id,
                    run_id=_job_run_id(request),
                    created_at=utc_now_iso(),
                    current_phase="queued",
                )
            else:
                try:
                    shot = store.load(Shot, request.record_id, episode_id=request.episode_id)
                except RecordNotFound as exc:
                    raise RecordNotFound(f"bound Shot {request.record_id!r} does not exist") from exc
                episode_id = shot.episode_id
                if request.kind in _SIDECAR_KINDS:
                    expected = request.payload.get("expected_version") if isinstance(request.payload, dict) else None
                    _, current_token = store.load_with_version(Shot, request.record_id, episode_id=episode_id)
                    if type(expected) is not int or expected != current_token:
                        raise VersionConflict(f"episodes/{episode_id}/shots/{request.record_id}",
                                              expected if type(expected) is int else -1,
                                              current_token, shot)
                adapter_payload = _payload_body(request.payload)
                payload_shot_id = _payload_value(adapter_payload, "shot_id")
                payload_version = _payload_value(adapter_payload, "shot_version")
                if payload_shot_id is not None and payload_shot_id != request.record_id:
                    raise ValueError("adapter payload shot_id must match AdapterRequest.record_id")
                if payload_version is not None and payload_version != request.record_version:
                    raise ValueError("adapter payload shot_version must match AdapterRequest.record_version")
                if not 1 <= request.record_version <= shot.version:
                    raise RecordNotFound(
                        f"Shot {request.record_id!r} has no content version {request.record_version}"
                    )
                # Historical content must exist, independently of the mutation token.
                store.load(Shot, request.record_id, episode_id=episode_id,
                           version=request.record_version)
                job = Job(
                    job_id=uuid.uuid4().hex, type=request.kind.value,
                    required_vram_gb=request.required_vram_gb,
                    required_ram_gb=request.required_ram_gb,
                    required_disk_gb=request.required_disk_gb,
                    shot_id=request.record_id, episode_id=episode_id,
                    run_id=_job_run_id(request),
                    created_at=utc_now_iso(),
                    current_phase="queued",
                )
            job.owner_pid = self.owner_pid
            job.owner_create_time = self.owner_create_time
            # Admission refusal is part of submit's synchronous contract. The id is
            # not persisted or returned until preflight succeeds.
            queue = _kind_queue(self.queue_for, project_id, request.kind)
            try:
                if request.kind in _GPU_KINDS:
                    queue.preflight_gpu_capacity(job)
                elif request.kind in _CPU_KINDS:
                    queue.preflight_cpu(job)
                else:
                    queue.preflight(job)
            except AdmissionShortage:
                # A live RAM, VRAM or disk shortfall may clear: the job is accepted and
                # waits in await_admission. A need that can never be met raised before this.
                pass
            root = store._root
            submission_key = (project_id, job.job_id)
            shutdown_cancelled = False
            try:
                with self._condition:
                    self._submitting.add(submission_key)
                    self._submitting_jobs[submission_key] = job
                root.make_dir("state/jobs")
                _write_recovery_request(root, job.job_id, request)
                append_job(root, job)
                with self._condition:
                    if self._closing or self._closed:
                        job.state = "cancelled"
                        job.current_phase = "cancelled"
                        stamp_job_state(job, "cancelled")
                        job.error_kind = JobErrorKind.CANCELLED.value
                        self._cancelled.add(submission_key)
                        shutdown_cancelled = True
                    else:
                        self._pending.append((project_id, request, job))
                if shutdown_cancelled:
                    append_job(root, job)
                    raise RuntimeError("job runner is shutting down; submission was cancelled")
                return job
            finally:
                with self._condition:
                    self._submitting.discard(submission_key)
                    self._submitting_jobs.pop(submission_key, None)
                    if shutdown_cancelled:
                        self._cancelled.discard(submission_key)
                    self._condition.notify_all()

    def cancel(
        self,
        project_id: str,
        job_id: str,
        *,
        wait_timeout: float | None = None,
        deadline: float | None = None,
        job_id_is_canonical: bool = False,
        release_command: Callable[[], None] | None = None,
    ) -> Job:
        """Register cancellation, then release a caller's version guard before waiting.

        A caller supplying release_command holds the project command through the
        decision and also closes it on early returns and exceptions.
        The overall deadline bounds persistence, while wait_timeout limits waiting
        for an active worker to stop.
        """
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("cancel deadline must be finite")
        worker_deadline = deadline
        if wait_timeout is not None:
            if not math.isfinite(wait_timeout):
                raise ValueError("cancel wait timeout must be finite")
            timeout_deadline = time.monotonic() + max(wait_timeout, 0.0)
            worker_deadline = (
                timeout_deadline if deadline is None else min(deadline, timeout_deadline)
            )
        store = self.store_for(project_id)
        root = store._root
        if not job_id_is_canonical:
            job_id = canonical_job_id(root, job_id)
        key = (project_id, job_id)
        wait_for_adapter_stop = False
        recover_untracked_self = False
        journal_queued_cancel = False
        # Use the same lock the worker holds while it decides whether to publish
        # a completed result or process a cancellation.
        with self._condition:
            if key in self._submitting and release_command is not None:
                # submit() holds this same project command through enqueue. Only a
                # previous queued cancellation can still be writing its snapshot.
                release_command()
                release_command = None
            while key in self._submitting:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    # Preserve cancellation for work already queued or active, but do
                    # not wait beyond the caller's shutdown deadline for submission.
                    if (key in self._submitting
                            or any((pending_project, pending_job.job_id) == key
                                   for pending_project, _, pending_job in self._pending)
                            or key in self._active):
                        self._cancelled.add(key)
                    record = read_job(root, job_id)
                    if record is not None:
                        return Job.model_validate(record)
                    submitting_job = self._submitting_jobs.get(key)
                    if submitting_job is not None:
                        return submitting_job.model_copy(deep=True)
                    raise RecordNotFound(f"job {job_id!r} does not exist")
                self._condition.wait(remaining)
            retained = self._failed_unpersisted.get(key)
            if retained is not None and retained.state == "completed":
                return retained.model_copy(deep=True)
            record = read_job(root, job_id)
            if record is None:
                raise RecordNotFound(f"job {job_id!r} does not exist")
            job = Job.model_validate(record)
            if key in self._finalizing:
                # Its result is being registered; the cancel arrived too late to stop it.
                if job.type == AdapterKind.EXPORT and job.state not in TERMINAL_STATES:
                    return job.model_copy(update={"current_phase": "finalizing"})
                return job
            if job.state not in {"completed", "failed", "cancelled"}:
                active_request = self._active.get(key)
                pending_request = next(
                    (request for pending_project, request, pending_job in self._pending
                     if (pending_project, pending_job.job_id) == key),
                    None,
                )
                if active_request is None and pending_request is None:
                    owner_is_self = (
                        job.owner_pid == self.owner_pid
                        and job.owner_create_time == self.owner_create_time
                    )
                    if owner_is_self:
                        recover_untracked_self = True
                    else:
                        owner_status = process_identity_status(
                            job.owner_pid, job.owner_create_time,
                        )
                        if owner_status == "dead":
                            message = (
                                f"Job {job_id!r} is owned by dead process PID {job.owner_pid!r}; "
                                "run reconcile_jobs so its receipts are persisted and the job is "
                                "marked failed."
                            )
                        elif owner_status == "ambiguous":
                            if job.owner_pid is None or job.owner_create_time is None:
                                message = (
                                    f"Job {job_id!r} has no complete recorded owner identity and "
                                    "cannot be recovered automatically because its complete "
                                    "owner identity was never recorded."
                                )
                            else:
                                message = (
                                    f"Job {job_id!r} has a recorded owner identity for PID "
                                    f"{job.owner_pid!r} that cannot be verified; cancel through "
                                    "the owning process or wait."
                                )
                        else:
                            message = (
                                f"Job {job_id!r} is owned by process PID {job.owner_pid!r} "
                                f"({owner_status} owner identity); cancel through the process "
                                "that owns the job."
                            )
                        conflict = VersionConflict(
                            f"job {job_id!r} owner",
                            job.owner_pid if type(job.owner_pid) is int else -1,
                            self.owner_pid,
                            job,
                        )
                        conflict.args = (message,)
                        raise conflict
                if not recover_untracked_self:
                    self._cancelled.add(key)
                    if active_request is not None:
                        # Every active kind persists its terminal receipts and lifecycle
                        # hooks in the worker's failure path. Keep the journal nonterminal
                        # until that path has completed.
                        wait_for_adapter_stop = (
                            active_request.kind in _EPISODE_KINDS
                            or active_request.is_analog_degrade
                            or active_request.kind in _PROP_KINDS
                            or active_request.kind is AdapterKind.AGY_AUDIO_REVIEW
                        )
                    else:
                        if (pending_request is None
                                or pending_request.kind not in _AUDIO_REVIEW_KINDS):
                            # Other queued jobs have not started work and owe no receipt.
                            job.state = "cancelled"
                            job.current_phase = "cancelled"
                            stamp_job_state(job, "cancelled")
                            job.error_kind = JobErrorKind.CANCELLED.value
                            # Keep reconciliation and a second cancel from mistaking the
                            # job for lost work while its terminal snapshot is appended.
                            self._submitting.add(key)
                            self._submitting_jobs[key] = job
                            journal_queued_cancel = True
                        # A pending audio review still writes its project report. Its
                        # dispatcher path journals cancelled only after that hook runs.
                    if not journal_queued_cancel:
                        self._condition.notify_all()
        if release_command is not None:
            release_command()
        if journal_queued_cancel:
            try:
                if deadline is None:
                    append_job(root, job)
                elif not self._append_job_before_deadline(root, job, deadline):
                    _LOGGER.warning(
                        "queued cancellation for job %s could not acquire the journal lock before "
                        "its deadline; the queued job remains in the dispatcher for terminal persistence",
                        job_id,
                    )
                    record = read_job(root, job_id)
                    if record is None:
                        raise RecordNotFound(f"job {job_id!r} does not exist")
                    return Job.model_validate(record)
            finally:
                with self._condition:
                    self._submitting.discard(key)
                    self._submitting_jobs.pop(key, None)
                    self._condition.notify_all()
        if recover_untracked_self:
            project_lock = self._project_lock_for(project_id)

            def current_job_state() -> Job:
                record = read_job(root, job_id)
                if record is None:
                    raise RecordNotFound(f"job {job_id!r} does not exist")
                return Job.model_validate(record)

            def recover_with_record_lock(
                *, recovery_project_lock: threading.Lock | None,
            ) -> Job:
                with self._condition:
                    if self._job_is_tracked_locked(key):
                        raise self._job_owner_conflict(
                            job, "job became tracked by this runner before recovery"
                        )
                try:
                    outcome = self._recover_job_locked(
                        store, job, owner_status="untracked_self",
                        project_lock=recovery_project_lock,
                        deadline=deadline,
                    )
                except (CommandDeadlineExceeded, AppendDeadlineExceeded):
                    return current_job_state()
                if outcome["status"] == "recovery_failed":
                    raise self._job_owner_conflict(
                        outcome["job"],
                        f"job recovery failed and the job remains nonterminal: "
                        f"{outcome['message']}. Retry cancellation after addressing the failure.",
                    )
                return outcome["job"]

            if deadline is None:
                with job_record_lock(root, job_id):
                    return recover_with_record_lock(recovery_project_lock=project_lock)

            # A cancellation deadline also bounds the recovery path. Retry the
            # per-job OS lock nonblocking so a concurrent journal writer cannot make
            # this API request wait forever; if the project serializer is occupied,
            # return the latest journal state without disturbing recovery.
            with self._timed_recovery_locks(root, project_lock, job_id, deadline) as acquired:
                if not acquired:
                    return current_job_state()
                # The project lock is already held. Passing None prevents
                # the audio-review hook from trying to acquire it again.
                return recover_with_record_lock(recovery_project_lock=None)
        if wait_for_adapter_stop:
            with self._condition:
                while key in self._active:
                    remaining = (
                        None if worker_deadline is None else worker_deadline - time.monotonic()
                    )
                    if remaining is not None and remaining <= 0:
                        break
                    self._condition.wait(remaining)
            record = read_job(root, job_id)
            if record is None:
                raise RecordNotFound(f"job {job_id!r} does not exist")
            return Job.model_validate(record)
        return job

    def drain(self) -> None:
        with self._condition:
            while self._pending or self._active or self._submitting:
                self._condition.wait()

    def _find_pending_master_render(
        self,
        project_id: str,
        root: ProjectRoot,
        *,
        shot_id: str,
        shot_version: int,
    ) -> tuple[str, str] | None:
        def matches_master_request(req: AdapterRequest) -> bool:
            if req.kind is not AdapterKind.RENDER:
                return False
            if req.record_id != shot_id:
                return False
            if req.record_version != shot_version:
                return False
            payload = req.payload
            if isinstance(payload, RenderRequest):
                return payload.mode == "master" and payload.shot_version == shot_version
            if isinstance(payload, dict):
                if payload.get("mode") != "master":
                    return False
                payload_version = payload.get("shot_version", req.record_version)
                return type(payload_version) is int and payload_version == shot_version
            return False

        with self._condition:
            for (proj, _job_id), req in self._active.items():
                if proj != project_id:
                    continue
                active_job = self._active_jobs.get((proj, _job_id))
                if matches_master_request(req):
                    return _job_id, (active_job.state if active_job is not None else "running")
            for proj, req, pending_job in self._pending:
                if proj == project_id and matches_master_request(req):
                    return pending_job.job_id, pending_job.state
        for record in read_job_records(root, discover_job_ids(root)):
            if (
                record.get("type") == AdapterKind.RENDER.value
                and record.get("shot_id") == shot_id
                and record.get("state") in {"queued", "running"}
            ):
                job_id = record.get("job_id")
                state = record.get("state")
                if isinstance(job_id, str) and isinstance(state, str):
                    req = _read_recovery_request(root, job_id)
                    if req is not None and matches_master_request(req):
                        return job_id, state
        return None

    def untracked_self_report_overlay(
        self, project_id: str, record: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a read-only failed snapshot for an untracked self-owned job."""
        if record.get("state") in TERMINAL_STATES:
            return record
        job_id = record.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return record
        key = (project_id, job_id)
        with self._condition:
            unpersisted = self._failed_unpersisted.get(key)
            if unpersisted is not None:
                return unpersisted.model_dump(mode="json")
            if self._job_is_tracked_locked(key):
                return record
        owner_is_self = (
            record.get("owner_pid") == self.owner_pid
            and record.get("owner_create_time") == self.owner_create_time
        )
        if not owner_is_self:
            return record
        try:
            latest = read_job(self.store_for(project_id)._root, job_id)
        except Exception:  # noqa: BLE001 - do not infer a lost job when storage cannot be re-read.
            return record
        if latest is None:
            return record
        if latest.get("state") in TERMINAL_STATES:
            return latest
        with self._condition:
            unpersisted = self._failed_unpersisted.get(key)
            if unpersisted is not None:
                return unpersisted.model_dump(mode="json")
            if self._job_is_tracked_locked(key):
                return latest
        latest_owner_is_self = (
            latest.get("owner_pid") == self.owner_pid
            and latest.get("owner_create_time") == self.owner_create_time
        )
        if not latest_owner_is_self:
            return latest
        job = Job.model_validate(latest)
        error = JobError(
            JobErrorKind.INTERNAL,
            f"job {job_id!r} owner PID {self.owner_pid!r} is this process, "
            "but the job is no longer tracked; recovered as failed",
            job_id=job.job_id,
            shot_id=job.shot_id,
            run_id=job.run_id,
            origin="recovery",
        )
        _apply_job_failure(job, error, self.settings)
        return job.model_dump(mode="json")

    def unpersisted_job_reports(
        self, project_id: str, *, job_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Return retained terminal snapshots when project storage cannot be read."""
        with self._condition:
            project_jobs = [
                (saved_id, job.model_copy(deep=True))
                for (saved_project, saved_id), job in self._failed_unpersisted.items()
                if saved_project == project_id
            ]
        if not project_jobs:
            return None
        return [
            job.model_dump(mode="json")
            for saved_id, job in project_jobs
            if job_id is None or saved_id == job_id
        ]

    def _recover_untracked_self_for_wait(
        self,
        store: ProjectStore,
        project_id: str,
        job_id: str,
        *,
        deadline: float | None = None,
    ) -> dict[str, Any] | None:
        key = (project_id, job_id)
        root = store._root
        project_lock = self._project_lock_for(project_id)

        def run_locked() -> dict[str, Any] | None:
            with self._condition:
                if self._job_is_tracked_locked(key):
                    return None
            raw = read_job(root, job_id)
            if raw is None:
                raise RecordNotFound(f"job {job_id!r} does not exist")
            if raw.get("state") in TERMINAL_STATES:
                return raw
            job = Job.model_validate(raw)
            try:
                outcome = self._recover_job_locked(
                    store,
                    job,
                    owner_status="untracked_self",
                    project_lock=None,
                    deadline=deadline,
                )
            except (CommandDeadlineExceeded, AppendDeadlineExceeded):
                return None
            if outcome["status"] == "recovery_failed":
                recovered_job = outcome["job"]
                error = JobError(
                    JobErrorKind.INTERNAL,
                    f"untracked job {job_id!r} recovery failed: {outcome['message']}",
                    job_id=recovered_job.job_id,
                    shot_id=recovered_job.shot_id,
                    run_id=recovered_job.run_id,
                    cause=RuntimeError(str(outcome["message"])),
                    origin="recovery",
                )
                _apply_job_failure(recovered_job, error, self.settings)
                try:
                    append_job(
                        root, recovered_job, lock_held=True, append_deadline=deadline,
                    )
                except Exception:  # noqa: BLE001
                    with self._condition:
                        self._failed_unpersisted[key] = recovered_job
                return recovered_job.model_dump(mode="json")
            return outcome["job"].model_dump(mode="json")

        if deadline is None:
            with job_record_lock(root, job_id):
                with project_lock:
                    return run_locked()
        with self._timed_recovery_locks(root, project_lock, job_id, deadline) as acquired:
            if not acquired:
                return None
            return run_locked()

    def wait_for_job(
        self,
        project_id: str,
        job_id: str,
        *,
        timeout_sec: float = 60.0,
    ) -> tuple[dict[str, Any], bool]:
        """Wait up to ``timeout_sec`` for a job to reach a terminal state.

        Returns ``(record_dict, timed_out)`` using condition notifications when the
        job is tracked in-memory rather than busy-polling the store.
        """
        if not math.isfinite(timeout_sec) or timeout_sec < 0 or timeout_sec > 300.0:
            raise ValueError("timeout_sec must be finite and in [0, 300]")
        key = (project_id, job_id)
        deadline = time.monotonic() + float(timeout_sec)
        try:
            store = self.store_for(project_id)
        except Exception as storage_error:  # noqa: BLE001 - return a retained terminal snapshot without storage.
            with self._condition:
                while key in self._active and key not in self._failed_unpersisted:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._condition.wait(remaining)
                unpersisted = self._failed_unpersisted.get(key)
            if unpersisted is not None:
                return unpersisted.model_dump(mode="json"), False
            raise storage_error
        while True:
            try:
                record = read_job(store._root, job_id)
            except Exception as storage_error:  # noqa: BLE001 - wait for, or return, an in-memory terminal snapshot.
                with self._condition:
                    while key in self._active and key not in self._failed_unpersisted:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._condition.wait(remaining)
                    unpersisted = self._failed_unpersisted.get(key)
                if unpersisted is not None:
                    return unpersisted.model_dump(mode="json"), False
                raise storage_error
            if record is not None and record.get("state") in TERMINAL_STATES:
                return record, False
            untracked_self_record = False
            with self._condition:
                unpersisted = self._failed_unpersisted.get(key)
                tracked = self._job_is_tracked_locked(key)
                if unpersisted is None and not tracked:
                    if record is None:
                        raise RecordNotFound(f"job {job_id!r} does not exist")
                    owner_is_self = (
                        record.get("owner_pid") == self.owner_pid
                        and record.get("owner_create_time") == self.owner_create_time
                    )
                    if owner_is_self:
                        untracked_self_record = True
            if unpersisted is not None:
                try:
                    self._append_job_before_deadline(store._root, unpersisted, deadline)
                except Exception:  # noqa: BLE001 - best-effort flush of recorded failure.
                    pass
                try:
                    flushed = read_job(store._root, job_id)
                except Exception:  # noqa: BLE001 - storage may have disappeared after the first read.
                    flushed = None
                if flushed is not None and flushed.get("state") in TERMINAL_STATES:
                    with self._condition:
                        self._failed_unpersisted.pop(key, None)
                    return flushed, False
                return unpersisted.model_dump(mode="json"), False
            if untracked_self_record:
                recovered = self._recover_untracked_self_for_wait(
                    store, project_id, job_id, deadline=deadline,
                )
                if recovered is not None:
                    return recovered, False
                with self._condition:
                    unpersisted = self._failed_unpersisted.get(key)
                    tracked = self._job_is_tracked_locked(key)
                if unpersisted is not None:
                    return unpersisted.model_dump(mode="json"), False
                try:
                    latest = read_job(store._root, job_id)
                except Exception:  # noqa: BLE001
                    latest = None
                if latest is not None and latest.get("state") in TERMINAL_STATES:
                    return latest, False
                if tracked and deadline - time.monotonic() > 0:
                    continue
                return (latest if latest is not None else record), True
            with self._condition:
                tracked = self._job_is_tracked_locked(key)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if record is None:
                        raise RecordNotFound(f"job {job_id!r} does not exist")
                    return record, True
                if tracked:
                    self._condition.wait(remaining)
                    continue
            time.sleep(min(0.5, remaining))

    def wait(self, project_id: str, job_id: str) -> Job:
        """Wait for one submitted job and read its final project-local record."""
        key = (project_id, job_id)
        with self._condition:
            while (key in self._submitting
                   or key in self._active
                   or any(queued_project == project_id and queued_job.job_id == job_id
                          for queued_project, _, queued_job in self._pending)):
                self._condition.wait()
            retained = self._failed_unpersisted.get(key)
            if retained is not None and retained.state == "completed":
                return retained.model_copy(deep=True)
        store = self.store_for(project_id)
        record = read_job(store._root, job_id)
        if record is None:
            raise RecordNotFound(f"job {job_id!r} does not exist")
        return Job.model_validate(record)

    def close(self) -> None:
        """Drain submitted work, then synchronously close every registered adapter."""
        with self._shutdown_lock:
            if self._adapters_closed:
                return
            with self._condition:
                self._closing = True
            self.drain()
            self._stop_dispatcher()
            try:
                self.adapters.close()
            finally:
                self._adapters_closed = True

    def has_active_or_pending_jobs(self) -> bool:
        """Return whether any job is queued, submitting, or currently running."""
        with self._condition:
            return bool(self._pending or self._active or self._submitting)

    def unfinished_job_snapshots(self) -> list[dict[str, str]]:
        """Describe jobs currently queued, submitting, or running under this runner."""
        with self._condition:
            entries: dict[tuple[str, str], str] = {
                (project_id, job.job_id): job.state
                for project_id, _, job in self._pending
            }
            for key in self._submitting:
                entries.setdefault(key, "submitting")
            for key in self._active:
                entries[key] = "running"
            return [
                {"project_id": project_id, "job_id": job_id, "state": state}
                for (project_id, job_id), state in sorted(entries.items())
            ]

    def shutdown(
        self,
        *,
        timeout_seconds: float = 10.0,
        adapter_close_timeout_seconds: float = 10.0,
    ) -> list[str]:
        """Cancel outstanding work, wait only for a bounded period, then close adapters.

        Adapter close runs in a daemon helper after the cancellation window. That gives
        native workers a chance to stop cleanly without making server shutdown wait
        forever; the Windows kill-on-close Job Object is the final child-process guard.

        Return job ids whose terminal cancellation was not confirmed before the deadline.
        """
        if (
            not math.isfinite(timeout_seconds)
            or not math.isfinite(adapter_close_timeout_seconds)
            or timeout_seconds < 0
            or adapter_close_timeout_seconds < 0
        ):
            raise ValueError("shutdown timeouts must be finite and nonnegative")
        with self._shutdown_lock:
            if self._adapters_closed:
                return []
            deadline = time.monotonic() + timeout_seconds
            with self._condition:
                self._closing = True
                jobs = {
                    (project_id, job.job_id)
                    for project_id, _, job in self._pending
                } | set(self._active) | set(self._submitting)

            first_error: Exception | None = None
            unconfirmed: set[str] = set()
            for project_id, job_id in sorted(jobs):
                try:
                    cancelled = self.cancel(
                        project_id,
                        job_id,
                        wait_timeout=0.0,
                        deadline=deadline,
                    )
                    if cancelled.state not in {"completed", "failed", "cancelled"}:
                        unconfirmed.add(job_id)
                        _LOGGER.warning(
                            "shutdown cancellation was not confirmed for job %s; current state is %s",
                            job_id,
                            cancelled.state,
                        )
                except Exception as exc:  # noqa: BLE001 - attempt every cancellation and still close adapters.
                    first_error = first_error or exc
                    unconfirmed.add(job_id)
                    _LOGGER.warning(
                        "could not confirm cancellation of job %s during shutdown: %s",
                        job_id,
                        exc,
                    )

            with self._condition:
                while self._pending or self._active or self._submitting:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        outstanding = (
                            {(project_id, job.job_id) for project_id, _, job in self._pending}
                            | set(self._active)
                            | set(self._submitting)
                        )
                        for _, job_id in outstanding:
                            unconfirmed.add(job_id)
                            _LOGGER.warning(
                                "shutdown deadline expired while job %s was still tracked by the runner",
                                job_id,
                            )
                        _LOGGER.warning(
                            "job runner shutdown wait expired with %d pending, %d active, and %d submitting jobs",
                            len(self._pending),
                            len(self._active),
                            len(self._submitting),
                        )
                        break
                    self._condition.wait(remaining)

            self._stop_dispatcher(join_timeout=1.0)
            # A queued cancellation whose journal lock stayed busy can remain in the
            # in-memory queue after the dispatcher has stopped. Leave its persisted
            # queued snapshot for reconciliation, but drop the dead runner's queue
            # ownership so wait/report can recover it as failed in this process too.
            with self._condition:
                remaining_pending: deque[tuple[str, AdapterRequest, Job]] = deque()
                for pending_project_id, pending_request, pending_job in self._pending:
                    pending_key = (pending_project_id, pending_job.job_id)
                    if pending_job.job_id in unconfirmed and pending_key in self._cancelled:
                        self._cancelled.discard(pending_key)
                        _LOGGER.warning(
                            "queued job %s was left untracked by runner shutdown with its queued journal for recovery",
                            pending_job.job_id,
                        )
                        continue
                    remaining_pending.append((pending_project_id, pending_request, pending_job))
                self._pending = remaining_pending
                self._condition.notify_all()
            close_errors: list[Exception] = []

            def close_adapters() -> None:
                try:
                    self.adapters.close()
                except Exception as exc:  # noqa: BLE001 - retain close failure for the caller.
                    close_errors.append(exc)

            close_thread = threading.Thread(
                target=close_adapters,
                name="adapter-registry-close",
                daemon=True,
            )
            close_thread.start()
            close_thread.join(adapter_close_timeout_seconds)
            self._adapters_closed = True
            if close_thread.is_alive():
                _LOGGER.warning(
                    "adapter close did not finish within %.1f seconds; remaining child-process "
                    "termination depends on the platform process lifetime guard",
                    adapter_close_timeout_seconds,
                )
            elif close_errors:
                first_error = first_error or close_errors[0]
            if first_error is not None:
                raise first_error
            return sorted(unconfirmed)

    def _stop_dispatcher(self, *, join_timeout: float | None = None) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._worker.join(timeout=join_timeout)

    @staticmethod
    def _start_lane_for(project_id: str, request: AdapterRequest) -> str:
        queue_class = classify_request(request)
        if queue_class is JobQueueClass.AUDIO_REVIEW:
            return request.kind.value
        return f"project:{project_id}:{queue_class.value}"

    def _has_pending_short_locked(
        self,
        project_id: str,
        *,
        excluding: tuple[str, str] | None = None,
    ) -> bool:
        """Whether a non-cancelled short-class job is queued or owned by a worker thread."""
        for queued_project, request, job in self._pending:
            key = (queued_project, job.job_id)
            if (queued_project == project_id and key != excluding
                    and key not in self._cancelled
                    and classify_request(request) is JobQueueClass.SHORT):
                return True
        for key, request in self._active.items():
            if (key[0] == project_id and key != excluding and key not in self._cancelled
                    and classify_request(request) is JobQueueClass.SHORT):
                return True
        return False

    def _claim_project_start(self, project_id: str, key: tuple[str, str], lane: str, ticket: int) -> bool:
        """Take the project execution turn in class order, giving queued short jobs priority."""
        short_lane = lane.endswith(f":{JobQueueClass.SHORT.value}")
        with self._condition:
            while True:
                if key in self._cancelled:
                    return False
                ticket_ready = self._kind_start_next.get(lane, 1) == ticket
                project_free = project_id not in self._project_owner
                short_waiting = (
                    not short_lane
                    and self._has_pending_short_locked(project_id, excluding=key)
                )
                if ticket_ready and project_free and not short_waiting:
                    self._project_owner[project_id] = key
                    return True
                self._condition.wait()

    def _release_project_start(self, project_id: str, key: tuple[str, str]) -> None:
        with self._condition:
            if self._project_owner.get(project_id) == key:
                self._project_owner.pop(project_id, None)
            if self._turn_locked_owners.get(project_id) == key:
                self._turn_locked_owners.pop(project_id, None)
            self._condition.notify_all()

    def project_turn_owner(self, project_id: str) -> str | None:
        """Return the job_id holding a non-yielding project turn (e.g., during retry)."""
        with self._condition:
            key = self._turn_locked_owners.get(project_id)
            if key is not None and self._project_owner.get(project_id) == key:
                return key[1]
            return None

    @contextmanager
    def _try_gpu_slot_for_reclaim(self) -> Iterator[bool]:
        """Try to claim the in-process GPU slot without blocking, for CPU RAM reclaim."""
        if not self._gpu_lock.acquire(blocking=False):
            yield False
            return
        try:
            yield True
        finally:
            self._gpu_lock.release()

    def _dispatch(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if self._closed and not self._pending:
                    return
                project_id, request, job = self._pending.popleft()
                key = (project_id, job.job_id)
                cancelled_pending = key in self._cancelled
                if not cancelled_pending or request.kind in _AUDIO_REVIEW_KINDS:
                    # A pending audio review still owns work while its report and terminal
                    # snapshot are written, even though no adapter has started.
                    self._active[key] = request
                    self._active_jobs[key] = job
            if cancelled_pending:
                if request.kind is AdapterKind.AGY_AUDIO_REVIEW:
                    threading.Thread(
                        target=self._finish_cancelled_pending_agy_review,
                        args=(project_id, request, job, key),
                        name=f"agy-cancel-{job.job_id}", daemon=True,
                    ).start()
                    continue
                cancel_error = JobError(
                    JobErrorKind.CANCELLED,
                    "job cancelled before adapter start",
                    job_id=job.job_id,
                    shot_id=job.shot_id,
                    run_id=job.run_id,
                    origin="runner",
                )
                terminal_job = job.model_copy(deep=True)
                try:
                    store = self.store_for(project_id)
                    if request.kind in _AUDIO_REVIEW_KINDS:
                        cancel_error.message = "audio review cancelled before adapter start"
                        cancel_error.args = (cancel_error.message,)
                        self._persist_audio_review_terminal(store, request, job, cancel_error)
                        _apply_job_failure(terminal_job, cancel_error, self.settings)
                        append_job(store._root, terminal_job)
                    else:
                        latest = read_job(store._root, job.job_id)
                        if latest is not None and latest.get("state") not in TERMINAL_STATES:
                            terminal_job = Job.model_validate(latest)
                            _apply_job_failure(terminal_job, cancel_error, self.settings)
                            append_job(store._root, terminal_job)
                except Exception as write_error:  # noqa: BLE001 - a failed terminal write stays recoverable and must not kill dispatch.
                    _LOGGER.exception(
                        "could not persist cancelled pending job %s; retaining its terminal snapshot for reads",
                        job.job_id,
                    )
                    _apply_job_failure(terminal_job, cancel_error, self.settings)
                    try:
                        latest = read_job(self.store_for(project_id)._root, job.job_id)
                    except Exception:  # noqa: BLE001 - retain the terminal snapshot if storage is unavailable.
                        latest = None
                    if latest is None or latest.get("state") not in TERMINAL_STATES:
                        terminal_job.error_message = (
                            f"{cancel_error.message}; also failed to persist cancellation: "
                            f"{type(write_error).__name__}: {write_error}"
                        )
                        terminal_job.error_cause = {
                            "type": type(write_error).__qualname__,
                            "message": str(write_error) or type(write_error).__name__,
                        }
                        with self._condition:
                            self._failed_unpersisted[key] = terminal_job.model_copy(deep=True)
                finally:
                    with self._condition:
                        self._active.pop(key, None)
                        self._active_jobs.pop(key, None)
                        self._cancelled.discard(key)
                        self._condition.notify_all()
                continue
            with self._condition:
                self._active[key] = request
                self._active_jobs[key] = job
                kind = self._start_lane_for(project_id, request)
                start_ticket = self._kind_start_assigned.get(kind, 0) + 1
                self._kind_start_assigned[kind] = start_ticket
                self._kind_start_next.setdefault(kind, 1)
            thread = threading.Thread(
                target=self._execute_ordered,
                args=(project_id, request, job, key, kind, start_ticket),
                name=f"adapter-{job.job_id}", daemon=True,
            )
            try:
                thread.start()
            except Exception as exc:  # noqa: BLE001 - preserve the queue if Python cannot start a worker thread.
                if thread.ident is not None:
                    # A platform thread implementation may raise after starting. Let
                    # that worker own its ticket if it actually has an identity.
                    continue
                self._advance_start_ticket(kind, start_ticket)
                error = JobError.from_exception(
                    exc,
                    job_id=job.job_id,
                    shot_id=job.shot_id,
                    run_id=job.run_id,
                    origin="runner",
                )
                try:
                    store = self.store_for(project_id)
                    root = store._root
                except Exception:  # noqa: BLE001 - terminal state is retained in memory if storage is unavailable.
                    store = None
                    root = None
                self._finalize_execute_failure(
                    project_id, store, root, request, job, key, error,
                    project_lock=None,
                )
                with self._condition:
                    self._active.pop(key, None)
                    self._active_jobs.pop(key, None)
                    self._condition.notify_all()

    def _advance_start_ticket(self, kind: str, ticket: int) -> None:
        """Complete a start-order ticket, skipping any earlier failed launches."""
        with self._condition:
            next_ticket = self._kind_start_next.get(kind, 1)
            if ticket < next_ticket:
                return
            skipped = self._kind_start_skipped.setdefault(kind, set())
            skipped.add(ticket)
            while next_ticket in skipped:
                skipped.remove(next_ticket)
                next_ticket += 1
            self._kind_start_next[kind] = next_ticket
            self._condition.notify_all()

    def _execute_ordered(
        self,
        project_id: str,
        request: AdapterRequest,
        job: Job,
        key: tuple[str, str],
        kind: str,
        ticket: int,
    ) -> None:
        """Run in class order; let queued short jobs pass only unstarted long work."""
        queue_class = classify_request(request)
        is_audio_review = queue_class is JobQueueClass.AUDIO_REVIEW
        is_short = queue_class is JobQueueClass.SHORT
        project_lock = self._project_lock_for(project_id)
        project_locked = False
        gpu_locked = False
        project_claimed = False
        ticket_advanced = False
        cpu_fallback: str | None = None

        def mark_started() -> None:
            nonlocal ticket_advanced
            if not ticket_advanced:
                self._advance_start_ticket(kind, ticket)
                ticket_advanced = True
                if not is_audio_review:
                    with self._condition:
                        if self._project_owner.get(project_id) == key:
                            self._turn_locked_owners[project_id] = key

        def yield_if_priority() -> bool:
            # A start ticket is retired once the adapter starts. A retry already owns
            # its project turn and may not yield it and then try to reclaim that ticket.
            # First-class (short) jobs never give way to each other.
            if ticket_advanced or is_audio_review or is_short:
                return False
            with self._condition:
                return self._has_pending_short_locked(project_id, excluding=key)

        def yield_project_turn() -> bool:
            nonlocal project_locked, gpu_locked, project_claimed
            # JobQueue releases its GPU lease before this hook. Drop the runner
            # locks and project turn, then let all queued short jobs finish.
            if gpu_locked:
                self._gpu_lock.release()
                gpu_locked = False
            if project_locked:
                project_lock.release()
                project_locked = False
            if project_claimed:
                self._release_project_start(project_id, key)
                project_claimed = False
            with self._condition:
                while self._has_pending_short_locked(project_id, excluding=key):
                    if key in self._cancelled:
                        return False
                    self._condition.wait()
            if not self._claim_project_start(project_id, key, kind, ticket):
                return False
            project_claimed = True
            if not self._acquire_lock_until_cancelled(project_lock, key):
                self._release_project_start(project_id, key)
                project_claimed = False
                return False
            project_locked = True
            return True

        def acquire_gpu_with_priority() -> bool:
            nonlocal gpu_locked
            while True:
                if self._is_cancelled(key):
                    return False
                if yield_if_priority():
                    if not yield_project_turn():
                        return False
                    continue
                if self._gpu_lock.acquire(timeout=0.05):
                    gpu_locked = True
                    return True

        def on_priority_yield() -> None:
            if not yield_project_turn():
                raise _job_error(
                    JobErrorKind.CANCELLED,
                    "job cancelled while yielding to a short job",
                    job,
                )
            if (
                request.kind in _GPU_KINDS
                and cpu_fallback is None
                and not acquire_gpu_with_priority()
            ):
                raise _job_error(
                    JobErrorKind.CANCELLED,
                    "job cancelled while reacquiring the GPU execution slot",
                    job,
                )

        try:
            if is_audio_review:
                with self._condition:
                    while (
                        self._kind_start_next.get(kind, 1) != ticket
                        and key not in self._cancelled
                    ):
                        self._condition.wait()
                    cancelled_before_start = key in self._cancelled
            else:
                project_claimed = self._claim_project_start(project_id, key, kind, ticket)
                cancelled_before_start = not project_claimed
            if not cancelled_before_start and not is_audio_review:
                project_locked = self._acquire_lock_until_cancelled(project_lock, key)
                if not project_locked:
                    # Let _execute_job persist the cancellation through the same
                    # terminal path as cancellation before its first wait.
                    cancelled_before_start = True
            if (
                not cancelled_before_start
                and request.kind in _GPU_KINDS
                and project_locked
            ):
                # A build that will run on CPU never touches the GPU slot.
                cpu_fallback = self._location_cpu_fallback(project_id, request)
                if cpu_fallback is None:
                    if not acquire_gpu_with_priority():
                        # The worker has not entered adapter execution. Route the
                        # cancellation through _execute_job so it is journalled and
                        # removed from active tracking on every path.
                        cancelled_before_start = True
                    else:
                        # The GPU may have gone while this job waited for the slot.
                        cpu_fallback = self._location_cpu_fallback(project_id, request)
                        if cpu_fallback is not None:
                            self._gpu_lock.release()
                            gpu_locked = False
            self._execute_job(
                project_id,
                request,
                job,
                key,
                project_lock=(
                    project_lock
                    if project_locked or request.kind is AdapterKind.AGY_AUDIO_REVIEW
                    else None
                ),
                gpu_lock_held=gpu_locked,
                cpu_fallback=cpu_fallback,
                on_started=mark_started,
                yield_if_priority=yield_if_priority,
                on_priority_yield=on_priority_yield,
            )
        except Exception as exc:  # noqa: BLE001 - the ordered owner must terminalize pre-start failures too.
            error = JobError.from_exception(
                exc, job_id=job.job_id, shot_id=job.shot_id,
                run_id=job.run_id, origin="runner",
            )
            try:
                store = self.store_for(project_id)
                root = store._root
            except Exception:  # noqa: BLE001 - retain terminal state if storage itself is unavailable.
                store = None
                root = None
            self._finalize_execute_failure(
                project_id, store, root, request, job, key, error,
                project_lock=project_lock if project_locked else None,
            )
        finally:
            if gpu_locked:
                self._gpu_lock.release()
            if project_locked:
                project_lock.release()
            if project_claimed:
                self._release_project_start(project_id, key)
            if not ticket_advanced:
                self._advance_start_ticket(kind, ticket)
            # _execute_ordered owns worker tracking as well as the project turn,
            # GPU lock and start ticket. This also covers cancellation while a
            # worker is waiting for either lock, before _execute_job can start.
            with self._condition:
                self._active.pop(key, None)
                self._active_jobs.pop(key, None)
                self._cancelled.discard(key)
                self._finalizing.discard(key)
                self._condition.notify_all()

    def _finish_cancelled_pending_agy_review(
        self, project_id: str, request: AdapterRequest, job: Job, key: tuple[str, str],
    ) -> None:
        try:
            store = self.store_for(project_id)
            error = JobError(
                JobErrorKind.CANCELLED,
                "audio review cancelled before adapter start",
                job_id=job.job_id,
                shot_id=job.shot_id,
                run_id=job.run_id,
            )
            self._persist_audio_review_terminal(
                store, request, job, error,
                project_lock=self._project_lock_for(project_id),
            )
            terminal_job = job.model_copy(deep=True)
            terminal_job.state = "cancelled"
            stamp_job_state(terminal_job, "cancelled")
            terminal_job.error_kind = error.kind.value
            terminal_job.error_message = error.message
            append_job(store._root, terminal_job)
        except Exception:  # noqa: BLE001 - a failed terminal write remains recoverable.
            _LOGGER.exception(
                "could not persist cancelled pending agy job %s; it remains nonterminal",
                job.job_id,
            )
        finally:
            with self._condition:
                self._active.pop(key, None)
                self._active_jobs.pop(key, None)
                self._cancelled.discard(key)
                self._condition.notify_all()

    def _project_lock_for(self, project_id: str) -> threading.Lock:
        with self._condition:
            return self._project_locks.setdefault(project_id, threading.Lock())

    def _acquire_lock_until_cancelled(
        self,
        lock: threading.Lock,
        key: tuple[str, str],
        *,
        poll_interval: float = 0.05,
    ) -> bool:
        """Acquire ``lock`` unless ``key`` is cancelled first; return whether acquired."""
        if self._is_cancelled(key):
            return False
        while not lock.acquire(timeout=poll_interval):
            if self._is_cancelled(key):
                return False
        return True

    def _location_cpu_fallback(self, project_id: str, request: AdapterRequest) -> str | None:
        """Why a Location build must run on CPU, or None when it takes the GPU.

        Location builds can still author and inspect a structure when the discrete GPU is
        off: their preview renderer switches to Cycles CPU. Other GPU operations continue
        to fail at their shared admission point.
        """
        if request.kind is not AdapterKind.LOCATION_BUILD:
            return None
        nvml = _kind_queue(self.queue_for, project_id, request.kind).nvml
        try:
            nvml.device_memory()
            nvml.process_usage()
        except JobError as exc:
            if exc.kind is not JobErrorKind.GPU_UNAVAILABLE:
                raise
            return (
                "Location structure previews ran on CPU because GPU admission/measurement was unavailable. "
                + exc.message
            )
        return None

    def _execute_job(self, project_id: str, request: AdapterRequest, job: Job,
                     key: tuple[str, str], *, project_lock: threading.Lock | None = None,
                     gpu_lock_held: bool = False,
                     cpu_fallback: str | None = None,
                     on_started: Callable[[], None] | None = None,
                     yield_if_priority: Callable[[], bool] | None = None,
                     on_priority_yield: Callable[[], None] | None = None) -> None:
        store: ProjectStore | None = None
        root: ProjectRoot | None = None
        try:
            store = self.store_for(project_id)
            root = store._root
            queue = _kind_queue(self.queue_for, project_id, request.kind)
            adapter = self.adapters.get(request.kind)
            set_cancel_check = getattr(adapter, "set_cancel_check", None)
            set_project_lock = getattr(adapter, "set_project_lock", None)
            set_finalization_check = getattr(adapter, "set_finalization_check", None)

            def begin_finalization() -> bool:
                # Claim publication under the same lock as cancel(). An immutable
                # report or package must never belong to a subsequently cancelled job.
                with self._condition:
                    if key in self._cancelled:
                        return False
                    self._finalizing.add(key)
                    return True

            def invoke_if_not_cancelled(active: Job) -> AdapterResult:
                if self._is_cancelled(key):
                    raise _job_error(
                        JobErrorKind.CANCELLED, "job cancelled before adapter start", active
                    )
                try:
                    _warn_ineffective_focus(request, active)
                    if (
                        _request_moves_shot_lifecycle(request)
                        or _is_still_render_request(request)
                    ):
                        # A still uses this path only for its no-transition state and
                        # current-version validation; it never enters BUILDING.
                        _begin_shot_work(store, request, active)
                    if callable(set_cancel_check):
                        # Installed here on the thread that calls the adapter, so a
                        # concurrent job on the same adapter keeps its own cancellation check.
                        set_cancel_check(lambda: self._is_cancelled(key))
                    if request.kind is AdapterKind.AGY_AUDIO_REVIEW and callable(set_project_lock):
                        set_project_lock(project_lock)
                    if (request.kind in {AdapterKind.AGY_AUDIO_REVIEW, AdapterKind.EXPORT}
                            and callable(set_finalization_check)):
                        set_finalization_check(begin_finalization)
                    value = adapter.invoke(request, active, queue=queue)
                    # The result is now ready to publish. Linearize it against cancel,
                    # persist every receipt/ledger entry, then let the queue journal
                    # completed. A restart can therefore never mistake an unpersisted
                    # success for a completed job.
                    with self._condition:
                        if key in self._cancelled:
                            raise _job_error(
                                JobErrorKind.CANCELLED,
                                "job cancelled before its result was registered",
                                active,
                            )
                        if key in self._active:
                            self._finalizing.add(key)
                    return value
                except Exception as exc:
                    raise JobError.from_exception(
                        exc, job_id=active.job_id, shot_id=active.shot_id,
                        run_id=active.run_id, origin="adapter",
                    ) from exc

            if self._is_cancelled(key):
                raise _job_error(JobErrorKind.CANCELLED, "job cancelled before adapter start", job)
            if cpu_fallback is not None:
                job.resource_metrics["gpu_cpu_fallback"] = 1.0
                if cpu_fallback not in job.warnings:
                    job.warnings.append(cpu_fallback)

            if request.kind in _GPU_KINDS and cpu_fallback is None:
                if not gpu_lock_held and not self._acquire_lock_until_cancelled(self._gpu_lock, key):
                    raise _job_error(
                        JobErrorKind.CANCELLED,
                        "job cancelled while waiting for GPU execution slot",
                        job,
                    )
                try:
                    if self._is_cancelled(key):
                        raise _job_error(
                            JobErrorKind.CANCELLED,
                            "job cancelled before adapter start",
                            job,
                        )
                    previous_attempt_limit = queue.attempt_limit
                    if request.kind in _SINGLE_ATTEMPT_GPU_KINDS:
                        queue.attempt_limit = 1
                    try:
                        value = queue.run(
                            job, invoke_if_not_cancelled,
                            cancel_check=lambda: self._is_cancelled(key),
                            on_started=on_started,
                            yield_if_priority=yield_if_priority,
                            on_priority_yield=on_priority_yield,
                            on_success=lambda returned: self._persist_job_success(
                                store, root, request, job, returned,
                            ),
                            # The failure path below writes terminal receipts first, then
                            # journals failed/cancelled.
                            journal_terminal=False,
                        )
                    finally:
                        queue.attempt_limit = previous_attempt_limit
                finally:
                    if not gpu_lock_held:
                        self._gpu_lock.release()
            else:
                queue._transition(job, "queued")
                preflight = (
                    queue.preflight_cpu
                    if request.kind in _CPU_KINDS or cpu_fallback is not None
                    else queue.preflight
                )
                while True:
                    admitted = queue.await_admission(
                        job,
                        preflight,
                        cancel_check=lambda: self._is_cancelled(key),
                        yield_if_priority=yield_if_priority,
                        try_gpu_slot=self._try_gpu_slot_for_reclaim,
                    )
                    if admitted is False or (yield_if_priority is not None and yield_if_priority()):
                        if on_priority_yield is None:
                            raise RuntimeError("priority admission yield has no runner handoff")
                        queue._persist(job)
                        on_priority_yield()
                        continue
                    break
                if self._is_cancelled(key):
                    raise _job_error(JobErrorKind.CANCELLED, "job cancelled before adapter start", job)
                job.attempts += 1
                queue._persist(job)
                queue._transition(job, "running")
                if on_started is not None:
                    on_started()
                value = invoke_if_not_cancelled(job)
                self._persist_job_success(store, root, request, job, value)
                try:
                    queue._transition(job, "completed")
                except Exception:  # noqa: BLE001 - separate publication from a journal write failure.
                    if (request.kind is not AdapterKind.EXPORT
                            or job.result is None or job.state != "completed"):
                        raise
                    # The verified package is already immutable. Report the failed
                    # append and let wait_for_job flush the same completed snapshot.
                    _LOGGER.exception("could not journal published export job %s", job.job_id)
                    job.warnings.append(
                        "Export published, but the first completed job journal write failed."
                    )
                    job.result["warnings"] = list(job.warnings)
                    with self._condition:
                        self._failed_unpersisted[key] = job.model_copy(deep=True)
        except JobError as exc:
            self._finalize_execute_failure(
                project_id, store, root, request, job, key, exc, project_lock,
            )
        except Exception as exc:  # noqa: BLE001 - adapter failures are classified at the job boundary.
            error = JobError.from_exception(
                exc, job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id, origin="runner"
            )
            self._finalize_execute_failure(
                project_id, store, root, request, job, key, error, project_lock,
            )

    def _finalize_execute_failure(
        self,
        project_id: str,
        store: ProjectStore | None,
        root: ProjectRoot | None,
        request: AdapterRequest,
        job: Job,
        key: tuple[str, str],
        error: JobError,
        project_lock: threading.Lock | None,
    ) -> None:
        """Keep a terminal job record even if a terminal failure hook itself breaks."""
        if store is None or root is None:
            self._retain_unpersisted_job_failure(key, job, error)
            return
        try:
            self._handle_execute_terminal_failure(
                project_id=project_id,
                store=store,
                root=root,
                request=request,
                job=job,
                key=key,
                error=error,
                project_lock=project_lock,
            )
            return
        except Exception as failure_path_error:  # noqa: BLE001 - this is itself a failure to persist.
            _LOGGER.exception("terminal failure handler raised for job %s", job.job_id)
            error.message = (
                f"{error.message}; terminal failure handling also raised "
                f"{type(failure_path_error).__name__}: {failure_path_error}"
            )
            error.args = (error.message,)
            error.__cause__ = failure_path_error
            error.origin = error.origin or "runner"
            job.current_phase = "cancelled" if error.kind is JobErrorKind.CANCELLED else "failed"
            try:
                latest = read_job(root, job.job_id)
            except Exception:  # noqa: BLE001 - attempt the terminal append even if inspection failed.
                latest = None
            if latest is not None and latest.get("state") in TERMINAL_STATES:
                return
            try:
                _persist_job(root, job, error, self.settings)
                return
            except Exception as final_write_error:  # noqa: BLE001 - retain a failed snapshot for wait/recovery.
                error.message = (
                    f"{error.message}; terminal journal write also failed: "
                    f"{type(final_write_error).__name__}: {final_write_error}"
                )
                error.args = (error.message,)
                error.__cause__ = final_write_error
                _apply_job_failure(job, error, self.settings)
                with self._condition:
                    self._failed_unpersisted[key] = job.model_copy(deep=True)

    def _retain_unpersisted_job_failure(
        self, key: tuple[str, str], job: Job, error: JobError,
    ) -> None:
        """Keep a terminal failure readable when the project root cannot be obtained."""
        if error.origin is None:
            error.origin = "runner"
        _apply_job_failure(job, error, self.settings)
        with self._condition:
            self._failed_unpersisted[key] = job.model_copy(deep=True)
        _LOGGER.error(
            "could not obtain project storage while finalizing job %s; retained terminal state in memory: %s",
            job.job_id,
            error.message,
        )

    def _handle_execute_terminal_failure(
        self,
        *,
        project_id: str,
        store: ProjectStore,
        root: ProjectRoot,
        request: AdapterRequest,
        job: Job,
        key: tuple[str, str],
        error: JobError,
        project_lock: threading.Lock | None,
    ) -> None:
        """Persist terminal receipts and ensure a terminal failed/cancelled snapshot is always recorded."""
        terminal_state = "cancelled" if error.kind is JobErrorKind.CANCELLED else "failed"
        if request.kind is AdapterKind.LOCATION_BUILD and error.retryable:
            error.message = (
                f"{error.message}; Location builds are single-attempt, so submit a new build "
                "with a new run_id to retry"
            )
            error.args = (error.message,)
        try:
            self._persist_location_build_terminal(store, root, request, job, error)
        except Exception as hook_error:  # noqa: BLE001
            _LOGGER.exception("location build terminal hook failed for job %s", job.job_id)
            error.add_note(f"location terminal persistence failed: {type(hook_error).__name__}: {hook_error}")
        if request.kind in _AUDIO_REVIEW_KINDS:
            try:
                self._persist_audio_review_terminal(
                    store, request, job, error,
                    project_lock=project_lock if request.kind is AdapterKind.AGY_AUDIO_REVIEW else None,
                )
            except Exception as hook_error:  # noqa: BLE001
                _LOGGER.exception("audio review terminal hook failed for job %s", job.job_id)
                error.add_note(f"audio review terminal persistence failed: {type(hook_error).__name__}: {hook_error}")
        if request.kind is AdapterKind.H3_CANDIDATE:
            try:
                from orchestrator.service.minimax_h3 import persist_h3_terminal
                persist_h3_terminal(store, job, request.payload["request"], status=terminal_state)
            except Exception as receipt_error:  # noqa: BLE001
                error.add_note(f"H3 terminal GenerationRun persistence failed: {type(receipt_error).__name__}: {receipt_error}")
        if not (error.kind is JobErrorKind.CANCELLED and job.attempts == 0):
            try:
                self._persist_take_terminal(
                    store, job, request, status=terminal_state, error=error,
                )
            except Exception as hook_error:  # noqa: BLE001
                error.add_note(f"take terminal persistence failed: {type(hook_error).__name__}: {hook_error}")
        if request.kind in _PROP_KINDS:
            try:
                self._persist_prop_terminal(store, job, request, error, status=terminal_state)
            except Exception as hook_error:  # noqa: BLE001
                error.add_note(f"prop terminal persistence failed: {type(hook_error).__name__}: {hook_error}")
        pending_cascade_refusal = (
            error.kind is JobErrorKind.INVALID_MANIFEST
            and error.message.startswith("pending cascade plan(s)")
        )
        if (
            error.kind is not JobErrorKind.CANCELLED
            and not pending_cascade_refusal
            and _request_moves_shot_lifecycle(request)
        ):
            try:
                lifecycle_error = _fail_shot_after_job_error(store, request)
            except Exception as hook_error:  # noqa: BLE001
                lifecycle_error = hook_error
            if lifecycle_error is not None:
                error.message = (
                    f"{error.message}; also failed to move the Shot from building to "
                    f"failed: {lifecycle_error}"
                )
                error.args = (error.message,)
                error.__cause__ = lifecycle_error
        # A transition can update the in-memory object before its journal append
        # raises. Treat that state as terminal only after confirming the journal
        # contains a terminal snapshot; otherwise retry the write below.
        persisted = None
        try:
            persisted = read_job(root, job.job_id)
        except Exception as read_error:  # noqa: BLE001 - a read failure must not block terminal persistence.
            error.add_note(
                f"could not inspect the latest job journal before terminal persistence: "
                f"{type(read_error).__name__}: {read_error}"
            )
        if persisted is not None and persisted.get("state") in TERMINAL_STATES:
            return

        job.current_phase = terminal_state
        try:
            if job.state in {"failed", "cancelled"}:
                _persist_job(root, job, error, self.settings)
            else:
                queue = _kind_queue(self.queue_for, project_id, request.kind)
                queue._transition(job, terminal_state, error=error)
            return
        except Exception as transition_error:  # noqa: BLE001
            persist_error = JobError.from_exception(
                transition_error,
                job_id=job.job_id,
                shot_id=job.shot_id,
                run_id=job.run_id,
                origin="runner",
            )
            persist_error.message = (
                f"{error.message}; also failed during terminal job transition: "
                f"{type(transition_error).__name__}: {transition_error}"
            )
            persist_error.args = (persist_error.message,)
            persist_error.__cause__ = error
            try:
                _persist_job(root, job, persist_error, self.settings)
                return
            except Exception as final_write_error:  # noqa: BLE001
                _LOGGER.exception(
                    "failed to persist terminal job snapshot for %s; retaining in-memory failed state",
                    job.job_id,
                )
                job.state = terminal_state
                stamp_job_state(job, terminal_state)
                fallback = JobError.from_exception(
                    final_write_error,
                    job_id=job.job_id,
                    shot_id=job.shot_id,
                    run_id=job.run_id,
                    origin="runner",
                )
                fallback.message = (
                    f"{persist_error.message}; also failed to write terminal journal: "
                    f"{type(final_write_error).__name__}: {final_write_error}"
                )
                fallback.args = (fallback.message,)
                _apply_job_failure(job, fallback, self.settings)
                with self._condition:
                    self._failed_unpersisted[key] = job.model_copy(deep=True)

    @staticmethod
    def _persist_prop_terminal(
        store: ProjectStore, job: Job, request: AdapterRequest, error: BaseException, *, status: str,
    ) -> None:
        """Record a failed/cancelled prop run without replacing the primary job error."""
        if job.attempts < 1:
            return
        try:
            from orchestrator.service.props import persist_prop_terminal

            persist_prop_terminal(store, job, request, error, status=status)
        except (CommandDeadlineExceeded, AppendDeadlineExceeded):
            raise
        except Exception as receipt_error:  # noqa: BLE001 - a receipt failure annotates the primary job error.
            error.add_note(
                f"prop terminal GenerationRun persistence failed: "
                f"{type(receipt_error).__name__}: {receipt_error}"
            )

    @staticmethod
    def _persist_audio_review_terminal(
        store: ProjectStore, request: AdapterRequest, job: Job, error: JobError,
        *, project_lock: threading.Lock | None = None,
    ) -> None:
        """Ensure a pre-helper failure still has a project-visible immutable report."""
        try:
            from contextlib import nullcontext
            from orchestrator.service.audio_review import persist_minimal_audio_review_if_missing

            lock_context = project_lock if project_lock is not None else nullcontext()
            with lock_context:
                persist_minimal_audio_review_if_missing(
                    store,
                    audio_review_id=job.run_id or request.record_id,
                    job_id=job.job_id,
                    snapshot=request.payload["snapshot"],
                    status="cancelled" if error.kind is JobErrorKind.CANCELLED else "failed",
                    errors=[{
                        "family": "job", "kind": error.kind.value, "message": error.message,
                        "retryable": error.retryable, "remediation": error.remediation,
                    }],
                )
        except (CommandDeadlineExceeded, AppendDeadlineExceeded):
            raise
        except Exception as report_error:  # noqa: BLE001 - keep the primary failure and annotate the record.
            message = (
                f"audio review terminal report persistence failed: "
                f"{type(report_error).__name__}: {report_error}"
            )
            _LOGGER.exception(
                "audio review terminal report persistence failed for job %s",
                job.job_id,
            )
            error.add_note(message)
            error.message = f"{error.message}; {message}"
            error.args = (error.message,)
            if job.state in {"failed", "cancelled"}:
                job.error_kind = error.kind.value
                job.error_message = error.message
                append_job(store._root, job)

    @staticmethod
    def _persist_take_terminal(store: ProjectStore, job: Job, request: AdapterRequest, *,
                               status: str, error: BaseException) -> None:
        if request.kind not in _TAKE_KINDS:
            return
        try:
            persist_terminal = _take_persistence(request.kind)[1]
            persist_terminal(store, job, request.payload["request"], status=status)
        except (CommandDeadlineExceeded, AppendDeadlineExceeded):
            raise
        except Exception as receipt_error:  # noqa: BLE001 - a receipt failure annotates the primary job error.
            error.add_note(f"take terminal GenerationRun persistence failed: "
                           f"{type(receipt_error).__name__}: {receipt_error}")

    def _persist_recovered_terminal(
        self,
        store: ProjectStore,
        job: Job,
        request: AdapterRequest,
        error: JobError,
        *,
        apply_shot_failure: bool = True,
        project_lock: threading.Lock | None = None,
    ) -> None:
        """Apply the same per-kind terminal path as an in-process worker failure."""
        _validate_recovery_binding(job, request)
        if request.kind in _AUDIO_REVIEW_KINDS:
            self._persist_audio_review_terminal(
                store, request, job, error,
                project_lock=project_lock if request.kind is AdapterKind.AGY_AUDIO_REVIEW else None,
            )
        if request.kind is AdapterKind.H3_CANDIDATE:
            from orchestrator.service.minimax_h3 import persist_h3_terminal

            persist_h3_terminal(store, job, request.payload["request"], status="failed")
        self._persist_take_terminal(store, job, request, status="failed", error=error)
        if request.kind in _PROP_KINDS:
            self._persist_prop_terminal(store, job, request, error, status="failed")
        if apply_shot_failure and _recovery_applies_shot_failure(request):
            lifecycle_error = _fail_shot_after_job_error(store, request)
            if lifecycle_error is not None:
                error.add_note(
                    f"also failed to move the Shot from building to failed: {lifecycle_error}"
                )

    def _persist_job_success(
        self,
        store: ProjectStore,
        root: ProjectRoot,
        request: AdapterRequest,
        job: Job,
        value: Any,
    ) -> None:
        """Persist a result before the queue appends its completed snapshot."""
        result = value if isinstance(value, AdapterResult) else AdapterResult(
            artifact_path=_artifact_path(request.kind, value, request.payload),
            value=value,
        )
        if request.kind is AdapterKind.H3_CANDIDATE:
            from orchestrator.service.minimax_h3 import persist_h3_candidate

            persist_h3_candidate(store, job, result.value, request.payload["request"])
        elif request.kind in _TAKE_KINDS:
            persist_success = _take_persistence(request.kind)[0]
            persist_success(store, job, result.value, request.payload["request"])
        elif request.kind in _PROP_KINDS:
            from orchestrator.service.props import persist_prop_success

            persist_prop_success(store, job, request, result.value)
        elif request.kind is AdapterKind.LOCATION_BUILD:
            receipt_success, inputs_verified = self._persist_location_build(
                store, root, request, job, result.value,
            )
            if not receipt_success:
                report = result.value.report if isinstance(result.value.report, dict) else {}
                report_hint = (
                    f"Inspect get_location_build_report using run_id {job.run_id!r}."
                )
                failure_kind = report.get("terminal_error_kind") or report.get("failure_kind")
                failure_message = (
                    report.get("terminal_error_message") or report.get("error")
                    or f"Location build failed for {request.record_id!r}@{request.record_version}."
                )
                try:
                    classified_failure = JobErrorKind(failure_kind) if failure_kind else None
                except ValueError:
                    classified_failure = None
                failure_phase = report.get("failure_phase")
                if (
                    classified_failure is JobErrorKind.INTERNAL
                    and failure_phase in {
                        "location_script", "structure_validation", "structure_safety_inspection",
                    }
                ):
                    raise JobError(
                        JobErrorKind.INTERNAL,
                        f"Location build script failed for {request.record_id!r}@{request.record_version}; "
                        f"{failure_message} {report_hint}",
                        job_id=job.job_id, run_id=job.run_id,
                        remediation=(
                            "Read the Location build report and traceback, correct the build_script or its "
                            "structure output, then submit a new build_location run."
                        ),
                    )
                if classified_failure is not None:
                    raise JobError(
                        classified_failure,
                        f"{failure_message} {report_hint}",
                        job_id=job.job_id, run_id=job.run_id,
                    )
                if not inputs_verified:
                    raise JobError(
                        JobErrorKind.INVALID_MANIFEST,
                        f"Location inputs for {request.record_id!r}@{request.record_version} "
                        f"changed or could not be verified; {report_hint}",
                        job_id=job.job_id, run_id=job.run_id,
                        remediation=(
                            "Review the Location build report, confirm the current Location and its "
                            "asset hashes, then submit a build for the current version."
                        ),
                    )
                if (
                    report.get("worker_report_available") is False
                    or report.get("failure_phase") == "worker_startup"
                ):
                    startup_detail = (
                        "exited without a readable build report"
                        if report.get("worker_report_available") is False
                        else "failed during worker startup"
                    )
                    raise JobError(
                        JobErrorKind.WORKER_UNREACHABLE,
                        f"Blender or its AppContainer worker {startup_detail} "
                        f"for Location {request.record_id!r}; {report_hint}",
                        job_id=job.job_id, run_id=job.run_id,
                    )
                if failure_phase in {"location_script", "structure_validation", "structure_safety_inspection"}:
                    raise JobError(
                        JobErrorKind.INTERNAL,
                        f"Location build script failed for {request.record_id!r}@{request.record_version}; "
                        f"{report_hint}",
                        job_id=job.job_id, run_id=job.run_id,
                        remediation=(
                            "Read the Location build report and traceback, correct the build_script or its "
                            "structure output, then submit a new build_location run."
                        ),
                    )
                raise JobError(
                    JobErrorKind.INTERNAL,
                    f"Location build worker failed during {report.get('failure_phase') or 'completion'} "
                    f"for {request.record_id!r}@{request.record_version}; {report_hint}",
                    job_id=job.job_id, run_id=job.run_id,
                    remediation=(
                        "Read the Location build report and logs to identify the failed output stage; "
                        "correct the script if its output caused the failure, otherwise report the worker issue."
                    ),
                )
        elif request.kind not in _AUDIO_REVIEW_KINDS:
            self._record_result(store, root, request, job, result)

    def _persist_location_build(
        self,
        store: ProjectStore,
        root: ProjectRoot,
        request: AdapterRequest,
        job: Job,
        result: Any,
    ) -> tuple[bool, bool]:
        """Save the immutable Location build report and output hashes before job terminal state."""
        if request.kind is not AdapterKind.LOCATION_BUILD or request.binding != "location":
            raise _job_error(JobErrorKind.INVALID_MANIFEST, "Location build result has the wrong binding", job)
        if (
            result.location_id != request.record_id
            or result.location_version != request.record_version
            or result.run_id != job.run_id
            or job.target_id != request.record_id
        ):
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "Location build result identity does not match its job", job)
        if not isinstance(result.input_hashes, dict):
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "Location build input hashes must be an object", job)
        if result.success and not result.blend_path:
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "Successful Location build has no structure .blend", job)
        run_prefix = f"generations/{job.run_id}"
        if result.report_path != f"{run_prefix}/report.json":
            raise _job_error(
                JobErrorKind.CORRUPT_ARTIFACT,
                "Location build result report path does not match its run receipt path",
                job,
            )
        if result.blend_path and result.blend_path != f"{run_prefix}/structure.blend":
            raise _job_error(
                JobErrorKind.CORRUPT_ARTIFACT,
                "Location build result structure path does not match its run receipt path",
                job,
            )
        if result.log_path and result.log_path != f"{run_prefix}/build.log":
            raise _job_error(
                JobErrorKind.CORRUPT_ARTIFACT,
                "Location build result log path does not match its run receipt path",
                job,
            )
        if any(
            len(path.split("/")) != 4
            or path.split("/")[:3] != ["generations", str(job.run_id), "previews"]
            or Path(path).suffix.lower() != ".png"
            or "\\" in path
            for path in result.preview_paths
        ):
            raise _job_error(
                JobErrorKind.CORRUPT_ARTIFACT,
                "Location build previews must be PNG files under their run directory",
                job,
            )

        declared_paths = [result.report_path]
        if result.blend_path:
            declared_paths.append(result.blend_path)
        declared_paths.extend(result.preview_paths)
        if result.log_path:
            declared_paths.append(result.log_path)
        if len(declared_paths) != len(set(declared_paths)):
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "Location build output paths are not unique", job)

        with store.command():
            expected_input_hashes: dict[str, str] | None = None
            input_hash_error: str | None = None
            try:
                _location, current_token = store.load_with_version(Location, request.record_id)
                historical_location = store.load(Location, request.record_id, version=request.record_version)
                from orchestrator.service.compose import location_build_input_hashes

                expected_input_hashes = location_build_input_hashes(store, historical_location)
            except RecordNotFound:
                current_token = -1
            except Exception as exc:
                input_hash_error = f"Could not verify Location build inputs: {type(exc).__name__}: {exc}"
            inputs_verified = (
                expected_input_hashes is not None
                and result.input_hashes == expected_input_hashes
                and result.input_hashes.get("script") == result.script_sha256
            )
            valid_success = bool(result.success and inputs_verified)
            current_at_completion = current_token == request.record_version and inputs_verified

            prior_location_orders = [
                run.completion_order for run in store.list_generation_runs()
                if run.target_kind == "location" and run.target_id == request.record_id
                and run.completion_order is not None
            ]
            completion_order = max(prior_location_orders, default=0) + 1

            resolved_paths: dict[str, Path] = {}
            for relative in declared_paths:
                path = root.resolve(relative)
                if path.is_file():
                    resolved_paths[relative] = path
            report_path = resolved_paths.get(result.report_path)
            if report_path is None:
                if not isinstance(result.report, dict):
                    raise _job_error(
                        JobErrorKind.CORRUPT_ARTIFACT,
                        f"Location build report is missing: {result.report_path}",
                        job,
                    )
                root.make_dir(run_prefix)
                root.write_text(
                    result.report_path,
                    json.dumps(result.report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
                )
                report_path = root.resolve(result.report_path)
                resolved_paths[result.report_path] = report_path
            if result.success and result.blend_path not in resolved_paths:
                raise _job_error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"Successful Location structure .blend is missing: {result.blend_path}",
                    job,
                )

            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise _job_error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"Location build report is unreadable: {type(exc).__name__}: {exc}",
                    job,
                ) from exc
            if not isinstance(report, dict):
                raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "Location build report must be a JSON object", job)
            report["success"] = valid_success
            report["input_hashes_verified"] = inputs_verified
            if input_hash_error:
                report_errors = report.get("errors")
                if not isinstance(report_errors, list):
                    report_errors = []
                    report["errors"] = report_errors
                report_errors.append(input_hash_error)
            if result.success and not inputs_verified:
                report_errors = report.get("errors")
                if not isinstance(report_errors, list):
                    report_errors = []
                    report["errors"] = report_errors
                report_errors.append(
                    "Location build input hashes differ from the submitted Location version."
                )
            report.setdefault("exit_code", result.exit_code)
            report.setdefault("stdout_tail", result.stdout_tail)
            report.setdefault("stderr_tail", result.stderr_tail)
            report.setdefault("traceback", result.traceback)
            report["current_at_completion"] = current_at_completion
            report["completion_order"] = completion_order
            root.write_text(
                result.report_path,
                json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
            )
            hashes = {
                relative: _sha256_file(path)
                for relative, path in resolved_paths.items()
            }
            blender_version = result.report.get("blender_version", "unknown") if isinstance(result.report, dict) else "unknown"
            generation = GenerationRun(
                run_id=result.run_id,
                tool="blender_location_build",
                tool_version=str(blender_version),
                invocation=(f"location={request.record_id}@{request.record_version} "
                            f"script_sha256={result.script_sha256}"),
                settings={
                    "location_id": request.record_id,
                    "location_version": request.record_version,
                    "script_sha256": result.script_sha256,
                    "success": valid_success,
                    "report_path": result.report_path,
                    "blend_path": result.blend_path or "",
                    "current_at_completion": current_at_completion,
                    "completion_order": completion_order,
                    "failure_kind": result.error_kind or "",
                    **({"exit_code": int(result.exit_code)} if result.exit_code is not None else {}),
                },
                output_paths=list(hashes),
                output_hashes=hashes,
                log_path=result.log_path if result.log_path in hashes else None,
                status=(
                    "completed" if valid_success
                    else "cancelled" if result.error_kind == JobErrorKind.CANCELLED.value
                    else "failed"
                ),
                resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
                target_kind="location",
                target_id=request.record_id,
                target_version=request.record_version,
                input_hashes=dict(result.input_hashes),
                completion_order=completion_order,
            )
            cascade_id: str | None = None
            if valid_success and current_at_completion:
                from orchestrator.service.dependencies import prepare_location_structure_invalidation

                structure_hash = generation.output_hashes.get(result.blend_path, "")
                cascade_id = prepare_location_structure_invalidation(
                    store,
                    location_id=request.record_id,
                    location_version=request.record_version,
                    build_run_id=result.run_id,
                    structure_blend_path=result.blend_path,
                    structure_sha256=structure_hash,
                )
            try:
                store.save(generation, expected_version=0)
            except Exception as exc:
                raise _job_error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"Location build GenerationRun {result.run_id!r} could not be saved: {exc}",
                    job,
                    cause=exc,
                ) from exc
            if cascade_id is not None:
                from orchestrator.service.dependencies import execute_location_structure_invalidation

                execute_location_structure_invalidation(store, cascade_id)
        self._cleanup_location_staging_after_receipt(root, job, result)
        return valid_success, inputs_verified

    @staticmethod
    def _cleanup_location_staging_after_receipt(
        root: ProjectRoot,
        job: Job,
        result: Any,
    ) -> None:
        staging_relative = getattr(result, "staging_relative", None)
        if staging_relative is None:
            return
        try:
            from orchestrator.adapters.blender.location_builder import (
                cleanup_location_staging_after_receipt,
            )

            cleanup_location_staging_after_receipt(
                root,
                staging_relative,
                job_id=job.job_id,
                run_id=job.run_id or "",
            )
        except Exception as exc:  # noqa: BLE001 - receipt is durable; leave journal for recovery.
            _LOGGER.warning(
                "Location staging cleanup deferred after GenerationRun save "
                "(job_id=%s run_id=%s stage=%s): %s: %s",
                job.job_id,
                job.run_id,
                staging_relative,
                type(exc).__name__,
                exc,
            )

    def _persist_location_build_terminal(
        self,
        store: ProjectStore,
        root: ProjectRoot,
        request: AdapterRequest,
        job: Job,
        error: JobError,
    ) -> None:
        if request.kind is not AdapterKind.LOCATION_BUILD:
            return
        result = getattr(error, "location_build_result", None)
        if result is None:
            return
        try:
            self._persist_location_build(store, root, request, job, result)
        except Exception as receipt_error:  # noqa: BLE001 - preserve the originating Blender failure.
            error.add_note(
                "Location terminal GenerationRun persistence failed: "
                f"{type(receipt_error).__name__}: {receipt_error}"
            )

    def _record_result(self, store: ProjectStore, root: ProjectRoot, request: AdapterRequest,
                       job: Job, result: AdapterResult) -> None:
        # Artifact is project-relative and resolved by the sole containment authority.
        artifact = root.resolve(result.artifact_path)
        if not artifact.is_file():
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"adapter output is missing: {result.artifact_path}",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        if request.kind is AdapterKind.EXPORT:
            # The adapter publishes a self-contained package, with no Shot or
            # Episode output ledger entry. Only its receipt paths belong on the job.
            package = result.value
            export_id = package.get("export_id") if isinstance(package, dict) else None
            if not isinstance(export_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", export_id):
                raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "invalid export package identity", job)
            directory = f"exports/{export_id}"
            blockers = package.get("publication_blockers")
            if (package.get("package_path") != f"{directory}/project"
                    or package.get("output_path") != f"{directory}/project/delivery.mp4"
                    or package.get("output_path") != result.artifact_path
                    or package.get("manifest_path") != f"{directory}/manifest.json"
                    or package.get("receipt_path") != f"{directory}/export.json"
                    or not root.resolve(package["manifest_path"]).is_file()
                    or not root.resolve(package["receipt_path"]).is_file()
                    or not isinstance(blockers, list)
                    or any(not isinstance(item, str) for item in blockers)):
                raise _job_error(
                    JobErrorKind.CORRUPT_ARTIFACT, "export result does not match its published package", job,
                )
            job.result = {**package, "warnings": list(job.warnings)}
            job.progress = 1.0
            return
        if request.kind is AdapterKind.ASSEMBLE:
            receipt = result.value
            if (not isinstance(receipt, EpisodeOutput)
                    or receipt.episode_id != request.episode_id
                    or receipt.relative_path != result.artifact_path):
                raise _job_error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "cut assembly result does not match its EpisodeOutput receipt",
                    job,
                )
            outputs = store.list_episode_outputs(request.episode_id or "")
            if not any(output.output_id == receipt.output_id for output in outputs):
                raise _job_error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "cut assembly receipt was not persisted to the Episode output ledger",
                    job,
                )
            return
        hasher = hashlib.sha256()
        with artifact.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        with store.command():
            try:
                shot, token = store.load_with_version(
                    Shot, request.record_id, episode_id=request.episode_id,
                )
            except RecordNotFound as exc:
                raise _job_error(JobErrorKind.INVALID_MANIFEST,
                                 "bound Shot was deleted before recording; restore the Shot history", job,
                                 cause=exc) from exc
            kind = _output_kind(request.kind, request.payload)
            provenance = _provenance(kind, result.value)
            if kind is ShotOutputKind.DEGRADED:
                frame_count = provenance.get("frame_count")
                output_fps = provenance.get("output_fps")
                if (
                    type(frame_count) is not int or frame_count < 1
                    or type(output_fps) is not int or output_fps < 1
                ):
                    raise _job_error(
                        JobErrorKind.CORRUPT_ARTIFACT,
                        f"degradation result for Shot {request.record_id!r} must report positive "
                        "frame_count and output_fps",
                        job,
                    )
            try:
                bound_shot = store.load(
                    Shot, request.record_id, episode_id=shot.episode_id,
                    version=request.record_version,
                )
            except RecordNotFound as exc:
                raise _job_error(JobErrorKind.INVALID_MANIFEST,
                                 "bound Shot content version no longer exists; restore its project history", job,
                                 cause=exc) from exc
            camera_binding = _camera_profile_binding(request, bound_shot, kind, job)
            existing = store.list_shot_outputs(shot.shot_id, episode_id=shot.episode_id)
            master_binding: dict[str, str] = {}
            if kind is ShotOutputKind.DEGRADED:
                body = _payload_body(request.payload)
                source_master_id = _payload_value(body, "master_output_id")
                if not isinstance(source_master_id, str) or not source_master_id:
                    master_relative = _payload_value(body, "master_relative")
                    if isinstance(master_relative, str) and master_relative:
                        matching_masters = [
                            row for row in existing
                            if row.record_version == request.record_version
                            and row.kind is ShotOutputKind.MASTER
                            and row.relative_path == master_relative
                        ]
                        if len(matching_masters) == 1:
                            source_master_id = matching_masters[0].output_id
                if isinstance(source_master_id, str) and source_master_id:
                    master_binding["source_master_output_id"] = source_master_id
            output = ShotOutput(
                output_id=uuid.uuid4().hex, episode_id=shot.episode_id, shot_id=shot.shot_id,
                record_version=request.record_version, kind=kind,
                relative_path=result.artifact_path, content_sha256=digest,
                render_settings=_render_settings(kind, result.value),
                **camera_binding, **master_binding, **provenance,
            )
            # Ledger tokens are contiguous and append-only, so row count is its head token.
            store.append_shot_output(output, expected_version=len(existing))
            result_warnings = getattr(result.value, "warnings", ())
            result_warning_details = getattr(result.value, "warning_details", ())
            reported_warnings = list(dict.fromkeys([
                *job.warnings,
                *(item for item in result_warnings if isinstance(item, str)),
            ]))
            report_fields = {
                "warnings": reported_warnings,
                "warning_details": [
                    item for item in result_warning_details if isinstance(item, dict)
                ],
                "geometry_checks": [
                    item for item in getattr(result.value, "geometry_checks", ())
                    if isinstance(item, dict)
                ],
                "placement_report": [
                    item for item in getattr(result.value, "placement_report", ())
                    if isinstance(item, dict)
                ],
                "figure_framing_checks": [
                    item for item in getattr(result.value, "figure_framing_checks", ())
                    if isinstance(item, dict)
                ],
                "animation_retime": (
                    dict(result.value.animation_retime)
                    if isinstance(getattr(result.value, "animation_retime", None), dict)
                    else None
                ),
                "partial_occlusion": [
                    item for item in getattr(result.value, "partial_occlusion", ())
                    if isinstance(item, dict)
                ],
            }
            render_identity: dict[str, object] = {}
            if request.kind in {AdapterKind.SCENE, AdapterKind.RENDER}:
                render_request = RenderRequest.model_validate(_payload_body(request.payload))
                structure = render_request.location_structure
                render_identity = {
                    "shot_id": render_request.shot_id,
                    "shot_version": render_request.shot_version,
                    "location_id": structure.location_id if structure is not None else None,
                    "location_version": structure.location_version if structure is not None else None,
                }
            if request.kind is AdapterKind.SCENE:
                job.result = {
                    "output_id": output.output_id,
                    "output_kind": kind.value,
                    "output_path": output.relative_path,
                    **render_identity,
                    **report_fields,
                }
            if request.kind is AdapterKind.RENDER:
                job.result = {
                    "output_id": output.output_id,
                    "output_kind": kind.value,
                    "output_path": output.relative_path,
                    "image_path": (
                        output.relative_path
                        if kind in {ShotOutputKind.PREVIEW, ShotOutputKind.STILL}
                        else None
                    ),
                    **render_identity,
                    "render_settings": output.render_settings,
                    **report_fields,
                }
            if shot.version == request.record_version:
                if kind is ShotOutputKind.SCENE and shot.status is ShotStatus.PLANNED:
                    shot, token = _transition_loaded_shot(
                        store, shot, token, ShotStatus.BLOCKING, job=job,
                    )
                elif kind is ShotOutputKind.SCENE and shot.status is ShotStatus.BLOCKING:
                    try:
                        check_transition(
                            shot.status, ShotStatus.BLOCKING,
                            TransitionContext(framing_status=shot.framing_status),
                        )
                    except TransitionError as exc:
                        raise _lifecycle_job_error(exc, job) from exc

                if kind is ShotOutputKind.DEGRADED and shot.status is ShotStatus.BUILDING:
                    from orchestrator.service.compose import (
                        degraded_matches_latest_master,
                        derive_postprofile_spec_for_shot,
                        postprofile_spec_sha256,
                        revoke_episode_cut_gate,
                    )

                    delivered = store.list_shot_outputs(
                        shot.shot_id,
                        episode_id=shot.episode_id,
                        record_version=shot.version,
                        kind=ShotOutputKind.DEGRADED,
                    )
                    if delivered:
                        matches_master, _latest_master = degraded_matches_latest_master(
                            store, shot, delivered[-1],
                        )
                        target = ShotStatus.REVIEW
                        if not matches_master:
                            target = ShotStatus.POST_STALE
                        else:
                            _camera, _profile, current_spec = derive_postprofile_spec_for_shot(
                                store, shot,
                            )
                            current_hash = postprofile_spec_sha256(current_spec)
                            if delivered[-1].postprofile_spec_sha256 != current_hash:
                                target = ShotStatus.POST_STALE
                        try:
                            check_transition(shot.status, target)
                        except TransitionError as exc:
                            raise _lifecycle_job_error(exc, job) from exc
                        updated = shot.model_copy(update={
                            "status": target,
                            **({"approval_review_id": None}
                               if target is ShotStatus.POST_STALE else {}),
                        })
                        if target is ShotStatus.POST_STALE:
                            revoke_episode_cut_gate(store, shot.episode_id)
                        store.update(updated, expected_version=token)
                elif kind is ShotOutputKind.MASTER:
                    from orchestrator.service.compose import invalidate_current_shot_for_new_master

                    try:
                        invalidate_current_shot_for_new_master(
                            store,
                            episode_id=shot.episode_id,
                            shot_id=shot.shot_id,
                            record_version=request.record_version,
                        )
                    except TransitionError as exc:
                        raise _lifecycle_job_error(exc, job) from exc

            if (
                request.kind is AdapterKind.SCENE
                and render_request.location_structure is not None
            ):
                # A same-version Location rebuild may finish before this accepted
                # scene. Its build completion could not see a scene receipt yet, so
                # run the existing structure cascade after appending this late output.
                from orchestrator.adapters.blender.scene import structure_is_current
                from orchestrator.service.compose import (
                    _structure_blend_path,
                    _structure_blend_sha256,
                    load_current_location_build,
                )
                from orchestrator.service.dependencies import stale_scenes_for_location_structure

                pinned_structure = render_request.location_structure
                try:
                    current_location = store.load(Location, pinned_structure.location_id)
                except RecordNotFound:
                    current_location = None
                if current_location is not None and current_location.version == pinned_structure.location_version:
                    try:
                        current_build = load_current_location_build(store, current_location)
                    except JobError as exc:
                        if exc.kind is not JobErrorKind.INVALID_MANIFEST:
                            raise
                    else:
                        if not structure_is_current(
                            pinned_structure.model_dump(),
                            location_id=current_location.location_id,
                            location_version=current_location.version,
                            sha256=_structure_blend_sha256(current_build),
                        ):
                            stale_scenes_for_location_structure(
                                store,
                                location_id=current_location.location_id,
                                location_version=current_location.version,
                                build_run_id=current_build.run_id,
                                structure_blend_path=_structure_blend_path(current_build),
                                structure_sha256=_structure_blend_sha256(current_build),
                            )

    def _is_cancelled(self, key: tuple[str, str]) -> bool:
        with self._condition:
            return key in self._cancelled


def _take_persistence(kind: AdapterKind) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """The (success, terminal) persistence pair of a take-producing kind."""
    if kind is AdapterKind.GENERATE_AUDIO:
        from orchestrator.service.stable_audio import (
            persist_stable_audio_success,
            persist_stable_audio_terminal,
        )
        return persist_stable_audio_success, persist_stable_audio_terminal
    if kind is AdapterKind.AUDIO_POST:
        from orchestrator.service.audiopost import persist_audio_post_success, persist_audio_post_terminal
        return persist_audio_post_success, persist_audio_post_terminal
    if kind is AdapterKind.PERFORMANCE_EDIT:
        from orchestrator.service.perfedit import (
            persist_performance_edit_success,
            persist_performance_edit_terminal,
        )
        return persist_performance_edit_success, persist_performance_edit_terminal
    from orchestrator.service.tts import persist_tts_success, persist_tts_terminal
    return persist_tts_success, persist_tts_terminal


def _kind_queue(factory: Callable[[str], JobQueue], project_id: str,
                kind: AdapterKind) -> JobQueue:
    specialized = getattr(factory, "for_kind", None)
    return specialized(project_id, kind) if callable(specialized) else factory(project_id)


def _job_run_id(request: AdapterRequest) -> str:
    """The run the job records: the request's own run_id wherever the adapter checks it.

    ComfyAdapter.generate refuses a job whose run_id differs from its ImageRequest's, so a
    still-image job must carry the request's run_id -- whether the API composed an
    ImageRequest from a pinned profile or passed an explicit request dict through.
    """
    payload = request.payload
    if request.kind is AdapterKind.LOCATION_BUILD and isinstance(payload, dict):
        run_id = payload.get("run_id")
        if isinstance(run_id, str) and run_id.strip():
            return run_id
    if request.kind in _PROP_KINDS:
        prop_request = _payload_body(payload)
        if request.kind is AdapterKind.PROP_REFERENCE:
            image_request = getattr(prop_request, "image_request", None)
            run_id = getattr(image_request, "run_id", None)
        elif request.kind is AdapterKind.PROP_TURNTABLE:
            run_id = getattr(prop_request, "turntable_run_id", None)
        else:
            run_id = getattr(prop_request, "run_id", None)
        if isinstance(run_id, str) and run_id.strip():
            return run_id
    if isinstance(payload, (RenderRequest, DegradeRequest, ImageRequest)):
        return payload.run_id
    if request.kind in _SIDECAR_KINDS and isinstance(payload, dict):
        return payload["request"].run_id
    if request.kind in _AUDIO_REVIEW_KINDS and isinstance(payload, dict):
        return payload["audio_review_id"]
    if request.kind in {AdapterKind.GENERATE, AdapterKind.GENERATE_AUDIO}:
        run_id = _payload_value(_payload_body(payload), "run_id")
        if isinstance(run_id, str) and run_id.strip():
            return run_id
    return uuid.uuid4().hex


def location_owner_episode_id(store: ProjectStore, location: Location) -> str | None:
    """Resolve a Script-owned Location's Episode from its stored ownership pair."""
    if location.owner_script_id is None and location.owner_episode_id is None:
        return None
    if location.owner_script_id is None or location.owner_episode_id is None:
        raise ValueError(
            f"Location {location.location_id!r} has an incomplete Script/Episode ownership pair"
        )
    try:
        script = store.load(
            Script, location.owner_script_id, episode_id=location.owner_episode_id,
        )
    except RecordNotFound as exc:
        raise ValueError(
            f"Location {location.location_id!r} owner pair "
            f"({location.owner_script_id!r}, {location.owner_episode_id!r}) "
            "does not resolve to a stored Script"
        ) from exc
    if script.script_id != location.owner_script_id or script.episode_id != location.owner_episode_id:
        raise ValueError(
            f"Location {location.location_id!r} owner pair does not match its stored Script"
        )
    return location.owner_episode_id


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_location_build_report(
    store: ProjectStore,
    *,
    location_id: str,
    run_id: str,
    detail: Literal["summary", "objects"] = "summary",
    include_logs: bool = False,
    objects_offset: int = 0,
    objects_limit: int = 50,
) -> dict[str, Any]:
    """Return a verified Location build report and its preview image envelope."""
    if detail not in {"summary", "objects"}:
        raise ValueError("detail must be 'summary' or 'objects'")
    if type(include_logs) is not bool:
        raise ValueError("include_logs must be a boolean")
    if objects_offset < 0:
        raise ValueError("objects_offset must be non-negative")
    if objects_limit < 1 or objects_limit > 200:
        raise ValueError("objects_limit must be in [1, 200]")

    def raise_for_job_record() -> None:
        job_record = next((
            record for record in read_job_records(store._root, discover_job_ids(store._root))
            if record.get("type") == AdapterKind.LOCATION_BUILD.value
            and record.get("target_id") == location_id
            and record.get("run_id") == run_id
        ), None)
        if job_record is None:
            return
        state = job_record.get("state")
        job_id = job_record.get("job_id")
        if state in {"queued", "running"}:
            raise ResultNotFinished(
                f"Location build {run_id!r} is still {state} in job {job_id!r}; "
                "call wait_for_job and try again when it has finished",
                job_id=job_id,
                run_id=run_id,
                state=state,
                remediation="Call wait_for_job and try again when the build has finished.",
            )
        if state == "failed":
            error_kind = job_record.get("error_kind")
            try:
                kind = JobErrorKind(error_kind) if isinstance(error_kind, str) else JobErrorKind.INTERNAL
            except ValueError:
                kind = JobErrorKind.INTERNAL
            error_message = job_record.get("error_message")
            detail = f": {error_message}" if isinstance(error_message, str) and error_message else ""
            raise JobError(
                kind,
                f"Location build {run_id!r} failed in job {job_id!r}{detail}",
                job_id=job_id,
                run_id=run_id,
            ) from None
        if state in {"cancelled", "stale"}:
            raise JobError(
                JobErrorKind.CANCELLED,
                f"Location build {run_id!r} has no report because job {job_id!r} is {state}",
                job_id=job_id,
                run_id=run_id,
            ) from None
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build {run_id!r} has no report although job {job_id!r} has state {state!r}; "
            "check report_jobs for the terminal error",
            job_id=job_id,
            run_id=run_id,
        ) from None

    try:
        generation = store.load(GenerationRun, run_id)
    except RecordNotFound:
        raise_for_job_record()
        raise RecordNotFound(f"Location build run {run_id!r} does not exist") from None
    if generation.target_kind != "location" or generation.target_id != location_id:
        raise RecordNotFound(
            f"Location build run {run_id!r} does not belong to Location {location_id!r}"
        )
    if generation.status in {"pending", "running"}:
        raise_for_job_record()
    if not generation.output_hashes:
        if generation.status not in {"pending", "running", "completed"}:
            raise_for_job_record()
        if generation.status in {"pending", "running"}:
            raise ResultNotFinished(
                f"build {run_id} is still {generation.status}; call wait_for_job and try again when it has finished",
                run_id=run_id,
                state=generation.status,
                remediation="Call wait_for_job and try again when the build has finished.",
            )
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build run {run_id!r} has no output hash receipt",
            run_id=run_id,
        )
    root = store._root
    settings = generation.settings
    report_path = settings.get("report_path")
    legacy_build_path = settings.get("original_report_path")
    cleanup_report_path = settings.get("cleanup_report_path")
    if "original_report_path" in settings:
        if isinstance(legacy_build_path, str):
            if cleanup_report_path is None and report_path != legacy_build_path:
                # Rounds 10–11 used report_path for the current cleanup report. Recover
                # that role explicitly when reading an existing receipt.
                cleanup_report_path = report_path
            report_path = legacy_build_path
        else:
            report_path = None
    elif "report_path" not in settings:
        report_path = f"generations/{run_id}/report.json"
    cleanup_prefix = f"generations/{run_id}/cleanup-reports/".casefold()

    def is_cleanup_report_path(path: str) -> bool:
        normalized = path.replace("\\", "/")
        return (
            normalized.casefold().startswith(cleanup_prefix)
            or (isinstance(cleanup_report_path, str) and path == cleanup_report_path)
        )

    mismatched_paths = set(generation.output_paths) ^ set(generation.output_hashes)
    if any(not is_cleanup_report_path(path) for path in mismatched_paths):
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build run {run_id!r} does not hash every declared output",
            run_id=run_id,
        )
    if (
        not isinstance(report_path, str)
        or report_path not in generation.output_hashes
        or report_path not in generation.output_paths
    ):
        if generation.status != "completed":
            raise_for_job_record()
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build run {run_id!r} does not declare its build report",
            run_id=run_id,
        )
    # Cleanup reports are advisory and can be replaced while a reader is using an
    # older receipt. Keep their availability out of the strict artifact checks.
    for relative, expected in generation.output_hashes.items():
        normalized_relative = relative.replace("\\", "/")
        if relative != report_path and (
            normalized_relative.casefold().startswith(cleanup_prefix)
            or (
                isinstance(cleanup_report_path, str)
                and relative == cleanup_report_path
            )
        ):
            continue
        try:
            artifact = root.resolve(relative)
        except Exception as exc:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"Location build output path is invalid: {relative}",
                run_id=run_id,
                cause=exc,
            ) from exc
        if not artifact.is_file() or _sha256_file(artifact) != expected:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"Location build output failed hash verification: {relative}",
                run_id=run_id,
            )
    try:
        report = json.loads(root.read_text(report_path, encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build report is unreadable: {type(exc).__name__}: {exc}",
            run_id=run_id,
            cause=exc,
        ) from exc
    if not isinstance(report, dict):
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build report for run {run_id!r} is not a JSON object",
            run_id=run_id,
        )
    if cleanup_report_path is not None:
        def read_cleanup_report(
            receipt: GenerationRun,
            candidate_path: object,
        ) -> tuple[dict[str, Any] | None, str | None]:
            if (
                not isinstance(candidate_path, str)
                or candidate_path == report_path
                or candidate_path not in receipt.output_paths
            ):
                return None, "cleanup report is not declared by the receipt"
            expected_hash = receipt.output_hashes.get(candidate_path)
            if not isinstance(expected_hash, str):
                return None, "cleanup report has no output hash receipt"
            try:
                artifact_bytes = root.read_bytes(candidate_path)
                actual_hash = hashlib.sha256(artifact_bytes).hexdigest()
                if actual_hash != expected_hash:
                    return None, "cleanup report no longer matches its output receipt"
                cleanup_report = json.loads(artifact_bytes.decode("utf-8"))
            except Exception as exc:  # noqa: BLE001 - cleanup diagnostics are advisory.
                return None, f"{type(exc).__name__}: {exc}"
            if not isinstance(cleanup_report, dict):
                return None, "cleanup report is not a JSON object"
            return {
                "path": candidate_path,
                "sha256": expected_hash,
                "available": True,
                **{
                    key: value for key, value in cleanup_report.items()
                    if key.startswith("staging_cleanup_")
                },
            }, None

        cleanup_info, cleanup_unavailable_reason = read_cleanup_report(
            generation, cleanup_report_path,
        )
        if cleanup_info is None:
            # The receipt may have advanced after this request loaded it. Re-read once
            # to use the current cleanup report if one is available.
            try:
                current_generation = store.load(GenerationRun, run_id)
            except Exception as exc:  # noqa: BLE001 - report cleanup is optional.
                current_generation = None
                cleanup_unavailable_reason = f"{type(exc).__name__}: {exc}"
            if (
                current_generation is not None
                and current_generation.target_kind == "location"
                and current_generation.target_id == location_id
                and current_generation.run_id == run_id
            ):
                current_settings = current_generation.settings
                current_cleanup_path = current_settings.get("cleanup_report_path")
                if "original_report_path" in current_settings:
                    current_build_path = current_settings.get("original_report_path")
                    current_report_path = current_settings.get("report_path")
                    if isinstance(current_build_path, str):
                        if current_cleanup_path is None and current_report_path != current_build_path:
                            current_cleanup_path = current_report_path
                cleanup_info, cleanup_unavailable_reason = read_cleanup_report(
                    current_generation, current_cleanup_path,
                )
            else:
                cleanup_info = None
        if cleanup_info is None:
            report["cleanup_report"] = {
                "available": False,
                "diagnostics_available": False,
                "reason": cleanup_unavailable_reason or "cleanup report is unavailable",
            }
            report["staging_cleanup_diagnostics_available"] = False
        else:
            cleanup_diagnostics = {
                key: value for key, value in cleanup_info.items()
                if key.startswith("staging_cleanup_")
            }
            report["cleanup_report"] = cleanup_info | {"diagnostics_available": True}
            report["staging_cleanup_diagnostics_available"] = True
            # Preserve the original flat diagnostics fields for existing API clients.
            report.update(cleanup_diagnostics)
    if generation.log_path is not None and include_logs:
        if generation.log_path not in generation.output_hashes:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"Location build log {generation.log_path!r} has no output hash receipt",
                run_id=run_id,
            )
        log_bytes = root.read_bytes(generation.log_path)
        if len(log_bytes) > 512 * 1024:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"Location build log {generation.log_path!r} exceeds the 512 KiB report limit",
                run_id=run_id,
            )
        report["log_path"] = generation.log_path
        report["log_text"] = log_bytes.decode("utf-8", "replace")
    # The report JSON also stores short stdout/stderr tails. Keep one log source
    # only, and make it opt-in so image-bearing responses stay compact.
    for duplicate_log_key in (
        "stdout_tail", "stderr_tail", "stdout", "stderr",
        "author_stdout_tail", "author_stderr_tail",
        "inspection_stdout_tail", "inspection_stderr_tail",
    ):
        report.pop(duplicate_log_key, None)
    images: list[dict[str, str]] = []
    mime_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    preview_warnings: list[str] = []
    preview_notes: list[str] = []
    preview_statistics: list[dict[str, Any]] = []
    preview_records = report.get("previews")
    if not isinstance(preview_records, list):
        preview_records = []
    for preview_path in generation.output_paths:
        mime_type = mime_types.get(Path(preview_path).suffix.lower())
        if mime_type is None:
            continue
        try:
            luma = _preview_luma_stats(root.resolve(preview_path))
        except Exception as exc:  # noqa: BLE001 - luminance check is advisory; report must still load.
            note = (
                f"Could not analyse preview {Path(preview_path).name!r} for luminance "
                f"({type(exc).__name__})."
            )
            preview_notes.append(note)
            preview_statistics.append({
                "name": Path(preview_path).name,
                "path": preview_path,
                "analysis_error": type(exc).__name__,
            })
            for preview_record in preview_records:
                if isinstance(preview_record, dict) and preview_record.get("path") == preview_path:
                    record_notes = preview_record.get("notes")
                    if not isinstance(record_notes, list):
                        record_notes = []
                    preview_record["notes"] = [*record_notes, note]
                    break
            continue
        stats = {
            "name": Path(preview_path).name,
            "view": next((
                str(item.get("name")) for item in preview_records
                if isinstance(item, dict)
                and Path(str(item.get("path", ""))).name == Path(preview_path).name
                and item.get("name")
            ), Path(preview_path).stem),
            "path": preview_path,
            "mean_luma_0_255": round(luma["mean"], 2),
            "median_luma_0_255": round(luma["median"], 2),
            "near_black_fraction": round(luma["near_black_fraction"], 4),
            "near_black_threshold_0_255": _LOCATION_PREVIEW_NEAR_BLACK_LUMA,
            "near_black_fraction_threshold": _LOCATION_PREVIEW_NEAR_BLACK_FRACTION,
        }
        preview_statistics.append(stats)
        underexposed = (
            luma["median"] <= _LOCATION_PREVIEW_NEAR_BLACK_LUMA
            or luma["near_black_fraction"] >= _LOCATION_PREVIEW_NEAR_BLACK_FRACTION
        )
        if underexposed:
            light_details = [
                light for light in report.get("lights", [])
                if isinstance(light, dict)
            ] if isinstance(report.get("lights"), list) else []
            if light_details:
                descriptions = []
                for light in light_details:
                    name = str(light.get("name") or "unnamed light")
                    kind = str(light.get("type") or "unknown type")
                    energy = light.get("energy")
                    unit = "W/m²" if kind.upper() == "SUN" else "W"
                    strength = f"{energy:g} {unit}" if isinstance(energy, (int, float)) else "strength unknown"
                    descriptions.append(f"{name} ({kind}, {strength})")
                lighting_note = (
                    "lights exist but the view is underexposed; recorded lights: "
                    + ", ".join(descriptions)
                    + ". Check aim, occlusion, light strength, world/probe contribution, and exposure."
                )
            else:
                lighting_note = (
                    "the view is underexposed and no scene light objects were recorded; "
                    "check world lighting through a light probe or add a light source."
                )
            warning = (
                f"Preview {Path(preview_path).name!r} is underexposed: median Rec. 709 luma "
                f"{luma['median']:.1f}/255, near-black pixels "
                f"{luma['near_black_fraction']:.0%}; {lighting_note}"
            )
            preview_warnings.append(warning)
            for preview_record in preview_records:
                if isinstance(preview_record, dict) and preview_record.get("path") == preview_path:
                    record_warnings = preview_record.get("warnings")
                    if not isinstance(record_warnings, list):
                        record_warnings = []
                    preview_record["warnings"] = [*record_warnings, warning]
                    preview_record["mean_luma_0_255"] = round(luma["mean"], 2)
                    preview_record["median_luma_0_255"] = round(luma["median"], 2)
                    preview_record["near_black_fraction"] = round(luma["near_black_fraction"], 4)
                    break
    if preview_warnings:
        existing_warnings = report.get("warnings")
        if not isinstance(existing_warnings, list):
            existing_warnings = []
        report["warnings"] = [*existing_warnings, *preview_warnings]
    if preview_notes:
        existing_notes = report.get("notes")
        if not isinstance(existing_notes, list):
            existing_notes = []
        report["notes"] = [*existing_notes, *preview_notes]
    for relative in generation.output_paths:
        mime_type = mime_types.get(Path(relative).suffix.lower())
        if mime_type is None:
            continue
        images.append({
            "name": Path(relative).name,
            "mime_type": mime_type,
            "data_base64": base64.b64encode(root.read_bytes(relative)).decode("ascii"),
        })
    image_path_by_name = {
        Path(relative).name: relative.replace("\\", "/")
        for relative in generation.output_paths
        if Path(relative).suffix.lower() in mime_types
    }
    image_refs = [
        {
            "name": row["name"],
            "path": image_path_by_name.get(row["name"], row["name"]),
            "mime_type": row["mime_type"],
        }
        for row in images
    ]
    report["images"] = images
    raw_objects = report.get("objects") if isinstance(report.get("objects"), list) else []
    raw_lights = report.get("lights") if isinstance(report.get("lights"), list) else []
    raw_materials = report.get("materials") if isinstance(report.get("materials"), list) else []
    counts = {
        "objects": len(raw_objects),
        "lights": len(raw_lights),
        "materials": len(raw_materials),
        "previews": len(preview_records),
        "warnings": len(report.get("warnings") or []) if isinstance(report.get("warnings"), list) else 0,
        "rejections": len(report.get("rejections") or []) if isinstance(report.get("rejections"), list) else 0,
    }
    report["detail"] = detail
    if detail == "summary":
        report.pop("objects", None)
        report.pop("lights", None)
        report.pop("materials", None)
    else:
        page = raw_objects[objects_offset : objects_offset + objects_limit]
        report["objects"] = page
        report["objects_pagination"] = {
            "offset": objects_offset,
            "limit": objects_limit,
            "total": len(raw_objects),
            "returned": len(page),
            "has_more": objects_offset + len(page) < len(raw_objects),
        }
    # Put the compact, actionable response before verbose build metadata and image
    # payloads. MCP clients display this JSON alongside each image.
    summary = {
        "status": "succeeded" if report.get("success") else "failed",
        "success": bool(report.get("success")),
        "warnings": report.get("warnings", []),
        "errors": report.get("errors", []),
        "preview_statistics": preview_statistics,
        "image_refs": image_refs,
        "counts": counts,
        "overall_bounds": report.get("overall_bounds"),
        "content_bounds": report.get("content_bounds"),
        "interior_regions": report.get("interior_regions", []),
        "interior_regions_sha256": report.get("interior_regions_sha256"),
    }
    # Keep the existing per-preview metadata after the compact summary; the
    # summary already carries the normalized per-view statistics and image refs.
    summary_keys = set(summary)
    details = {key: value for key, value in report.items() if key not in summary_keys}
    return summary | details


def _preview_luma_stats(path: Path) -> dict[str, float]:
    """Return mean, median, and near-black fraction for normalized 8-bit luma."""
    from PIL import Image, ImageStat

    with Image.open(path) as preview_image:
        mode = preview_image.mode
        if mode in {"I;16", "I;16L", "I;16B", "I;16N"}:
            preview_image = (
                preview_image.convert("I")
                .point(lambda value: value * (255.0 / 65535.0))
                .convert("L")
            )
        elif mode == "I":
            low, high = preview_image.getextrema()
            if low < 0:
                span = max(float(high) - float(low), 1.0)
                preview_image = preview_image.point(
                    lambda value: (value - low) * (255.0 / span)
                ).convert("L")
            else:
                scale_max = 65535.0 if high <= 65535 else float(high)
                preview_image = preview_image.point(
                    lambda value: value * (255.0 / scale_max)
                ).convert("L")
        elif mode == "F":
            low, high = preview_image.getextrema()
            if low >= 0.0 and high <= 1.0:
                preview_image = preview_image.point(lambda value: value * 255.0).convert("L")
            elif high > 255.0:
                offset = min(float(low), 0.0)
                span = max(float(high) - offset, 1.0)
                preview_image = preview_image.point(
                    lambda value: (value - offset) * (255.0 / span)
                ).convert("L")
            else:
                preview_image = preview_image.convert("L")

        has_alpha = preview_image.mode in {"RGBA", "LA", "PA", "RGBa", "La"} or bool(
            getattr(preview_image, "has_transparency_data", False)
        )
        if has_alpha:
            rgba = preview_image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            rgb_image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            rgb_image = preview_image.convert("RGB")
        mean_red, mean_green, mean_blue = ImageStat.Stat(rgb_image).mean
        mean = 0.2126 * mean_red + 0.7152 * mean_green + 0.0722 * mean_blue
        histogram = [0] * 256
        pixel_bytes = rgb_image.tobytes()
        for offset in range(0, len(pixel_bytes), 3):
            red, green, blue = pixel_bytes[offset:offset + 3]
            level = int(round(0.2126 * red + 0.7152 * green + 0.0722 * blue))
            histogram[level] += 1
    pixel_count = sum(histogram)
    if pixel_count <= 0:
        raise ValueError("preview contains no pixels")
    median_index = pixel_count // 2
    cumulative = 0
    median = 0
    for level, count in enumerate(histogram):
        cumulative += count
        if cumulative > median_index:
            median = level
            break
    near_black_count = sum(histogram[: int(_LOCATION_PREVIEW_NEAR_BLACK_LUMA) + 1])
    return {
        "mean": mean,
        "median": float(median),
        "near_black_fraction": near_black_count / pixel_count,
    }


def _preview_mean_luma(path: Path) -> float:
    """Compatibility helper returning mean 8-bit Rec. 709 luma (0-255)."""
    return _preview_luma_stats(path)["mean"]


def _payload_body(payload: Any) -> Any:
    return payload.get("request", payload) if isinstance(payload, dict) else payload


def _payload_value(payload: Any, name: str) -> Any:
    return payload.get(name) if isinstance(payload, dict) else getattr(payload, name, None)


def _warn_ineffective_focus(request: AdapterRequest, job: Job) -> None:
    """A Shot focus distance does nothing while the camera has no depth of field."""
    body = _payload_body(request.payload)
    focus = _payload_value(body, "focus_distance_m")
    profile = _payload_value(body, "camera_profile")
    if focus is None or profile is None or _payload_value(profile, "depth_of_field") is not None:
        return
    message = (
        f"Shot focus_distance_m={focus} has no visible effect: the camera profile has no "
        "depth_of_field, so everything renders in focus."
    )
    if message not in job.warnings:
        job.warnings.append(message)


def _camera_profile_binding(
    request: AdapterRequest,
    shot: Shot,
    kind: ShotOutputKind,
    job: Job,
) -> dict[str, str | int]:
    if kind not in {
        ShotOutputKind.SCENE, ShotOutputKind.MASTER, ShotOutputKind.PREVIEW,
        ShotOutputKind.STILL,
    }:
        return {}
    payload = _payload_body(request.payload)
    profile = _payload_value(payload, "camera_profile")
    profile_id = _payload_value(profile, "camera_id") if profile is not None else None
    profile_version = _payload_value(profile, "version") if profile is not None else None
    if profile_id is None and profile_version is None:
        return {}
    if profile_id != shot.camera_profile:
        raise _job_error(
            JobErrorKind.INVALID_MANIFEST,
            f"render request uses CameraProfile {profile_id!r}, but Shot "
            f"{shot.shot_id!r} references {shot.camera_profile!r}",
            job,
        )
    if type(profile_version) is not int or profile_version < 1:
        raise _job_error(
            JobErrorKind.INVALID_MANIFEST,
            f"render request for Shot {shot.shot_id!r} has no valid CameraProfile version",
            job,
        )
    return {
        "camera_profile_id": shot.camera_profile,
        "camera_profile_version": shot.camera_profile_version or profile_version,
    }


def _begin_shot_work(store: ProjectStore, request: AdapterRequest, job: Job) -> None:
    """Advance a current Shot into the state required by the submitted stage."""
    if request.kind in _EPISODE_KINDS:
        return
    with store.command():
        if request.kind is AdapterKind.DEGRADE:
            from orchestrator.service.dependencies import _pending_error

            _pending_error(store)
        try:
            shot, token = store.load_with_version(
                Shot, request.record_id, episode_id=request.episode_id,
            )
        except RecordNotFound as exc:
            raise _job_error(
                JobErrorKind.INVALID_MANIFEST,
                "bound Shot disappeared before its job started",
                job,
                cause=exc,
            ) from exc
        if shot.version != request.record_version:
            # Historical jobs retain their own outputs but cannot drive today's lifecycle.
            return
        if shot.status is ShotStatus.STALE and request.kind in {AdapterKind.SCENE, AdapterKind.RENDER}:
            # An upstream Location/profile revision can stale the current Shot while
            # this version-bound render is queued. Preserve that state and let the
            # accepted request finish against its pinned artifacts.
            return

        if request.kind is AdapterKind.RENDER:
            mode = _payload_value(_payload_body(request.payload), "mode") or "master"
            if mode == "preview":
                if shot.status is not ShotStatus.BLOCKING:
                    raise _job_error(
                        JobErrorKind.INVALID_MANIFEST,
                        f"FR-29 framing preview requires Shot status 'blocking'; "
                        f"found {shot.status.value}",
                        job,
                    )
                return
            if mode == "still":
                if shot.status not in {
                    ShotStatus.BLOCKING, ShotStatus.BUILDING, ShotStatus.REVIEW,
                    ShotStatus.APPROVED, ShotStatus.POST_STALE, ShotStatus.REJECTED,
                    ShotStatus.FAILED,
                }:
                    raise _job_error(
                        JobErrorKind.INVALID_MANIFEST,
                        f"render_still requires a built current Shot; found status {shot.status.value}",
                        job,
                    )
                return

        if request.kind is AdapterKind.SCENE and shot.status is ShotStatus.DRAFT:
            if not math.isfinite(shot.duration_sec) or shot.duration_sec <= 0:
                raise _job_error(
                    JobErrorKind.INVALID_MANIFEST,
                    f"Shot {shot.shot_id!r} needs a finite positive duration before planning",
                    job,
                )
            try:
                camera_profile_for_render(store, shot)
            except RecordNotFound as exc:
                raise _job_error(
                    JobErrorKind.INVALID_MANIFEST,
                    f"Shot {shot.shot_id!r} cannot be planned because its CameraProfile "
                    f"{shot.camera_profile!r} cannot be resolved",
                    job,
                    cause=exc,
                ) from exc
            shot, token = _transition_loaded_shot(
                store, shot, token, ShotStatus.PLANNED, job=job,
            )

        if shot.status is ShotStatus.FAILED:
            shot, token = _transition_loaded_shot(
                store, shot, token, ShotStatus.BUILDING, job=job,
            )

        if request.kind is AdapterKind.SCENE:
            if shot.status is ShotStatus.BLOCKING:
                try:
                    check_transition(
                        shot.status, ShotStatus.BLOCKING,
                        TransitionContext(framing_status=shot.framing_status),
                    )
                except TransitionError as exc:
                    raise _lifecycle_job_error(exc, job) from exc
                return
            if shot.status in {ShotStatus.PLANNED, ShotStatus.BUILDING}:
                return
            try:
                check_transition(
                    shot.status, ShotStatus.PLANNED,
                    TransitionContext(framing_status=shot.framing_status),
                )
            except TransitionError as exc:
                raise _lifecycle_job_error(exc, job) from exc
        elif request.kind is AdapterKind.RENDER:
            if shot.status is ShotStatus.BUILDING:
                return
            _transition_loaded_shot(
                store,
                shot,
                token,
                ShotStatus.BUILDING,
                TransitionContext(framing_status=shot.framing_status),
                job,
            )
        elif request.kind is AdapterKind.DEGRADE:
            if shot.status is ShotStatus.POST_STALE:
                _transition_loaded_shot(
                    store, shot, token, ShotStatus.BUILDING, job=job,
                )
            elif shot.status is not ShotStatus.BUILDING:
                raise _job_error(
                    JobErrorKind.INVALID_MANIFEST,
                    "degrade_media requires Shot status 'building' or 'post_stale'; "
                    f"found {shot.status.value}",
                    job,
                )


def _transition_loaded_shot(
    store: ProjectStore,
    shot: Shot,
    token: int,
    target: ShotStatus,
    context: TransitionContext | None = None,
    job: Job | None = None,
) -> tuple[Shot, int]:
    try:
        check_transition(shot.status, target, context)
    except TransitionError as exc:
        raise _lifecycle_job_error(exc, job) from exc
    updated = shot.model_copy(update={"status": target})
    store.update(updated, expected_version=token)
    current, current_token = store.load_with_version(
        Shot, shot.shot_id, episode_id=shot.episode_id,
    )
    return current, current_token


def _lifecycle_job_error(
    exc: TransitionError,
    job: Job | None,
) -> JobError:
    return JobError(
        JobErrorKind.INVALID_MANIFEST,
        str(exc),
        job_id=job.job_id if job is not None else None,
        shot_id=job.shot_id if job is not None else None,
        run_id=job.run_id if job is not None else None,
        cause=exc,
    )


def _fail_shot_after_job_error(
    store: ProjectStore,
    request: AdapterRequest,
) -> BaseException | None:
    """Move only the bound current version from building to failed."""
    if request.kind in _EPISODE_KINDS or not _request_moves_shot_lifecycle(request):
        return None
    try:
        with store.command():
            try:
                shot, token = store.load_with_version(
                    Shot, request.record_id, episode_id=request.episode_id,
                )
            except RecordNotFound:
                return None
            if shot.version != request.record_version or shot.status is not ShotStatus.BUILDING:
                return None
            _transition_loaded_shot(store, shot, token, ShotStatus.FAILED)
    except CommandDeadlineExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - report the secondary failure on the originating job.
        return exc
    return None


def _artifact_path(kind: AdapterKind, value: Any, payload: Any = None) -> str:
    if isinstance(value, AdapterResult):
        return value.artifact_path
    if isinstance(value, str):
        return value
    if kind is AdapterKind.RENDER:
        render_request = _payload_body(payload) if payload is not None else None
        mode = _payload_value(render_request, "mode") if render_request is not None else None
        master = getattr(value, "master_path", None)
        if isinstance(master, str) and (mode == "master" or mode is None):
            return master
        if mode == "master":
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "master render result does not name an assembled master file")
        frames = getattr(value, "frame_paths", None)
        if frames:
            return frames[0]
        blend = getattr(value, "blend_path", None)
        if isinstance(blend, str):
            return blend
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "render result does not name an artifact")
    for name in {AdapterKind.SCENE: ("scene_path", "blend_path"), AdapterKind.RENDER: ("frame_paths", "blend_path"),
                 AdapterKind.GENERATE: ("image_paths",), AdapterKind.DEGRADE: ("output_path",)}[kind]:
        found = getattr(value, name, None)
        if isinstance(found, str):
            return found
        if found:
            return found[0]
    raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "adapter result does not name an artifact")


def _output_kind(kind: AdapterKind, payload: Any) -> ShotOutputKind:
    if kind is AdapterKind.SCENE:
        return ShotOutputKind.SCENE
    if kind is AdapterKind.RENDER:
        request = _payload_body(payload)
        mode = _payload_value(request, "mode")
        return {
            "preview": ShotOutputKind.PREVIEW,
            "still": ShotOutputKind.STILL,
        }.get(mode, ShotOutputKind.MASTER)
    if kind is AdapterKind.GENERATE:
        return ShotOutputKind.STILL
    return ShotOutputKind.DEGRADED


def _provenance(kind: ShotOutputKind, value: Any) -> dict[str, Any]:
    """Project only declared, kind-appropriate provenance from the adapter result."""
    if kind in {
        ShotOutputKind.SCENE, ShotOutputKind.PREVIEW, ShotOutputKind.MASTER, ShotOutputKind.STILL,
    }:
        fields = ("engine_id", "engine_build")
    elif kind is ShotOutputKind.DEGRADED:
        fields = (
            "profile_semver", "filter_graph_hash", "postprofile_spec_sha256",
            "pinned_binaries", "frame_count", "output_fps",
        )
    else:
        fields = ()

    sentinel = object()
    projected: dict[str, Any] = {}
    for name in fields:
        if isinstance(value, Mapping):
            candidate = value.get(name, sentinel)
        else:
            candidate = getattr(value, name, sentinel)
        if candidate is not sentinel:
            projected[name] = candidate
    return projected


def _render_settings(kind: ShotOutputKind, value: Any) -> dict[str, Any] | None:
    if kind not in {ShotOutputKind.MASTER, ShotOutputKind.PREVIEW, ShotOutputKind.STILL}:
        return None
    settings = _payload_value(value, "applied_settings")
    return dict(settings) if isinstance(settings, Mapping) else None


def postprofile_spec_from_camera(camera: CameraProfile, spec: PostProfileSpec) -> PostProfileSpec:
    """Apply the domain-tagged post-only CameraProfile values to a PostProfileSpec.

    The domain field tags are the authority; this mapping does not maintain a second
    post-only field list.
    """
    from orchestrator.service.compose import camera_postprofile_fields

    tagged = {
        name for name in CameraProfile.model_fields
        if field_invalidation(CameraProfile, name) is Invalidation.POST_ONLY
    }
    values: dict[str, Any] = camera_postprofile_fields(camera)

    stage_params: dict[str, dict[str, int | str]] = {}
    target_resolution = values.get("storage_resolution", spec.storage_resolution)
    if target_resolution != spec.storage_resolution or any(
        stage.filter == "scale"
        and (("w" in stage.params or "h" in stage.params)
             and (stage.params.get("w"), stage.params.get("h")) != target_resolution)
        for stage in spec.identity.stages
    ):
        width, height = target_resolution
        stage_params["scale"] = {"w": width, "h": height}
    target_fps = values.get("output_fps", spec.output_fps)
    if target_fps != spec.output_fps or any(
        stage.filter == "fps" and "fps" in stage.params
        and stage.params.get("fps") != target_fps
        for stage in spec.identity.stages
    ):
        stage_params["fps"] = {"fps": target_fps}
    target_sar = values.get("sample_aspect_ratio", spec.sample_aspect_ratio)
    if target_sar != spec.sample_aspect_ratio or any(
        stage.filter == "setsar" and "sar" in stage.params
        and stage.params.get("sar") != target_sar
        for stage in spec.identity.stages
    ):
        stage_params["setsar"] = {"sar": target_sar}

    # The marker is derived from CameraProfile, never persisted in a PostProfile. Strip
    # it first so deriving an already-derived spec is idempotent.
    stages = [
        stage.model_copy(update={"params": stage.params | stage_params[stage.filter]})
        if stage.filter in stage_params else stage
        for stage in spec.identity.stages
        if stage.filter != "camera_analog_artifacts"
    ]
    pinned_binaries = spec.identity.pinned_binaries
    overrides: list[dict[str, str | None]] = []

    def rank(stage: PostStage) -> int:
        if stage.filter == "setpts":
            return 4 if stage.params.get("from_schedule") == "clock" else 6
        if stage.filter == "select" and "pattern" in stage.params:
            return 1
        return {
            "scale": 0, "fps": 1, "select": 2, "loop": 3, "drawtext": 5,
            "colortemperature": 7, "colorchannelmixer": 8, "eq": 9,
            "gblur": 10, "noise": 11, "unsharp": 12,
            "camera_analog_artifacts": 13, "setsar": 14,
        }[stage.filter]

    def install(
        field: str,
        camera_stages: list[PostStage],
        matches: Callable[[PostStage], bool],
    ) -> None:
        indexes = [index for index, current in enumerate(stages) if matches(current)]
        if indexes:
            replaced = stages[indexes[0]].name
            for index in reversed(indexes):
                stages.pop(index)
            insert_at = indexes[0]
            stages[insert_at:insert_at] = camera_stages
            overrides.append({"field": field, "replaced_stage": replaced})
            return
        for camera_stage in camera_stages:
            insert_at = next(
                (index for index, current in enumerate(stages) if rank(current) > rank(camera_stage)),
                len(stages),
            )
            stages.insert(insert_at, camera_stage)

    if "decimation_pattern" in tagged and camera.decimation_pattern is not None:
        install(
            "decimation_pattern",
            [PostStage(name="camera_decimation_pattern", filter="select",
                       params={"pattern": camera.decimation_pattern})],
            lambda stage: stage.filter == "fps" or (
                stage.filter == "select" and "pattern" in stage.params
            ),
        )

    if "noise_model" in tagged and camera.noise_model.active:
        flags = "+".join(
            flag for enabled, flag in ((camera.noise_model.temporal, "t"),
                                       (camera.noise_model.uniform, "u")) if enabled
        )
        noise_params: dict[str, Any] = {
            "c0s": camera.noise_model.luma,
            "c1s": camera.noise_model.chroma,
            "c2s": camera.noise_model.chroma,
        }
        if flags:
            noise_params.update({"c0f": flags, "c1f": flags, "c2f": flags})
        install(
            "noise_model",
            [PostStage(name="camera_noise_model", filter="noise", params=noise_params,
                       seed_source="shot_degrade_seed")],
            lambda stage: stage.filter == "noise",
        )

    if "grade_white_balance" in tagged:
        grade = camera.grade_white_balance
        if grade.temperature_active:
            install(
                "grade_white_balance",
                [PostStage(name="camera_grade_white_balance_temperature",
                           filter="colortemperature",
                           params={"temperature": grade.temperature_k})],
                lambda stage: stage.filter == "colortemperature",
            )
        if grade.gains_active:
            gains = {
                "rr": 1.0 if grade.red_gain is None else grade.red_gain,
                "gg": 1.0 if grade.green_gain is None else grade.green_gain,
                "bb": 1.0 if grade.blue_gain is None else grade.blue_gain,
            }
            # FFmpeg 8.1.1 caps colorchannelmixer diagonal options at 2.0. Split
            # larger gains over two named stages so the CameraProfile range reaches 4.
            if max(gains.values()) > 2:
                factor = {key: math.sqrt(value) for key, value in gains.items()}
                mixer_stages = [
                    PostStage(name="camera_grade_white_balance", filter="colorchannelmixer",
                              params=factor),
                    PostStage(name="camera_grade_white_balance_gain_2", filter="colorchannelmixer",
                              params=factor),
                ]
            else:
                mixer_stages = [PostStage(name="camera_grade_white_balance",
                                          filter="colorchannelmixer", params=gains)]
            install(
                "grade_white_balance", mixer_stages,
                lambda stage: stage.filter == "colorchannelmixer",
            )
        if grade.eq_active:
            install(
                "grade_white_balance",
                [PostStage(name="camera_grade_white_balance_eq", filter="eq", params={
                    "brightness": 0 if grade.brightness is None else grade.brightness,
                    "contrast": 1 if grade.contrast is None else grade.contrast,
                    "saturation": 1 if grade.saturation is None else grade.saturation,
                })],
                lambda stage: stage.filter == "eq",
            )

    if "chroma_smearing" in tagged and camera.chroma_smearing > 0:
        install(
            "chroma_smearing",
            [PostStage(name="camera_chroma_smearing", filter="gblur", params={
                "sigma": camera.chroma_smearing / 2,
                "sigmaV": 0,
                "planes": 6,
            })],
            lambda stage: stage.filter == "gblur",
        )

    if "sharpening" in tagged and camera.sharpening > 0:
        install(
            "sharpening",
            [PostStage(name="camera_sharpening", filter="unsharp", params={
                "luma_msize_x": 5, "luma_msize_y": 5,
                "luma_amount": camera.sharpening,
            })],
            lambda stage: stage.filter == "unsharp",
        )

    camera_derived_stages: list[dict[str, str | None]] = []
    if "analog_artifacts" in tagged:
        analog = camera.analog_artifacts
        # Identity carries the effective pin. The controls describe tape effects alone.
        values["analog_artifacts"] = analog.model_copy(update={"ntsc_pipe_sha256": None})
        if analog.active:
            camera_pin = analog.ntsc_pipe_sha256
            if camera_pin is not None:
                profile_pin = pinned_binaries.get("ntsc-pipe")
                if profile_pin is None:
                    pinned_binaries = {**pinned_binaries, "ntsc-pipe": camera_pin}
                elif profile_pin != camera_pin:
                    raise ProfileValidationError(
                        f"CameraProfile {camera.camera_id!r} analog_artifacts.ntsc_pipe_sha256 "
                        f"{camera_pin!r} conflicts with PostProfile {spec.identity.name!r} "
                        f"pinned_binaries['ntsc-pipe'] {profile_pin!r}"
                    )
            install(
                "analog_artifacts",
                [PostStage(name="camera_analog_artifacts",
                           filter="camera_analog_artifacts")],
                lambda stage: stage.filter == "camera_analog_artifacts",
            )
            camera_derived_stages.append({
                "field": "analog_artifacts",
                "stage": "camera_analog_artifacts",
            })

    if "overlay_model" in tagged:
        overlay_model = camera.overlay_model
        if spec.overlay is None and any(
            getattr(overlay_model, name) is not None
            for name in ("camera_id_text", "clock_epoch", "clock_format", "fontsize", "x", "y", "placement")
        ):
            raise ProfileValidationError(
                "overlay_model requires an existing PostProfile clock overlay and drawtext stage"
            )
        if spec.overlay is not None:
            overlay_updates = {
                "camera_id": overlay_model.camera_id_text,
                "clock_epoch": overlay_model.clock_epoch,
                "clock_format": overlay_model.clock_format,
                "fontsize": overlay_model.fontsize,
                "x": overlay_model.x,
                "y": overlay_model.y,
                "placement": overlay_model.placement,
            }
            overlay_updates = {key: value for key, value in overlay_updates.items()
                               if value is not None}
            if overlay_updates:
                clock_stages = [
                    stage for stage in stages
                    if stage.filter == "drawtext" and stage.params.get("element", "clock") == "clock"
                ]
                if len(clock_stages) != 1:
                    raise ProfileValidationError(
                        "overlay_model requires exactly one existing PostProfile clock drawtext stage"
                    )
                overlay = spec.overlay.model_copy(update=overlay_updates)
                stage_updates = {
                    "camera_id": overlay.camera_id,
                    "clock_epoch": overlay.clock_epoch,
                    "fontsize": overlay.fontsize,
                    "x": overlay.x,
                    "y": overlay.y,
                    "clock_format": overlay.clock_format,
                }
                install(
                    "overlay_model",
                    [clock_stages[0].model_copy(update={
                        "name": "camera_overlay_model",
                        "params": {**clock_stages[0].params,
                                   **{key: value for key, value in stage_updates.items() if value is not None}},
                        "composite_stage": overlay.placement,
                    })],
                    lambda stage: stage.filter == "drawtext" and stage.params.get("element", "clock") == "clock",
                )
                values["overlay"] = overlay

    encode_updates: dict[str, Any] = {}
    if "codec" in tagged:
        encode_updates["codec"] = camera.codec
    if "bitrate_kbps" in tagged:
        encode_updates["bitrate_kbps"] = camera.bitrate_kbps
    if "block_artifacts" in tagged:
        encode_updates["block_artifacts"] = camera.block_artifacts
    encode = spec.encode.model_copy(update=encode_updates) if encode_updates else spec.encode
    values["encode"] = encode
    if stages != list(spec.identity.stages) or pinned_binaries != spec.identity.pinned_binaries:
        values["identity"] = spec.identity.model_copy(update={
            "stages": stages, "pinned_binaries": pinned_binaries,
        })
    provenance: dict[str, list[dict[str, str | None]]] = {"camera_overrides": overrides}
    if camera_derived_stages:
        provenance["camera_derived_stages"] = camera_derived_stages
    values["provenance"] = provenance
    return PostProfileSpec.model_validate(spec.model_dump(mode="python") | values)


def _job_error(kind: JobErrorKind, message: str, job: Job,
               cause: BaseException | None = None) -> JobError:
    return JobError(kind, message, job_id=job.job_id, shot_id=job.shot_id,
                    run_id=job.run_id, cause=cause)


def _persist_job(root: ProjectRoot, job: Job, error: JobError, settings: Settings) -> None:
    _apply_job_failure(job, error, settings)
    append_job(root, job)


def _apply_job_failure(job: Job, error: JobError, settings: Settings) -> None:
    # A cancellation is not a failure. This fallback path previously wrote "failed" for
    # every error kind, so a job cancelled before its adapter started reported "failed"
    # and overwrote the "cancelled" state cancel() had already persisted. FR-27 keeps the
    # two distinct precisely so an operator can tell "I stopped this" from "this broke",
    # and JobQueue's own terminal branch already makes the same distinction.
    job.state = "cancelled" if error.kind is JobErrorKind.CANCELLED else "failed"
    job.current_phase = job.state
    stamp_job_state(job, job.state)
    job.error_kind = error.kind.value
    job.admission_refused = error.admission
    details = failure_diagnostics(
        error,
        origin=error.origin or ("runner" if error.kind is JobErrorKind.INTERNAL else None),
        secrets=settings.diagnostic_secrets(),
    )
    for name, value in details.items():
        setattr(job, name, value)


def _write_recovery_request(root: ProjectRoot, job_id: str, request: AdapterRequest) -> None:
    """Persist the typed request needed by the job's ordinary terminal hooks."""
    root.make_dir(f"{JOB_DIRECTORY}/requests")
    relative = f"{JOB_DIRECTORY}/requests/{job_id}.json"
    record = {
        "schema_version": 1,
        "kind": request.kind.value,
        "payload": _recovery_json_value(request.payload),
        "record_id": request.record_id,
        "record_version": request.record_version,
        "episode_id": request.episode_id,
        "required_vram_gb": request.required_vram_gb,
        "required_ram_gb": request.required_ram_gb,
        "required_disk_gb": request.required_disk_gb,
        "binding": request.binding,
    }
    root.write_text(relative, json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _read_recovery_request(root: ProjectRoot, job_id: str) -> dict[str, Any]:
    relative = f"{JOB_DIRECTORY}/requests/{job_id}.json"
    record = json.loads(root.read_text(relative, encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("recovery request has an unsupported schema")
    return record


def _recovery_json_value(value: Any) -> Any:
    """Convert only known request values; never silently drop execution inputs."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, SimpleNamespace):
        return {key: _recovery_json_value(item) for key, item in vars(value).items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _recovery_json_value(getattr(value, item.name))
            for item in fields(value)
            if item.name != "cancel_check"
        }
    if isinstance(value, Mapping):
        return {
            str(key): _recovery_json_value(item)
            for key, item in value.items()
            if key != "cancel_check"
        }
    if isinstance(value, (list, tuple)):
        return [_recovery_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported recovery request value {type(value).__name__}")


def _restore_adapter_request(record: dict[str, Any]) -> AdapterRequest:
    """Rehydrate request models required by the existing per-kind terminal hooks."""
    kind = AdapterKind(record["kind"])
    payload = record["payload"]
    if kind not in _AUDIO_REVIEW_KINDS:
        body = payload.get("request", payload) if isinstance(payload, dict) else payload
        if isinstance(body, dict):
            restored_body = _restore_request_body(kind, body)
            if isinstance(payload, dict) and "request" in payload:
                payload = dict(payload)
                payload["request"] = restored_body
            else:
                payload = restored_body
    return AdapterRequest(
        kind=kind,
        payload=payload,
        record_id=record["record_id"],
        record_version=record["record_version"],
        episode_id=record.get("episode_id"),
        required_vram_gb=record["required_vram_gb"],
        required_ram_gb=record["required_ram_gb"],
        required_disk_gb=record["required_disk_gb"],
        binding=record["binding"],
    )


def _restore_request_body(kind: AdapterKind, body: dict[str, Any]) -> Any:
    if kind is AdapterKind.H3_CANDIDATE:
        from orchestrator.adapters.minimax_h3 import H3Request

        return H3Request.model_validate(body)
    if kind is AdapterKind.TTS_INDEXTTS2:
        from orchestrator.adapters.tts import IndexTts2Request

        return IndexTts2Request.model_validate(body)
    if kind is AdapterKind.GENERATE_AUDIO:
        from orchestrator.adapters.comfyui.audio_workflow import StableAudioRequest

        return StableAudioRequest.model_validate(body)
    if kind is AdapterKind.AUDIO_POST:
        from orchestrator.adapters.audiopost import AudioPostRequest

        return AudioPostRequest.model_validate(body)
    if kind is AdapterKind.PERFORMANCE_EDIT:
        from orchestrator.adapters.perfedit import PerformanceEditRequest

        return PerformanceEditRequest.model_validate(body)
    if kind is AdapterKind.PROP_REFERENCE:
        from orchestrator.adapters.comfyui.workflow import PropImageRequest
        from orchestrator.service.props import PropReferenceRequest

        return PropReferenceRequest(
            image_request=PropImageRequest.model_validate(body["image_request"]),
            subject=body["subject"],
            profile=body["profile"],
            expected_version=body.get("expected_version", 0),
        )
    if kind is AdapterKind.PROP_MESH:
        from orchestrator.adapters.comfyui.trellis_runner import TrellisMeshRequest

        return TrellisMeshRequest(**body)
    if kind is AdapterKind.PROP_TURNTABLE:
        from orchestrator.adapters.blender.turntable import TurntableRequest

        return TurntableRequest.model_validate(body)
    if kind is AdapterKind.SURFACE_MAPS:
        from orchestrator.adapters.matfuse.runner import MatFuseRequest

        return MatFuseRequest(**body)
    return body


def _validate_recovery_binding(job: Job, request: AdapterRequest) -> None:
    """Keep the persisted terminal hook fenced to the original job identity."""
    if job.type != request.kind.value:
        raise ValueError(
            f"recovery request kind {request.kind.value!r} does not match job type {job.type!r}"
        )
    if request.kind is AdapterKind.LOCATION_BUILD:
        if (request.binding != "location" or request.record_id != job.target_id
                or request.episode_id != job.episode_id or job.shot_id is not None):
            raise ValueError("Location build recovery request does not match the job's Location binding")
        expected_run_id = _job_run_id(request)
    elif request.kind in _PROP_KINDS:
        if (request.binding != "project" or request.record_id != job.target_id
                or request.record_version != 0 or request.episode_id is not None):
            raise ValueError("prop recovery request does not match the job's project binding")
        expected_run_id = _job_run_id(request)
    elif request.kind in _AUDIO_REVIEW_KINDS:
        review_id = request.payload.get("audio_review_id") if isinstance(request.payload, dict) else None
        if (review_id != request.record_id or review_id != job.run_id
                or request.episode_id != job.episode_id):
            raise ValueError("audio-review recovery request does not match the job binding")
        expected_run_id = review_id
    elif request.kind in _EPISODE_KINDS:
        if (request.record_id != job.episode_id or request.episode_id != job.episode_id
                or request.binding != "shot" or job.shot_id is not None):
            raise ValueError("Episode recovery request does not match the job's Episode binding")
        expected_run_id = None
    else:
        if (request.binding != "shot" or request.record_id != job.shot_id
                or request.episode_id != job.episode_id):
            raise ValueError("shot recovery request does not match the job's Shot binding")
        expected_run_id = _payload_value(_payload_body(request.payload), "run_id")
    if expected_run_id is not None and expected_run_id != job.run_id:
        raise ValueError("recovery request run_id does not match the job run_id")


def _recovery_applies_shot_failure(request: AdapterRequest) -> bool:
    return _request_moves_shot_lifecycle(request)


def _is_still_render_request(request: AdapterRequest) -> bool:
    if request.kind is not AdapterKind.RENDER:
        return False
    mode = _payload_value(_payload_body(request.payload), "mode")
    return (mode or "master") == "still"


def _request_moves_shot_lifecycle(request: AdapterRequest) -> bool:
    """Whether this request starts or fails work in its bound Shot lifecycle."""
    return (
        request.binding == "shot"
        and not _is_still_render_request(request)
        and _job_type_moves_shot_lifecycle(request.kind)
    )


def _job_type_moves_shot_lifecycle(job_type: AdapterKind | str) -> bool:
    """Whether a known job kind can drive Shot lifecycle transitions.

    Unknown historical types remain conservative so unreadable recovery requests retain
    their existing protection behavior.
    """
    try:
        kind = AdapterKind(job_type)
    except ValueError:
        return True
    return (
        kind not in _SIDECAR_KINDS
        and kind not in _EPISODE_KINDS
        and kind not in _AUDIO_REVIEW_KINDS
        and kind not in _PROP_KINDS
    )


def _other_jobs_protecting_shot(
    root: ProjectRoot,
    recovering_job: Job,
    request: AdapterRequest,
) -> list[dict[str, Any]]:
    """Find live or ambiguous work still bound to the same Shot version.

    The recovering job's per-job lock remains held by the caller. Other journals are
    read without taking their locks so two reconcilers cannot deadlock on crossed job
    locks; this scan is best-effort against a concurrent submission.
    """
    if request.binding != "shot" or request.episode_id is None:
        return []
    job_ids = discover_job_ids(root)
    if not job_ids:
        return []
    protected: list[dict[str, Any]] = []
    for record in read_job_records(root, job_ids):
        if record.get("job_id") == recovering_job.job_id:
            continue
        try:
            candidate = Job.model_validate(record)
        except Exception:  # noqa: BLE001 - malformed records cannot be active known bindings.
            continue
        if candidate.state not in {"queued", "running"}:
            continue
        candidate_type_may_move_lifecycle = _job_type_moves_shot_lifecycle(candidate.type)
        owner_state = process_identity_status(candidate.owner_pid, candidate.owner_create_time)
        if owner_state == "dead":
            continue

        candidate_episode = candidate.episode_id
        candidate_shot = candidate.shot_id
        candidate_version: int | None = None
        try:
            candidate_request = _restore_adapter_request(
                _read_recovery_request(root, candidate.job_id),
            )
        except Exception as exc:  # noqa: BLE001 - legacy or malformed request means version is unknown.
            if not candidate_type_may_move_lifecycle:
                continue
            if (candidate_episode, candidate_shot) != (request.episode_id, request.record_id):
                continue
            _LOGGER.warning(
                "protecting Shot %s/%s from recovery of %s because job %s's request "
                "could not be read: %s: %s",
                request.episode_id,
                request.record_id,
                recovering_job.job_id,
                candidate.job_id,
                type(exc).__name__,
                exc,
            )
        else:
            if not _request_moves_shot_lifecycle(candidate_request):
                continue
            if candidate_episode is None:
                candidate_episode = candidate_request.episode_id
            if candidate_shot is None:
                candidate_shot = candidate_request.record_id
            if (candidate_request.episode_id, candidate_request.record_id) == (
                candidate_episode,
                candidate_shot,
            ):
                candidate_version = candidate_request.record_version
            else:
                _LOGGER.warning(
                    "protecting Shot %s/%s from recovery of %s because job %s's saved "
                    "request conflicts with its journal binding; record_version is unknown",
                    request.episode_id,
                    request.record_id,
                    recovering_job.job_id,
                    candidate.job_id,
                )

        if (candidate_episode, candidate_shot) != (request.episode_id, request.record_id):
            continue
        if candidate_version is not None and candidate_version != request.record_version:
            continue
        protected.append({
            "job_id": candidate.job_id,
            "state": candidate.state,
            "owner_status": owner_state,
            "owner_pid": candidate.owner_pid,
            "owner_create_time": candidate.owner_create_time,
            "record_version": candidate_version,
        })
    return protected
