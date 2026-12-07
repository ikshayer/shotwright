"""Asynchronous adapter dispatch with append-only, version-bound outputs."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, StrEnum
from fractions import Fraction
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
    Job,
    PostStage,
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
    append_job,
    job_record_lock,
    read_job,
    read_job_records,
)
from orchestrator.jobs.lease import (
    ProcessLockBusy,
    current_process_identity,
    process_identity_status,
    reclaim_stale_gpu_lease,
)
from orchestrator.jobs.queue import JobQueue
from orchestrator.jobs.runtime_ownership import cleanup_orphan_runtimes
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind, failure_diagnostics
from orchestrator.platform.settings import Settings
from orchestrator.service.compose import camera_profile_for_render, compose_degrade_request
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict

_LOGGER = logging.getLogger(__name__)


class AdapterKind(StrEnum):
    SCENE = "scene"
    RENDER = "render"
    GENERATE = "generate"
    DEGRADE = "degrade"
    H3_CANDIDATE = "h3_candidate"
    TTS_PIPER = "tts_piper"
    TTS_INDEXTTS2 = "tts_indextts2"
    GENERATE_AUDIO = "generate_audio"
    AUDIO_POST = "audio_post"
    PERFORMANCE_EDIT = "performance_edit"
    ASSEMBLE = "cut_assembly"
    AUDIO_REVIEW = "qwen_audio_review"
    PROP_REFERENCE = "prop_reference"
    PROP_MESH = "prop_mesh"
    PROP_TURNTABLE = "prop_turntable"
    SURFACE_MAPS = "surface_maps"


#: Kinds that never take the GPU lease: they pass CPU admission and run outside the GPU lock.
_CPU_KINDS = frozenset({
    AdapterKind.SCENE, AdapterKind.DEGRADE, AdapterKind.TTS_PIPER, AdapterKind.AUDIO_POST,
    AdapterKind.PERFORMANCE_EDIT, AdapterKind.ASSEMBLE,
})
#: Kinds that run under the GPU lease, the budget ledger and the watchdog.
_GPU_KINDS = frozenset({
    AdapterKind.RENDER, AdapterKind.GENERATE, AdapterKind.H3_CANDIDATE,
    AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_REVIEW,
    AdapterKind.GENERATE_AUDIO,
    AdapterKind.PROP_REFERENCE, AdapterKind.PROP_MESH, AdapterKind.PROP_TURNTABLE,
    AdapterKind.SURFACE_MAPS,
})
#: Kinds whose output is a candidate/take beside the Shot: payload `{"request": ..., "expected_version": ...}`,
#: a `run_id` of their own, and no change to the Shot, its status or its ShotOutputs.
_SIDECAR_KINDS = frozenset({
    AdapterKind.H3_CANDIDATE, AdapterKind.TTS_PIPER, AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_POST,
    AdapterKind.PERFORMANCE_EDIT,
    AdapterKind.GENERATE_AUDIO,
})
#: Kinds whose success registers a take Asset, so a cancel must resolve to exactly one outcome.
_TAKE_KINDS = frozenset({
    AdapterKind.TTS_PIPER, AdapterKind.TTS_INDEXTTS2, AdapterKind.AUDIO_POST,
    AdapterKind.PERFORMANCE_EDIT,
    AdapterKind.GENERATE_AUDIO,
})
_PROP_KINDS = frozenset({
    AdapterKind.PROP_REFERENCE, AdapterKind.PROP_MESH, AdapterKind.PROP_TURNTABLE,
    AdapterKind.SURFACE_MAPS,
})
_PROP_ASSET_KINDS = frozenset({AdapterKind.PROP_REFERENCE, AdapterKind.SURFACE_MAPS})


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
    binding: Literal["shot", "project"] = "shot"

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

    def invoke(self, request: AdapterRequest, job: Job, *, queue: JobQueue) -> AdapterResult:
        payload = request.payload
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
            result = self.adapter.assemble_scene(model, job)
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
                deadline=time.monotonic() + self.settings.budget.per_shot_wall_clock_seconds,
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
                    append_job(root, job, lock_held=True)
                return True
            except ProcessLockBusy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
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
        forced: bool = False,
    ) -> dict[str, Any]:
        """Replay a job's saved terminal hook and append its failed snapshot.

        The caller holds this job's per-record process lock and has checked that the
        current runner is not tracking it.
        """
        root = project_store._root
        latest = read_job(root, job.job_id)
        if latest is None:
            raise RecordNotFound(f"job {job.job_id!r} does not exist")
        job = Job.model_validate(latest)
        if job.state in {"completed", "failed", "cancelled"}:
            return {"status": "terminal", "job": job, "receipts_replayed": False}

        if forced:
            message = (
                "job was force-recovered by the operator after the creator confirmed its "
                "owner had stopped; for a legacy job, that confirmation is the only evidence"
            )
        elif owner_status == "untracked_self":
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
        )
        recovery_failure: str | None = None
        shot_protectors: list[dict[str, Any]] = []
        receipts_replayed = False
        try:
            try:
                saved_request = _read_recovery_request(root, job.job_id)
            except FileNotFoundError:
                if not forced:
                    raise
                error.message += (
                    "; no saved recovery request exists, so no receipts could be replayed"
                )
                error.args = (error.message,)
            else:
                recovered_request = _restore_adapter_request(saved_request)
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
                )
                receipts_replayed = True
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
                    append_job(root, job, lock_held=True)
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
        append_job(root, job, lock_held=True)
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
            return
        with self._reconcile_lock:
            if project_id in self._reconciled_projects:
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
        jobs_path = root.resolve(JOB_DIRECTORY)
        if jobs_path.is_dir():
            job_ids = {path.stem for path in jobs_path.glob("*.json")}
            job_ids.update(path.stem for path in jobs_path.glob("*.jsonl"))
            snapshots = read_job_records(root, sorted(job_ids))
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
                                    "This legacy job has no complete owner identity. Only the "
                                    "creator's confirmation that its owner stopped permits "
                                    "force_recover_job; that confirmation is the only evidence."
                                )
                            else:
                                protected["recovery_hint"] = (
                                    "The recorded owner identity is ambiguous. Cancel through "
                                    "the owning process or wait; force_recover_job only accepts "
                                    "legacy jobs without a complete owner identity."
                                )
                        report["protected_jobs"].append(protected)
                        _LOGGER.warning("leaving job %s %s during reconciliation: %s",
                                        job.job_id, job.state, reason)
                        continue
                    outcome = self._recover_job_locked(
                        project_store,
                        job,
                        owner_status=recovery_owner_status,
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
        if request.binding not in {"shot", "project"}:
            raise ValueError("AdapterRequest.binding must be 'shot' or 'project'")
        if request.binding == "project" and request.kind not in _PROP_KINDS:
            raise ValueError("project binding is supported only for prop-generation jobs")
        if request.binding == "shot" and request.kind in _PROP_KINDS:
            raise ValueError("prop-generation jobs require binding='project'")
        store = self.store_for(project_id)
        self.ensure_project_reconciled(project_id, store=store)
        if request.kind is AdapterKind.DEGRADE:
            from orchestrator.service.dependencies import _pending_error

            with store.command():
                _pending_error(store)
        if request.kind is AdapterKind.ASSEMBLE:
            episode_id = request.episode_id or request.record_id
            if request.record_id != episode_id:
                raise ValueError("assembly record_id must match its episode_id")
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
        if request.kind is AdapterKind.AUDIO_REVIEW:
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
            degradation = compose_degrade_request(
                store,
                shot_id=request.record_id,
                episode_id=episode_id,
                run_id=uuid.uuid4().hex,
                ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
            )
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
                )
            elif request.kind is AdapterKind.AUDIO_REVIEW:
                payload = request.payload
                audio_review_id = payload["audio_review_id"]
                job = Job(
                    job_id=uuid.uuid4().hex, type=request.kind.value,
                    required_vram_gb=request.required_vram_gb,
                    required_ram_gb=request.required_ram_gb,
                    required_disk_gb=request.required_disk_gb,
                    shot_id=None, episode_id=request.episode_id,
                    run_id=audio_review_id,
                )
            elif request.kind is AdapterKind.ASSEMBLE:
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
                )
            job.owner_pid = self.owner_pid
            job.owner_create_time = self.owner_create_time
            # Admission refusal is part of submit's synchronous contract. The id is
            # not persisted or returned until preflight succeeds.
            queue = _kind_queue(self.queue_for, project_id, request.kind)
            preflight = queue.preflight_cpu if request.kind in _CPU_KINDS else queue.preflight
            preflight(job)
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
    ) -> Job:
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("cancel deadline must be finite")
        store = self.store_for(project_id)
        root = store._root
        key = (project_id, job_id)
        wait_for_adapter_stop = False
        recover_untracked_self = False
        journal_queued_cancel = False
        # Use the same lock the worker holds while it decides whether to publish
        # a completed result or process a cancellation.
        with self._condition:
            while key in self._submitting:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    # Preserve cancellation for work already queued or active, but do
                    # not wait beyond the caller's shutdown deadline for submission.
                    if (any((pending_project, pending_job.job_id) == key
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
            record = read_job(root, job_id)
            if record is None:
                raise RecordNotFound(f"job {job_id!r} does not exist")
            job = Job.model_validate(record)
            if key in self._finalizing:
                # Its result is being registered; the cancel arrived too late to stop it.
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
                                    f"Job {job_id!r} has no complete recorded owner identity; "
                                    "only the creator's confirmation that the owner stopped "
                                    "permits force_recover_job for this legacy job. That "
                                    "confirmation is the only evidence."
                                )
                            else:
                                message = (
                                    f"Job {job_id!r} has a recorded owner identity for PID "
                                    f"{job.owner_pid!r} that cannot be verified; cancel through "
                                    "the owning process or wait. "
                                    "force_recover_job is limited to legacy jobs without a "
                                    "complete owner identity."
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
                            active_request.kind is AdapterKind.ASSEMBLE
                            or active_request.is_analog_degrade
                            or active_request.kind in _PROP_KINDS
                        )
                    else:
                        if (pending_request is None
                                or pending_request.kind is not AdapterKind.AUDIO_REVIEW):
                            # Other queued jobs have not started work and owe no receipt.
                            job.state = "cancelled"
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
        if journal_queued_cancel:
            write_timed_out = False
            try:
                if deadline is None:
                    append_job(root, job)
                elif not self._append_job_before_deadline(root, job, deadline):
                    write_timed_out = True
                    _LOGGER.warning(
                        "shutdown could not acquire the job journal lock before its deadline; "
                        "job %s remains nonterminal for reconciliation",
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
                    if write_timed_out:
                        self._pending = deque(
                            item for item in self._pending
                            if (item[0], item[2].job_id) != key
                        )
                        self._cancelled.discard(key)
                    self._condition.notify_all()
        if recover_untracked_self:
            with job_record_lock(root, job_id):
                with self._condition:
                    if self._job_is_tracked_locked(key):
                        raise self._job_owner_conflict(
                            job, "job became tracked by this runner before recovery"
                        )
                outcome = self._recover_job_locked(
                    store, job, owner_status="untracked_self",
                )
                if outcome["status"] == "recovery_failed":
                    raise self._job_owner_conflict(
                        outcome["job"],
                        f"job recovery failed and the job remains nonterminal: "
                        f"{outcome['message']}. Retry cancellation after addressing the failure.",
                    )
                return outcome["job"]
        if wait_for_adapter_stop:
            deadline = None if wait_timeout is None else time.monotonic() + max(wait_timeout, 0.0)
            with self._condition:
                while key in self._active:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        break
                    self._condition.wait(remaining)
            record = read_job(root, job_id)
            if record is None:
                raise RecordNotFound(f"job {job_id!r} does not exist")
            return Job.model_validate(record)
        return job

    def force_recover_job(
        self,
        project_id: str,
        job_id: str,
        *,
        confirm_owner_stopped: bool,
    ) -> dict[str, Any]:
        """Recover one legacy job after explicit creator confirmation."""
        if confirm_owner_stopped is not True:
            raise ValueError("confirm_owner_stopped must be true")
        store = self.store_for(project_id)
        root = store._root
        key = (project_id, job_id)
        with self._condition:
            record = read_job(root, job_id)
            if record is None:
                raise RecordNotFound(f"job {job_id!r} does not exist")
            job = Job.model_validate(record)
            if job.state in {"completed", "failed", "cancelled"}:
                raise self._job_owner_conflict(job, "terminal jobs cannot be force-recovered")
            if self._job_is_tracked_locked(key):
                raise self._job_owner_conflict(
                    job,
                    "job is pending, active, finalizing, or being submitted in this runner",
                )

        if job.owner_pid is not None and job.owner_create_time is not None:
            owner_state = process_identity_status(job.owner_pid, job.owner_create_time)
            if owner_state == "dead":
                message = (
                    "job has a recorded owner identity; run reconcile_jobs to recover a "
                    "provably dead owner. force_recover_job only accepts legacy jobs without "
                    "a complete owner identity"
                )
            else:
                state_message = (
                    "alive" if owner_state == "alive" else "ambiguous or unverifiable"
                )
                message = (
                    f"job has a recorded owner identity that is {state_message}; cancel through the "
                    "owning process or wait. force_recover_job only accepts legacy jobs "
                    "without a complete owner identity"
                )
            raise self._job_owner_conflict(job, message)

        try:
            with job_record_lock(root, job_id, blocking=False):
                with self._condition:
                    if self._job_is_tracked_locked(key):
                        raise self._job_owner_conflict(
                            job,
                            "job is pending, active, finalizing, or being submitted in this runner",
                        )
                latest = read_job(root, job_id)
                if latest is None:
                    raise RecordNotFound(f"job {job_id!r} does not exist")
                job = Job.model_validate(latest)
                if job.state in {"completed", "failed", "cancelled"}:
                    raise self._job_owner_conflict(job, "terminal jobs cannot be force-recovered")
                if job.owner_pid is not None and job.owner_create_time is not None:
                    raise self._job_owner_conflict(
                        job,
                        "job now has a recorded owner identity; force_recover_job only accepts "
                        "legacy jobs without a complete owner identity",
                    )
                outcome = self._recover_job_locked(
                    store, job, owner_status="legacy_owner_identity_missing", forced=True,
                )
        except ProcessLockBusy as exc:
            conflict = self._job_owner_conflict(
                job, "a journal write is in progress for this job; retry after it completes",
            )
            conflict.__cause__ = exc
            raise conflict from exc

        if outcome["status"] == "terminal":
            raise self._job_owner_conflict(
                outcome["job"], "terminal jobs cannot be force-recovered",
            )
        recovered = outcome["job"]
        response = {
            "job_id": recovered.job_id,
            "state": recovered.state,
            "recovery_status": outcome["status"],
            "receipts_replayed": outcome["receipts_replayed"],
        }
        if outcome["status"] == "recovery_failed":
            response["message"] = outcome["message"]
        else:
            response["error_message"] = recovered.error_message
        return response

    def drain(self) -> None:
        with self._condition:
            while self._pending or self._active or self._submitting:
                self._condition.wait()

    def wait(self, project_id: str, job_id: str) -> Job:
        """Wait for one submitted job and read its final project-local record."""
        key = (project_id, job_id)
        with self._condition:
            while (key in self._submitting
                   or key in self._active
                   or any(queued_project == project_id and queued_job.job_id == job_id
                          for queued_project, _, queued_job in self._pending)):
                self._condition.wait()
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
                if not cancelled_pending or request.kind is AdapterKind.AUDIO_REVIEW:
                    # A pending audio review still owns work while its report and terminal
                    # snapshot are written, even though no adapter has started.
                    self._active[key] = request
            if cancelled_pending:
                try:
                    if request.kind is AdapterKind.AUDIO_REVIEW:
                        store = self.store_for(project_id)
                        error = JobError(
                            JobErrorKind.CANCELLED,
                            "audio review cancelled before adapter start",
                            job_id=job.job_id,
                            shot_id=job.shot_id,
                            run_id=job.run_id,
                        )
                        self._persist_audio_review_terminal(store, request, job, error)
                        terminal_job = job.model_copy(deep=True)
                        terminal_job.state = "cancelled"
                        terminal_job.error_kind = error.kind.value
                        terminal_job.error_message = error.message
                        append_job(store._root, terminal_job)
                except Exception:  # noqa: BLE001 - a failed terminal write stays recoverable and must not kill dispatch.
                    _LOGGER.exception(
                        "could not persist cancelled pending job %s; it remains nonterminal",
                        job.job_id,
                    )
                finally:
                    with self._condition:
                        self._active.pop(key, None)
                        self._cancelled.discard(key)
                        self._condition.notify_all()
                continue
            threading.Thread(target=self._execute, args=(project_id, request, job, key),
                             name=f"adapter-{job.job_id}", daemon=True).start()

    def _execute(self, project_id: str, request: AdapterRequest, job: Job,
                 key: tuple[str, str]) -> None:
        with self._condition:
            project_lock = self._project_locks.setdefault(project_id, threading.Lock())
        with project_lock:
            self._execute_job(project_id, request, job, key)

    def _execute_job(self, project_id: str, request: AdapterRequest, job: Job,
                     key: tuple[str, str]) -> None:
        store = self.store_for(project_id)
        root = store._root
        try:
            queue = _kind_queue(self.queue_for, project_id, request.kind)
            adapter = self.adapters.get(request.kind)
            set_cancel_check = getattr(adapter, "set_cancel_check", None)

            def invoke_if_not_cancelled(active: Job) -> AdapterResult:
                if self._is_cancelled(key):
                    raise _job_error(
                        JobErrorKind.CANCELLED, "job cancelled before adapter start", active
                    )
                try:
                    if _request_moves_shot_lifecycle(request):
                        _begin_shot_work(store, request, active)
                    if callable(set_cancel_check):
                        # Installed here, on the thread that is about to call the adapter
                        # (not earlier, while this job may still wait for the GPU lock), so a
                        # concurrent job on the same adapter cannot replace or clear it.
                        set_cancel_check(lambda: self._is_cancelled(key))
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
            if request.kind in _GPU_KINDS:
                with self._gpu_lock:
                    previous_attempt_limit = queue.attempt_limit
                    if request.kind is AdapterKind.GENERATE_AUDIO or request.kind in _PROP_KINDS:
                        queue.attempt_limit = 1
                    try:
                        value = queue.run(
                            job, invoke_if_not_cancelled,
                            startup_allowance_seconds=self._startup_allowance(request.kind, request),
                            on_success=lambda returned: self._persist_job_success(
                                store, root, request, job, returned,
                            ),
                            # The failure path below writes terminal receipts first, then
                            # journals failed/cancelled.
                            journal_terminal=False,
                        )
                    finally:
                        queue.attempt_limit = previous_attempt_limit
            else:
                queue._transition(job, "queued")
                preflight = queue.preflight_cpu if request.kind in _CPU_KINDS else queue.preflight
                preflight(job)
                if self._is_cancelled(key):
                    raise _job_error(JobErrorKind.CANCELLED, "job cancelled before adapter start", job)
                job.attempts += 1
                queue._persist(job)
                queue._transition(job, "running")
                value = invoke_if_not_cancelled(job)
                self._persist_job_success(store, root, request, job, value)
                queue._transition(job, "completed")
        except JobError as exc:
            if request.kind is AdapterKind.AUDIO_REVIEW:
                self._persist_audio_review_terminal(store, request, job, exc)
            if request.kind is AdapterKind.H3_CANDIDATE:
                try:
                    from orchestrator.service.minimax_h3 import persist_h3_terminal
                    persist_h3_terminal(store, job, request.payload["request"],
                                        status="cancelled" if exc.kind is JobErrorKind.CANCELLED else "failed")
                except Exception as receipt_error:  # noqa: BLE001 - a receipt failure annotates the primary job error.
                    exc.add_note(f"H3 terminal GenerationRun persistence failed: {type(receipt_error).__name__}: {receipt_error}")
            self._persist_take_terminal(
                store, job, request,
                status="cancelled" if exc.kind is JobErrorKind.CANCELLED else "failed", error=exc,
            )
            if request.kind in _PROP_KINDS:
                self._persist_prop_terminal(
                    store, job, request, exc,
                    status="cancelled" if exc.kind is JobErrorKind.CANCELLED else "failed",
                )
            pending_cascade_refusal = (
                exc.kind is JobErrorKind.INVALID_MANIFEST
                and exc.message.startswith("pending cascade plan(s)")
            )
            if (exc.kind is not JobErrorKind.CANCELLED
                    and not pending_cascade_refusal
                    and _request_moves_shot_lifecycle(request)):
                lifecycle_error = _fail_shot_after_job_error(store, request)
                if lifecycle_error is not None:
                    exc.message = (
                        f"{exc.message}; also failed to move the Shot from building to "
                        f"failed: {lifecycle_error}"
                    )
                    exc.args = (exc.message,)
                    exc.__cause__ = lifecycle_error
            if job.state not in {"failed", "cancelled"}:
                try:
                    queue = _kind_queue(self.queue_for, project_id, request.kind)
                    queue._transition(job, "cancelled" if exc.kind is JobErrorKind.CANCELLED else "failed", error=exc)
                except Exception as transition_error:  # noqa: BLE001 - persist a classified transition failure.
                    _persist_job(root, job, JobError.from_exception(
                        transition_error, job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                        origin="runner",
                    ), self.settings)
        except Exception as exc:  # noqa: BLE001 - adapter failures are classified at the job boundary.
            error = JobError.from_exception(
                exc, job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id, origin="runner"
            )
            if request.kind is AdapterKind.AUDIO_REVIEW:
                self._persist_audio_review_terminal(store, request, job, error)
            if request.kind is AdapterKind.H3_CANDIDATE:
                try:
                    from orchestrator.service.minimax_h3 import persist_h3_terminal
                    persist_h3_terminal(store, job, request.payload["request"], status="failed")
                except Exception as receipt_error:  # noqa: BLE001 - a receipt failure annotates the primary job error.
                    exc.add_note(f"H3 terminal GenerationRun persistence failed: {type(receipt_error).__name__}: {receipt_error}")
            self._persist_take_terminal(store, job, request, status="failed", error=exc)
            if request.kind in _PROP_KINDS:
                self._persist_prop_terminal(store, job, request, error,
                                            status="failed")
            lifecycle_error = (
                _fail_shot_after_job_error(store, request)
                if _request_moves_shot_lifecycle(request)
                else None
            )
            if lifecycle_error is not None:
                error.message = (
                    f"{error.message}; also failed to move the Shot from building to "
                    f"failed: {lifecycle_error}"
                )
                error.args = (error.message,)
                error.__cause__ = lifecycle_error
            job.state, job.error_kind = "failed", error.kind.value
            _persist_job(root, job, error, self.settings)
        finally:
            with self._condition:
                self._active.pop(key, None)
                self._cancelled.discard(key)
                self._finalizing.discard(key)
                self._condition.notify_all()

    def _startup_allowance(self, kind: AdapterKind,
                           request: AdapterRequest | None = None) -> float:
        if kind in {AdapterKind.GENERATE, AdapterKind.PROP_REFERENCE}:
            from orchestrator.adapters.comfyui.runner import (
                COMFYUI_STARTUP_ALLOWANCE_SECONDS,
                COMFYUI_Z_IMAGE_STARTUP_ALLOWANCE_SECONDS,
            )

            body = _payload_body(request.payload) if request is not None else None
            image_request = (_payload_value(body, "image_request")
                             if kind is AdapterKind.PROP_REFERENCE else body)
            family = _payload_value(image_request, "family")
            if family == "z_image":
                return COMFYUI_Z_IMAGE_STARTUP_ALLOWANCE_SECONDS
            if family == "flux2_klein":
                return COMFYUI_STARTUP_ALLOWANCE_SECONDS
        if kind is AdapterKind.TTS_INDEXTTS2:
            return self.settings.indextts2.startup_allowance_seconds
        if kind is AdapterKind.AUDIO_REVIEW:
            return self.settings.qwen_review.startup_allowance_seconds
        if kind is AdapterKind.GENERATE_AUDIO:
            return self.settings.stable_audio.startup_allowance_seconds
        if kind is AdapterKind.PROP_MESH:
            return self.settings.trellis.startup_allowance_seconds
        return self.settings.resources.startup_allowance_seconds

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
        except Exception as receipt_error:  # noqa: BLE001 - a receipt failure annotates the primary job error.
            error.add_note(
                f"prop terminal GenerationRun persistence failed: "
                f"{type(receipt_error).__name__}: {receipt_error}"
            )

    @staticmethod
    def _persist_audio_review_terminal(
        store: ProjectStore, request: AdapterRequest, job: Job, error: JobError,
    ) -> None:
        """Ensure a pre-helper failure still has a project-visible immutable report."""
        try:
            from orchestrator.service.audio_review import persist_minimal_audio_review_if_missing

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
    ) -> None:
        """Apply the same per-kind terminal path as an in-process worker failure."""
        _validate_recovery_binding(job, request)
        if request.kind is AdapterKind.AUDIO_REVIEW:
            self._persist_audio_review_terminal(store, request, job, error)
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
        elif request.kind is not AdapterKind.AUDIO_REVIEW:
            self._record_result(store, root, request, job, result)

    def _record_result(self, store: ProjectStore, root: ProjectRoot, request: AdapterRequest,
                       job: Job, result: AdapterResult) -> None:
        # Artifact is project-relative and resolved by the sole containment authority.
        artifact = root.resolve(result.artifact_path)
        if not artifact.is_file():
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"adapter output is missing: {result.artifact_path}",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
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
            output = ShotOutput(
                output_id=uuid.uuid4().hex, episode_id=shot.episode_id, shot_id=shot.shot_id,
                record_version=request.record_version, kind=kind,
                relative_path=result.artifact_path, content_sha256=digest,
                **camera_binding, **provenance,
            )
            existing = store.list_shot_outputs(shot.shot_id, episode_id=shot.episode_id)
            # Ledger tokens are contiguous and append-only, so row count is its head token.
            store.append_shot_output(output, expected_version=len(existing))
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

                delivered = store.list_shot_outputs(
                    shot.shot_id,
                    episode_id=shot.episode_id,
                    record_version=shot.version,
                    kind=ShotOutputKind.DEGRADED,
                )
                if delivered and shot.status is ShotStatus.BUILDING:
                    target = ShotStatus.REVIEW
                    if kind is ShotOutputKind.DEGRADED:
                        from orchestrator.service.compose import (
                            derive_postprofile_spec_for_shot,
                            postprofile_spec_sha256,
                        )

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
                    store.update(updated, expected_version=token)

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
    if request.kind is AdapterKind.AUDIO_REVIEW and isinstance(payload, dict):
        return payload["audio_review_id"]
    if request.kind in {AdapterKind.GENERATE, AdapterKind.GENERATE_AUDIO}:
        run_id = _payload_value(_payload_body(payload), "run_id")
        if isinstance(run_id, str) and run_id.strip():
            return run_id
    return uuid.uuid4().hex


def _payload_body(payload: Any) -> Any:
    return payload.get("request", payload) if isinstance(payload, dict) else payload


def _payload_value(payload: Any, name: str) -> Any:
    return payload.get(name) if isinstance(payload, dict) else getattr(payload, name, None)


def _camera_profile_binding(
    request: AdapterRequest,
    shot: Shot,
    kind: ShotOutputKind,
    job: Job,
) -> dict[str, str | int]:
    if kind not in {
        ShotOutputKind.SCENE, ShotOutputKind.MASTER, ShotOutputKind.PREVIEW,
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
    if request.kind is AdapterKind.ASSEMBLE:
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
            body = _payload_body(request.payload)
            mode = _payload_value(body, "mode") or "master"
            if mode == "preview":
                if shot.status is not ShotStatus.BLOCKING:
                    raise _job_error(
                        JobErrorKind.INVALID_MANIFEST,
                        f"FR-29 framing preview requires Shot status 'blocking'; "
                        f"found {shot.status.value}",
                        job,
                    )
                return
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
    if request.kind is AdapterKind.ASSEMBLE:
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
        return ShotOutputKind.PREVIEW if mode == "preview" else ShotOutputKind.MASTER
    if kind is AdapterKind.GENERATE:
        return ShotOutputKind.STILL
    return ShotOutputKind.DEGRADED


def _provenance(kind: ShotOutputKind, value: Any) -> dict[str, Any]:
    """Project only declared, kind-appropriate provenance from the adapter result."""
    if kind in {ShotOutputKind.SCENE, ShotOutputKind.PREVIEW, ShotOutputKind.MASTER}:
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


def postprofile_spec_from_camera(camera: CameraProfile, spec: PostProfileSpec) -> PostProfileSpec:
    """Apply the domain-tagged post-only CameraProfile values to a PostProfileSpec.

    The domain field tags are the authority; this mapping does not maintain a second
    post-only field list.
    """
    if camera.analog_artifacts.legacy_flat_values is not None:
        raise ValueError(
            "legacy schema-3 analog_artifacts cannot be processed; replace them with typed settings"
        )
    values: dict[str, Any] = {}
    tagged = {
        name for name in CameraProfile.model_fields
        if field_invalidation(CameraProfile, name) is Invalidation.POST_ONLY
    }
    if "fps" in tagged:
        output_rate = Fraction(str(camera.fps))
        if output_rate.denominator != 1:
            raise ProfileValidationError(
                f"CameraProfile.fps {camera.fps} is not an integer output rate supported by PostProfile"
            )
        values["output_fps"] = output_rate.numerator
    if "storage_resolution" in tagged:
        values["storage_resolution"] = camera.storage_resolution
    if "display_aspect_ratio" in tagged or "storage_resolution" in tagged:
        display = Fraction(camera.display_aspect_ratio.replace(":", "/"))
        width, height = camera.storage_resolution
        sample_aspect = display / Fraction(width, height)
        values["sample_aspect_ratio"] = (
            f"{sample_aspect.numerator}/{sample_aspect.denominator}"
        )
    if "frame_drop_schedule" in tagged:
        values["artifact_schedule"] = tuple(camera.frame_drop_schedule)

    stage_params: dict[str, dict[str, int | str]] = {}
    if values.get("storage_resolution", spec.storage_resolution) != spec.storage_resolution:
        width, height = values["storage_resolution"]
        stage_params["scale"] = {"w": width, "h": height}
    if values.get("output_fps", spec.output_fps) != spec.output_fps:
        stage_params["fps"] = {"fps": values["output_fps"]}
    if values.get("sample_aspect_ratio", spec.sample_aspect_ratio) != spec.sample_aspect_ratio:
        stage_params["setsar"] = {"sar": values["sample_aspect_ratio"]}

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
    job.error_kind = error.kind.value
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
    if kind is not AdapterKind.AUDIO_REVIEW:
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
    if kind is AdapterKind.TTS_PIPER:
        from orchestrator.adapters.tts import PiperRequest

        return PiperRequest.model_validate(body)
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
    if request.kind in _PROP_KINDS:
        if (request.binding != "project" or request.record_id != job.target_id
                or request.record_version != 0 or request.episode_id is not None):
            raise ValueError("prop recovery request does not match the job's project binding")
        expected_run_id = _job_run_id(request)
    elif request.kind is AdapterKind.AUDIO_REVIEW:
        review_id = request.payload.get("audio_review_id") if isinstance(request.payload, dict) else None
        if (review_id != request.record_id or review_id != job.run_id
                or request.episode_id != job.episode_id):
            raise ValueError("audio-review recovery request does not match the job binding")
        expected_run_id = review_id
    elif request.kind is AdapterKind.ASSEMBLE:
        if (request.record_id != job.episode_id or request.episode_id != job.episode_id
                or request.binding != "shot"):
            raise ValueError("assembly recovery request does not match the job's Episode binding")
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


def _request_moves_shot_lifecycle(request: AdapterRequest) -> bool:
    """Whether this request starts or fails work in its bound Shot lifecycle."""
    return request.binding == "shot" and _job_type_moves_shot_lifecycle(request.kind)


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
        and kind not in {AdapterKind.ASSEMBLE, AdapterKind.AUDIO_REVIEW}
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
    jobs_path = root.resolve(JOB_DIRECTORY)
    if not jobs_path.is_dir():
        return []
    job_ids = {path.stem for path in jobs_path.glob("*.json")}
    job_ids.update(path.stem for path in jobs_path.glob("*.jsonl"))
    protected: list[dict[str, Any]] = []
    for record in read_job_records(root, sorted(job_ids)):
        if record.get("job_id") == recovering_job.job_id:
            continue
        try:
            candidate = Job.model_validate(record)
        except Exception:  # noqa: BLE001 - malformed records cannot be active known bindings.
            continue
        if candidate.state not in {"queued", "running"}:
            continue
        if not _job_type_moves_shot_lifecycle(candidate.type):
            continue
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
