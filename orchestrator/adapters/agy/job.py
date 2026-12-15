"""Queued CPU agy review adapter and repository-wide account lock."""
from __future__ import annotations

import time
from contextlib import nullcontext
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orchestrator.adapters.agy.runner import AgyRunFailure, AgyRunner, clear_review_coverage
from orchestrator.domain.entities import Job
from orchestrator.jobs.lease import ProcessLockBusy, _ProcessLock
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.runtime_locations import default_repository_root
from orchestrator.platform.settings import Settings
from orchestrator.service.audio_review import (
    minimal_audio_review_report,
    persist_audio_review_report,
    remove_agy_staging_directory,
    resolve_audio_review_source,
)
from orchestrator.store.json_store import ProjectStore


class AgyAudioReviewAdapter:
    """Run one advisory agy review through a bounded external process."""

    def __init__(self, root: ProjectRoot, settings: Settings, backend: Any | None = None,
                 repository_root: ProjectRoot | None = None) -> None:
        self.root = root
        self.settings = settings
        self.repository_root = repository_root or ProjectRoot(default_repository_root())
        self.runner = AgyRunner(root, settings, backend=backend, repository_root=self.repository_root)

    def invoke(self, request: Any, job: Job, *, queue: Any,
               cancel: Callable[[], bool] | None = None,
               project_lock: Any | None = None,
               begin_finalization: Callable[[], bool] | None = None) -> Any:
        from orchestrator.service.runner import AdapterResult

        payload = request.payload
        if (not isinstance(payload, dict) or not isinstance(payload.get("snapshot"), dict)
                or payload.get("audio_review_id") != job.run_id or job.shot_id is not None):
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "agy audio review job identity or request snapshot is invalid")
        snapshot = payload["snapshot"]
        if snapshot.get("backend") != "agy":
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "agy adapter requires a snapshot explicitly selected for agy")
        audio_review_id = payload["audio_review_id"]
        staged_rel = f"_work/qwen_review_inputs/{audio_review_id}"
        started = time.monotonic()
        report: dict[str, Any] | None = None
        caught: JobError | None = None
        lock: _ProcessLock | None = None
        report_path: str | None = None
        finalization_errors: list[dict[str, Any]] = []
        try:
            with (project_lock if project_lock is not None else nullcontext()):
                store = ProjectStore(self.root)
                source_path = resolve_audio_review_source(store, snapshot)
            # The account lock is repository-wide. Waiting for it and using agy never
            # blocks this project's execution lock.
            lock = self._acquire_account_lock(cancel)
            try:
                report = self.runner.run(
                    snapshot, audio_review_id=audio_review_id,
                    source_path=source_path, cancel=cancel, stage_owner_id=job.job_id,
                )
            except AgyRunFailure as failure:
                report = failure.report
                caught = failure.error
        except JobError as exc:
            caught = exc
        except Exception as exc:  # noqa: BLE001 - classify unknown failures at the job boundary.
            caught = JobError.from_exception(exc, origin="adapter")
        finally:
            cleanup_error = (
                remove_agy_staging_directory(self.repository_root, staged_rel)
                if self.runner.stage_created_for == job.job_id else None
            )
            if lock is not None:
                try:
                    lock.__exit__(None, None, None)
                except Exception as exc:  # noqa: BLE001 - lock release failure is terminal.
                    lock_error = JobError(JobErrorKind.INTERNAL,
                                          f"agy account lock release failed: {exc}", cause=exc)
                    caught = caught or lock_error
                    finalization_errors.append({
                        "family": "job", "kind": lock_error.kind.value,
                        "message": lock_error.message, "retryable": False,
                        "remediation": lock_error.remediation,
                    })
            if report is None:
                status = "cancelled" if caught is not None and caught.kind is JobErrorKind.CANCELLED else "failed"
                errors = [] if caught is None else [{
                    "family": "job", "kind": caught.kind.value, "message": caught.message,
                    "retryable": caught.retryable, "remediation": caught.remediation,
                }]
                report = minimal_audio_review_report(
                    audio_review_id=audio_review_id, job_id=job.job_id,
                    snapshot=snapshot, status=status, errors=errors,
                )
            if finalization_errors:
                report["errors"] = [*report.get("errors", []), *finalization_errors]
                if report.get("status") in {"completed", "unparsed"}:
                    report["status"] = "failed"
            if cleanup_error:
                cleanup = {
                    "family": "job", "kind": JobErrorKind.INTERNAL.value,
                    "message": cleanup_error, "retryable": False,
                    "remediation": JobErrorKind.INTERNAL.remediation,
                }
                report["errors"] = [*report.get("errors", []), cleanup]
                if report.get("status") in {"completed", "unparsed"}:
                    report["status"] = "failed"
                caught = caught or JobError(JobErrorKind.INTERNAL, cleanup_error)
            try:
                with (project_lock if project_lock is not None else nullcontext()):
                    may_persist = (
                        begin_finalization()
                        if begin_finalization is not None
                        else not (cancel is not None and cancel())
                    )
                    if not may_persist:
                        cancelled = JobError(
                            JobErrorKind.CANCELLED,
                            "agy audio review was cancelled before its report was persisted",
                            job_id=job.job_id,
                            run_id=job.run_id,
                        )
                        caught = cancelled
                        if report.get("status") != "cancelled":
                            report = dict(report)
                            report["status"] = "cancelled"
                            existing_errors = report.get("errors")
                            errors = list(existing_errors) if isinstance(existing_errors, list) else []
                            errors.append({
                                "family": "job", "kind": cancelled.kind.value,
                                "message": cancelled.message, "retryable": cancelled.retryable,
                                "remediation": cancelled.remediation,
                            })
                            report["errors"] = errors
                    if report.get("status") != "completed":
                        clear_review_coverage(report)
                    report_path = persist_audio_review_report(
                        ProjectStore(self.root), audio_review_id=audio_review_id,
                        job_id=job.job_id, snapshot=snapshot, helper_report=report,
                    )
            except JobError as exc:
                caught = caught or exc
        job.resource_metrics["agy_audio_review_wall_seconds"] = time.monotonic() - started
        if caught is not None:
            raise caught
        if report_path is None or report is None:
            raise JobError(JobErrorKind.INTERNAL, "agy review finished without a persisted report")
        if report.get("status") not in {"completed", "unparsed"}:
            errors = report.get("errors")
            first = errors[0] if isinstance(errors, list) and errors and isinstance(errors[0], dict) else {}
            try:
                kind = JobErrorKind(first.get("kind", JobErrorKind.INTERNAL.value))
            except (ValueError, TypeError):
                kind = JobErrorKind.INTERNAL
            message = first.get("message") if isinstance(first.get("message"), str) else "agy audio review failed"
            raise JobError(kind, message)
        job.progress = 1.0
        return AdapterResult(artifact_path=report_path, value=report)

    def _acquire_account_lock(self, cancel: Callable[[], bool] | None) -> _ProcessLock:
        root = self.repository_root
        relative = "jobs/agy_review.lock"
        root.make_dir("jobs")
        lock_path = root.resolve(relative)
        if not lock_path.exists():
            try:
                def seed(path: Path) -> None:
                    with path.open("xb") as stream:
                        stream.write(b"0")
                root.write_with(relative, seed)
            except FileExistsError:
                pass
        if not lock_path.is_file() or lock_path.stat().st_size < 1:
            raise JobError(JobErrorKind.INTERNAL,
                           "agy account lock file is missing its stable seed byte")
        while True:
            if cancel is not None:
                try:
                    if cancel():
                        raise JobError(JobErrorKind.CANCELLED,
                                       "agy review was cancelled while waiting for the account lock")
                except JobError:
                    raise
                except Exception as exc:
                    raise JobError(JobErrorKind.INTERNAL,
                                   f"agy cancellation check failed while waiting for the account lock: {exc}",
                                   cause=exc) from exc
            lock = _ProcessLock(lock_path, blocking=False)
            try:
                lock.__enter__()
                return lock
            except ProcessLockBusy:
                time.sleep(0.1)

    def close(self) -> None:
        return None