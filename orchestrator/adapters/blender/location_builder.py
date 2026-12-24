"""Two-process sandboxed build and trusted inspection for script-authored Locations."""

from __future__ import annotations

import hashlib
import json
import math
import ntpath
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from orchestrator.adapters.worker_supervision import PerJobWorkerControl
from orchestrator.domain.entities import Asset, GenerationRun, Job, Location
from orchestrator.jobs.journal import job_record_lock, read_job
from orchestrator.jobs.lease import _ProcessLock, process_identity_status
from orchestrator.jobs.queue import JobQueue
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore, RecordNotFound

from .appcontainer import (
    AppContainerIdentity,
    AppContainerProcess,
    check_blender_appcontainer_readiness,
    collect_profile_cache_warnings,
    ensure_appcontainer_profile,
    grant_run_access,
    launch_appcontainer_process,
    prepare_profile_caches,
)

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_STAGING_RELATIVE = re.compile(r"^tmp/location-build-staging/[a-f0-9]{32}$")
_STAGING_JOURNAL = "tmp/location-build-staging/journal.json"
_STAGING_DIRECTORY = "tmp/location-build-staging"
_LOG_TAIL_BYTES = 64 * 1024
_TERMINAL_MESSAGE_LIMIT = 4096
_TERMINAL_REPORT_LIMIT = 1024 * 1024
_STAGING_LOCK_RELATIVE = "_work/location_staging.lock"
_REPARSE_POINT_ATTRIBUTE = 0x400
_READONLY_ATTRIBUTE = 0x1
_STAGING_CLEANUP_INITIAL_BACKOFF_SECONDS = 60
_STAGING_CLEANUP_MAX_BACKOFF_SECONDS = 24 * 60 * 60
_AUTHOR_REPARSE_POLICY = "Reject the build if the author folder contains any reparse point."


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class LocationPreviewView(_FrozenModel):
    name: str | None = None
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    lens_mm: float = Field(gt=0, le=300)

    @field_validator("position", "target")
    @classmethod
    def finite_vector(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(
            isinstance(component, bool) or not isinstance(component, (int, float))
            or not float("-inf") < component < float("inf")
            for component in value
        ):
            raise ValueError("preview position and target must contain finite coordinates")
        return tuple(float(component) for component in value)

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or len(value) > 64):
            raise ValueError("preview view name must be nonblank and at most 64 characters")
        return value

    @model_validator(mode="after")
    def non_degenerate_view(self) -> LocationPreviewView:
        if sum((a - b) ** 2 for a, b in zip(self.position, self.target)) <= 1e-18:
            raise ValueError("preview position and target must not coincide")
        return self


class LocationBuildRequest(_FrozenModel):
    location_id: str
    location_version: int = Field(ge=1)
    run_id: str
    preview_views: tuple[LocationPreviewView, ...] = ()

    @field_validator("location_id", "run_id")
    @classmethod
    def safe_ids(cls, value: str) -> str:
        if not _SAFE_ID.fullmatch(value):
            raise ValueError("Location and run IDs must match [A-Za-z0-9_-]{1,64}")
        return value

    @field_validator("preview_views")
    @classmethod
    def at_most_six_views(cls, value: tuple[LocationPreviewView, ...]) -> tuple[LocationPreviewView, ...]:
        if len(value) > 6:
            raise ValueError("a Location build accepts at most six preview views")
        return value


@dataclass(frozen=True)
class LocationBuildResult:
    success: bool
    location_id: str
    location_version: int
    run_id: str
    script_sha256: str
    input_hashes: dict[str, str]
    blend_path: str
    report_path: str
    preview_paths: tuple[str, ...]
    log_path: str
    exit_code: int | None
    stdout_tail: str
    stderr_tail: str
    traceback: str | None
    report: dict[str, Any]
    error_kind: str | None = None
    error_message: str | None = None
    staging_relative: str | None = None


def recover_location_staging(root: ProjectRoot) -> None:
    """Persist recovered run diagnostics and delete only provably abandoned staging."""
    _sweep_stale_staging(root)


def _read_staging_journal(root: ProjectRoot) -> list[dict[str, Any]]:
    path = root.resolve(_STAGING_JOURNAL)
    if not path.is_file():
        return []
    try:
        value = json.loads(root.read_text(_STAGING_JOURNAL, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location staging recovery journal is unreadable: {exc}",
            cause=exc,
        ) from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("entries"), list):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Location staging recovery journal has an invalid schema")
    entries = value["entries"]
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("stage_relative"), str):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Location staging recovery journal contains an invalid entry")
        if not _STAGING_RELATIVE.fullmatch(entry["stage_relative"]):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Location staging recovery journal contains an unsafe path")
    return entries


def _write_staging_journal(root: ProjectRoot, entries: list[dict[str, Any]]) -> None:
    root.make_dir("tmp/location-build-staging")
    root.write_text(
        _STAGING_JOURNAL,
        json.dumps({"schema_version": 1, "entries": entries}, sort_keys=True, indent=2) + "\n",
    )


def _sweep_stale_staging(root: ProjectRoot) -> None:
    """Recover dead owners and remove their trees without holding the journal lock."""
    if not _staging_state_exists(root):
        return
    entries = _read_staging_journal(root)
    if not entries:
        return
    with _location_staging_lock(root):
        if not _staging_state_exists(root):
            return
        entries = [dict(entry) for entry in _read_staging_journal(root)]
        if not entries:
            return
    for snapshot in entries:
        relative = snapshot["stage_relative"]
        job_id = snapshot.get("job_id")
        run_id = snapshot.get("run_id")
        if not isinstance(job_id, str) or not job_id or not isinstance(run_id, str) or not run_id:
            continue
        try:
            with job_record_lock(root, job_id):
                with _location_staging_lock(root):
                    current_entries = _read_staging_journal(root)
                    matching = [
                        entry for entry in current_entries
                        if entry.get("stage_relative") == relative
                    ]
                    if not matching:
                        continue
                    if len(matching) != 1:
                        raise ValueError("Location staging journal contains a duplicate staging path")
                    entry = dict(matching[0])
                    if (entry.get("job_id"), entry.get("run_id")) != (job_id, run_id):
                        raise ValueError("Location staging identity changed during recovery")
                    if not _staging_cleanup_retry_due(entry, time.time()):
                        continue

                raw_job = read_job(root, job_id)
                if raw_job is None:
                    continue
                job = Job.model_validate(raw_job)
                if (
                    job.job_id != job_id
                    or job.run_id != run_id
                    or job.type != "location_build"
                    or job.target_id != entry.get("location_id")
                    or not _staging_request_matches(root, job_id, entry)
                ):
                    continue
                owner_state = process_identity_status(job.owner_pid, job.owner_create_time)
                # An owner must be proven dead. Alive, untracked and ambiguous identities remain.
                if owner_state != "dead":
                    continue

                # Persist the next retry before touching the tree. If this process exits
                # during a partial delete, another build will still observe the backoff.
                _schedule_staging_cleanup_retry(entry, time.time())
                _merge_staging_cleanup_result(root, entry, keep_entry=True)
                target = _staging_entry_path(root, relative)
                _persist_recovered_location_run(root, job, entry, target)
                recovered_run = ProjectStore(root).load(GenerationRun, run_id)
                cleanup_report_error: str | None = None
                try:
                    _remove_unreceipted_cleanup_reports(root, run_id, set(recovered_run.output_paths))
                except Exception as prune_exc:  # noqa: BLE001 - pruning is advisory housekeeping.
                    cleanup_report_error = _combine_staging_cleanup_report_errors(None, prune_exc)
                removal_failed = False
                prior_cleanup_error = entry.get("staging_cleanup_error")
                if isinstance(prior_cleanup_error, str):
                    try:
                        prior_paths = entry.get("staging_cleanup_undeletable_paths")
                        _record_staging_cleanup_failure(
                            root,
                            job,
                            prior_cleanup_error,
                            prior_paths if isinstance(prior_paths, list) else None,
                            failure_kind=(
                                entry.get("staging_cleanup_failure_kind")
                                if isinstance(entry.get("staging_cleanup_failure_kind"), str)
                                else None
                            ),
                        )
                    except Exception as report_exc:
                        cleanup_report_error = _combine_staging_cleanup_report_errors(
                            cleanup_report_error, report_exc,
                        )
                    else:
                        entry.pop("staging_cleanup_error", None)
                        entry.pop("staging_cleanup_failure_kind", None)
                        entry.pop("staging_cleanup_undeletable_paths", None)
                        entry.pop("staging_cleanup_report_error", None)
                try:
                    if _is_reparse_point(target) or target.exists():
                        _safe_remove_tree(target)
                except (OSError, ValueError) as cleanup_exc:
                    removal_failed = True
                    cleanup_error = _bounded(
                        f"{type(cleanup_exc).__name__}: {cleanup_exc}", 4096,
                    )
                    undeletable_paths = getattr(cleanup_exc, "undeletable_paths", None)
                    try:
                        _record_staging_cleanup_failure(
                            root,
                            job,
                            cleanup_error,
                            undeletable_paths if isinstance(undeletable_paths, tuple) else None,
                            failure_kind=type(cleanup_exc).__name__,
                        )
                    except Exception as report_exc:
                        entry["staging_cleanup_error"] = cleanup_error
                        entry["staging_cleanup_failure_kind"] = type(cleanup_exc).__name__
                        if isinstance(undeletable_paths, tuple):
                            entry["staging_cleanup_undeletable_paths"] = list(undeletable_paths)
                        else:
                            entry.pop("staging_cleanup_undeletable_paths", None)
                        cleanup_report_error = _combine_staging_cleanup_report_errors(
                            cleanup_report_error, report_exc,
                        )
                    else:
                        entry.pop("staging_cleanup_error", None)
                        entry.pop("staging_cleanup_failure_kind", None)
                        entry.pop("staging_cleanup_undeletable_paths", None)
                        entry.pop("staging_cleanup_report_error", None)

                keep_entry = removal_failed or cleanup_report_error is not None
                if entry.get("staging_cleanup_error") is not None:
                    # Preserve the report-repair marker even if tree removal succeeded.
                    keep_entry = True
                if keep_entry:
                    if cleanup_report_error is None:
                        entry.pop("staging_cleanup_report_error", None)
                    else:
                        entry["staging_cleanup_report_error"] = cleanup_report_error
                    _schedule_staging_cleanup_retry(entry, time.time(), increment=False)
                _merge_staging_cleanup_result(root, entry, keep_entry=keep_entry)
        except JobError:
            raise
        except (OSError, ValueError) as exc:
            raise JobError(
                JobErrorKind.WORKER_UNREACHABLE,
                f"could not recover or remove abandoned Location staging {relative}: {exc}",
                cause=exc,
            ) from exc
        # Per-phase NVIDIA caches live inside this stage and are removed with it.


def _merge_staging_cleanup_result(
    root: ProjectRoot,
    entry: dict[str, Any],
    *,
    keep_entry: bool,
) -> None:
    """Merge one cleanup result without overwriting concurrent journal registrations."""
    retry_fields = (
        "staging_cleanup_error",
        "staging_cleanup_failure_kind",
        "staging_cleanup_undeletable_paths",
        "staging_cleanup_report_error",
        "staging_cleanup_retry_attempts",
        "staging_cleanup_next_attempt_at",
    )
    with _location_staging_lock(root):
        entries = _read_staging_journal(root)
        matches = [
            index for index, existing in enumerate(entries)
            if existing.get("stage_relative") == entry.get("stage_relative")
        ]
        if not matches:
            return
        if len(matches) != 1:
            raise ValueError("Location staging journal contains a duplicate staging path")
        index = matches[0]
        existing = entries[index]
        if (existing.get("job_id"), existing.get("run_id")) != (
            entry.get("job_id"), entry.get("run_id"),
        ):
            raise ValueError("Location staging identity changed before its cleanup result was saved")
        if keep_entry:
            for name in retry_fields:
                if name in entry:
                    existing[name] = entry[name]
                else:
                    existing.pop(name, None)
        else:
            entries.pop(index)
        _write_staging_journal(root, entries)


def _combine_staging_cleanup_report_errors(
    previous: str | None,
    error: BaseException,
) -> str:
    kind = type(error).__name__
    prefix = f"{kind}: "
    latest = prefix + _bounded(str(error), max(0, 4096 - len(prefix)))
    if not previous:
        return latest
    combined = f"{previous}; {latest}"
    if len(combined) <= 4096:
        return combined
    return f"{previous[:2030]}...[truncated]...{latest[-2048:]}"


def _cleanup_failure_kind_from_error(error: str) -> str | None:
    kind, separator, _message = error.partition(": ")
    return kind if separator and kind else None


def _staging_cleanup_retry_due(entry: dict[str, Any], now: float) -> bool:
    next_attempt = entry.get("staging_cleanup_next_attempt_at")
    if type(next_attempt) not in (int, float):
        return True
    try:
        return not math.isfinite(next_attempt) or next_attempt <= now
    except OverflowError:
        return True


def _schedule_staging_cleanup_retry(
    entry: dict[str, Any],
    now: float,
    *,
    increment: bool = True,
) -> None:
    attempts = entry.get("staging_cleanup_retry_attempts", 0)
    if type(attempts) is not int or attempts < 0:
        attempts = 0
    attempts = min(attempts + 1, 2**31 - 1) if increment else max(attempts, 1)
    delay = min(
        _STAGING_CLEANUP_INITIAL_BACKOFF_SECONDS * 2 ** min(attempts - 1, 31),
        _STAGING_CLEANUP_MAX_BACKOFF_SECONDS,
    )
    entry["staging_cleanup_retry_attempts"] = attempts
    entry["staging_cleanup_next_attempt_at"] = now + delay


def _register_staging(root: ProjectRoot, entry: dict[str, Any], *, lock_held: bool = False) -> str:
    if not lock_held:
        with _location_staging_lock(root):
            return _register_staging(root, entry, lock_held=True)
    relative = f"tmp/location-build-staging/{uuid.uuid4().hex}"
    entries = _read_staging_journal(root)
    entries.append({**entry, "stage_relative": relative})
    _write_staging_journal(root, entries)
    root.make_dir(relative)
    return relative


@contextmanager
def _location_staging_lock(root: ProjectRoot) -> Iterator[None]:
    """Brief cross-process lock for staging journal reads, writes and registrations."""
    root.make_dir("_work")
    with _ProcessLock(root.resolve(_STAGING_LOCK_RELATIVE)):
        yield


def _persist_recovered_location_run(
    root: ProjectRoot,
    job: Job,
    entry: dict[str, Any],
    stage_path: Path | None,
    *,
    recovered_from_durable_artifacts: bool = False,
) -> None:
    """Write the run's bounded failed receipt and any captured logs before staging deletion."""
    run_id = job.run_id
    location_id = entry.get("location_id")
    location_version = entry.get("location_version")
    if (
        not isinstance(run_id, str)
        or not _SAFE_ID.fullmatch(run_id)
        or not isinstance(location_id, str)
        or not _SAFE_ID.fullmatch(location_id)
        or type(location_version) is not int
    ):
        raise ValueError("staging journal does not contain a valid Location run identity")
    input_hashes = entry.get("input_hashes")
    if (
        not isinstance(input_hashes, dict)
        or not isinstance(entry.get("script_sha256"), str)
        or input_hashes.get("script") != entry.get("script_sha256")
        or any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or not re.fullmatch(r"[0-9a-f]{64}", value)
            for key, value in input_hashes.items()
        )
    ):
        raise ValueError("staging journal does not contain valid Location input hashes")

    store = ProjectStore(root)
    try:
        existing = store.load(GenerationRun, run_id)
        if (
            existing.target_kind != "location"
            or existing.target_id != location_id
            or existing.target_version != location_version
        ):
            raise ValueError("staging journal run_id maps to a different GenerationRun")
        return
    except RecordNotFound:
        pass

    staging_root = (
        ProjectRoot(stage_path)
        if stage_path is not None and not _is_reparse_point(stage_path) and stage_path.is_dir()
        else None
    )
    report = _read_diagnostic_json(root, f"generations/{run_id}/report.json")
    if report is None and staging_root is not None:
        report = _read_diagnostic_json(staging_root, "work/inspection/report.json")
    recovered_inspection_report_available = report is not None
    report = report or {}
    report = _bounded_location_report(report)
    error_message = (
        "Location build owner exited after staging cleanup but before its GenerationRun was saved; "
        "durable run diagnostics were recovered as failed."
        if recovered_from_durable_artifacts
        else "Location build owner exited before staging cleanup; the run was recovered as failed."
    )
    report.update({
        "schema_version": 1,
        "success": False,
        "failure_phase": "recovery",
        "failure_kind": JobErrorKind.WORKER_UNREACHABLE.value,
        "error": error_message,
        "terminal_error_kind": JobErrorKind.WORKER_UNREACHABLE.value,
        "terminal_error_message": error_message,
        "location_id": location_id,
        "location_version": location_version,
        "run_id": run_id,
        "job_id": job.job_id,
        "recovered_after_owner_exit": True,
        "recovered_from_durable_run_artifacts": recovered_from_durable_artifacts,
        "recovered_inspection_report_available": recovered_inspection_report_available,
        "structure_blend_path": None,
    })
    if not recovered_inspection_report_available:
        report["recovery_diagnostic_note"] = (
            "No bounded, regular Location inspection report was available in staging or the run directory."
        )
    report.setdefault("author_folder_reparse_policy", _AUTHOR_REPARSE_POLICY)
    report.setdefault("author_folder_reparse_found", None)
    report = _bounded_location_report(report)

    tails = {
        "author_stdout_tail": _read_tail(stage_path / "work" / "hostlogs" / "author.stdout.log") if staging_root else "",
        "author_stderr_tail": _read_tail(stage_path / "work" / "hostlogs" / "author.stderr.log") if staging_root else "",
        "inspection_stdout_tail": _read_tail(stage_path / "work" / "hostlogs" / "inspection.stdout.log") if staging_root else "",
        "inspection_stderr_tail": _read_tail(stage_path / "work" / "hostlogs" / "inspection.stderr.log") if staging_root else "",
    }
    for name, content in tails.items():
        if content or name not in report:
            report[name] = content
    staging_log_available = any(tails.values())
    prior_log = _read_diagnostic_tail(root, f"generations/{run_id}/build.log")
    report["recovered_log_sections"] = (
        [name for name, content in tails.items() if content]
        + (["existing_run_build_log"] if prior_log else [])
        if staging_log_available
        else ["existing_run_build_log"] if prior_log else []
    )
    if staging_log_available:
        recovered_stdout = _combined_logs(tails["author_stdout_tail"], tails["inspection_stdout_tail"])
        recovered_stderr = _combined_logs(tails["author_stderr_tail"], tails["inspection_stderr_tail"])
        if recovered_stdout:
            report["stdout_tail"] = _bounded(recovered_stdout, _LOG_TAIL_BYTES)
        else:
            report.setdefault("stdout_tail", "")
        if recovered_stderr:
            report["stderr_tail"] = _bounded(recovered_stderr, _LOG_TAIL_BYTES)
        else:
            report.setdefault("stderr_tail", "")
    else:
        report.setdefault("stdout_tail", "")
        report.setdefault("stderr_tail", "")
    staging_log_text = _combined_log(
        tails["author_stdout_tail"], tails["author_stderr_tail"],
        tails["inspection_stdout_tail"], tails["inspection_stderr_tail"],
    )
    if staging_log_available and prior_log:
        log_text = _bounded(
            f"=== existing run log tail ===\n{prior_log}\n=== recovered staging logs ===\n{staging_log_text}",
            5 * _LOG_TAIL_BYTES,
        )
    else:
        log_text = staging_log_text if staging_log_available else prior_log

    report_relative = f"generations/{run_id}/report.json"
    log_relative = f"generations/{run_id}/build.log"
    report = _bounded_location_report(report)
    with store.command():
        try:
            existing = store.load(GenerationRun, run_id)
            if (
                existing.target_kind != "location"
                or existing.target_id != location_id
                or existing.target_version != location_version
            ):
                raise ValueError("staging journal run_id maps to a different GenerationRun")
            return
        except RecordNotFound:
            pass
        _project_path_no_reparse(root, f"generations/{run_id}")
        root.make_dir(f"generations/{run_id}")
        _project_path_no_reparse(root, report_relative)
        _project_path_no_reparse(root, log_relative)
        root.write_text(
            report_relative,
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        )
        root.write_text(log_relative, log_text)
        report_hash = _sha256(root.resolve(report_relative))
        log_hash = _sha256(root.resolve(log_relative))
        hashes = {report_relative: report_hash, log_relative: log_hash}
        generation = GenerationRun(
            run_id=run_id,
            tool="blender_location_build",
            tool_version="recovered",
            invocation=f"recovered Location build {location_id}@{location_version}",
            settings={
                "location_id": location_id,
                "location_version": location_version,
                "script_sha256": str(entry.get("script_sha256") or ""),
                "success": False,
                "report_path": report_relative,
                "blend_path": "",
                "recovered_after_owner_exit": True,
                "failure_kind": JobErrorKind.WORKER_UNREACHABLE.value,
            },
            output_paths=list(hashes),
            output_hashes=hashes,
            log_path=log_relative,
            status="failed",
            resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
            target_kind="location",
            target_id=location_id,
            target_version=location_version,
            input_hashes=dict(input_hashes),
        )
        store.save(generation, expected_version=0)


def _record_staging_cleanup_failure(
    root: ProjectRoot,
    job: Job,
    cleanup_error: str,
    undeletable_paths: list[str] | tuple[str, ...] | None = None,
    *,
    failure_kind: str | None = None,
) -> None:
    """Record changed cleanup diagnostics without changing the build report receipt."""
    store = ProjectStore(root)
    with store.command():
        generation, token = store.load_with_version(GenerationRun, job.run_id)
        if (
            generation.target_kind != "location"
            or generation.target_id != job.target_id
            or generation.run_id != job.run_id
        ):
            raise ValueError("recovered GenerationRun identity does not match the staging cleanup")
        settings = dict(generation.settings)
        build_report_relative = settings.get("report_path")
        cleanup_report_relative = settings.get("cleanup_report_path")
        legacy_build_relative = settings.get("original_report_path")
        if "original_report_path" in settings:
            if isinstance(legacy_build_relative, str):
                if cleanup_report_relative is None and build_report_relative != legacy_build_relative:
                    # Earlier cleanup receipts stored the cleanup report in report_path.
                    cleanup_report_relative = build_report_relative
                build_report_relative = legacy_build_relative
            else:
                build_report_relative = None
        elif "report_path" not in settings:
            build_report_relative = f"generations/{job.run_id}/report.json"
        if (
            not isinstance(build_report_relative, str)
            or build_report_relative not in generation.output_paths
            or build_report_relative not in generation.output_hashes
        ):
            raise ValueError("recovered Location run does not receipt its declared build report")
        if cleanup_report_relative == build_report_relative:
            raise ValueError("recovered Location build and cleanup report paths must be distinct")
        for relative in (build_report_relative, cleanup_report_relative):
            if relative is None:
                continue
            if not isinstance(relative, str) or relative not in generation.output_paths:
                raise ValueError("recovered Location cleanup report is not declared by its GenerationRun receipt")
            expected_hash = generation.output_hashes.get(relative)
            if expected_hash is None:
                raise ValueError("recovered Location report is not covered by its GenerationRun receipt")
            artifact_path = _project_path_no_reparse(root, relative)
            artifact_info = artifact_path.lstat()
            if not stat.S_ISREG(artifact_info.st_mode) or artifact_info.st_nlink != 1:
                raise ValueError("recovered Location report is not a regular single-link file")
            artifact_bytes = root.read_bytes(relative)
            if hashlib.sha256(artifact_bytes).hexdigest() != expected_hash:
                raise ValueError("recovered Location report does not match its GenerationRun receipt")

        report_relative = cleanup_report_relative or build_report_relative
        old_report_bytes = root.read_bytes(report_relative)
        try:
            report = json.loads(old_report_bytes.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("recovered Location report is not valid UTF-8 JSON") from exc
        if not isinstance(report, dict):
            raise ValueError("recovered Location report is unavailable for staging cleanup diagnostics")

        cleanup_directory = f"generations/{job.run_id}/cleanup-reports"
        cleanup_prefix = f"{cleanup_directory}/"
        canonical_paths = sorted(set(undeletable_paths or []))
        outcome_digest = hashlib.sha256(
            json.dumps(canonical_paths, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        bounded_error = _bounded(cleanup_error, 4096)
        failure_kind = failure_kind or _cleanup_failure_kind_from_error(cleanup_error)
        prior_error = report.get("staging_cleanup_error")
        prior_kind = report.get("staging_cleanup_failure_kind")
        if not isinstance(prior_kind, str):
            prior_kind = _cleanup_failure_kind_from_error(
                prior_error if isinstance(prior_error, str) else "",
            )
        prior_paths = report.get("staging_cleanup_undeletable_paths", [])
        if isinstance(prior_paths, list) and all(isinstance(path, str) for path in prior_paths):
            prior_count = report.get("staging_cleanup_undeletable_count", len(prior_paths))
            prior_digest = report.get("staging_cleanup_undeletable_sha256")
            if not isinstance(prior_digest, str):
                prior_digest = hashlib.sha256(
                    json.dumps(prior_paths, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
        else:
            prior_count = None
            prior_digest = None
        if (
            prior_error == bounded_error
            and prior_kind == failure_kind
            and prior_paths == canonical_paths[:200]
            and prior_count == len(canonical_paths)
            and prior_digest == outcome_digest
        ):
            _remove_unreceipted_cleanup_reports(root, job.run_id, set(generation.output_paths))
            return

        _remove_unreceipted_cleanup_reports(root, job.run_id, set(generation.output_paths))
        attempts = report.get("staging_cleanup_attempts", 0)
        if type(attempts) is not int or attempts < 0:
            attempts = 0
        report["staging_cleanup_failure_kind"] = failure_kind
        report["staging_cleanup_error"] = bounded_error
        report["staging_cleanup_attempts"] = attempts + 1
        report["staging_cleanup_undeletable_paths"] = canonical_paths[:200]
        report["staging_cleanup_undeletable_count"] = len(canonical_paths)
        report["staging_cleanup_undeletable_sha256"] = outcome_digest
        report_text = json.dumps(
            _bounded_location_report(report), ensure_ascii=False, sort_keys=True,
            indent=2, allow_nan=False,
        ) + "\n"
        update_id = uuid.uuid4().hex
        new_report_relative = f"{cleanup_directory}/{update_id}/cleanup_report.json"
        root.make_dir(f"{cleanup_directory}/{update_id}")
        root.write_text(new_report_relative, report_text)

        output_paths = [
            path for path in generation.output_paths
            if path == build_report_relative
            or not path.replace("\\", "/").startswith(cleanup_prefix)
        ]
        if build_report_relative not in output_paths:
            output_paths.append(build_report_relative)
        output_paths.append(new_report_relative)
        hashes = {
            path: digest for path, digest in generation.output_hashes.items()
            if path == build_report_relative
            or not path.replace("\\", "/").startswith(cleanup_prefix)
        }
        hashes[new_report_relative] = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        settings["report_path"] = build_report_relative
        settings.pop("original_report_path", None)
        settings["cleanup_report_path"] = new_report_relative
        updated = GenerationRun.model_validate(generation.model_copy(update={
            "settings": settings,
            "output_paths": output_paths,
            "output_hashes": hashes,
        }).model_dump(mode="python"))
        store.save(updated, expected_version=token)
        _remove_unreceipted_cleanup_reports(root, job.run_id, set(updated.output_paths))


def _remove_unreceipted_cleanup_reports(
    root: ProjectRoot,
    run_id: str,
    receipted_paths: set[str],
) -> None:
    """Remove only unreceipted files and directories in a run's cleanup-report area."""
    relative = f"generations/{run_id}/cleanup-reports"
    directory = _project_path_no_reparse(root, relative)
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode) or _is_reparse_point(directory):
        raise ValueError("Location cleanup-report directory is not a real directory")

    def prune(parent: Path, parent_relative: str) -> None:
        with os.scandir(parent) as entries:
            for entry in entries:
                child = Path(entry.path)
                child_relative = f"{parent_relative}/{entry.name}"
                child_info = entry.stat(follow_symlinks=False)
                attributes = getattr(child_info, "st_file_attributes", 0)
                is_reparse = (
                    stat.S_ISLNK(child_info.st_mode)
                    or bool(attributes & _REPARSE_POINT_ATTRIBUTE)
                    or bool(getattr(child_info, "st_reparse_tag", 0))
                )
                is_directory = stat.S_ISDIR(child_info.st_mode) or bool(attributes & 0x10)
                if child_relative in receipted_paths:
                    continue
                if is_directory and not is_reparse and any(
                    path.replace("\\", "/").startswith(f"{child_relative}/")
                    for path in receipted_paths
                ):
                    prune(child, child_relative)
                else:
                    _safe_remove_tree(child)

    prune(directory, relative)


def recover_location_run_from_durable_artifacts(
    store: ProjectStore,
    job: Job,
    request: Any,
) -> bool:
    """Recover a Location run after its staging journal entry was already removed.

    The caller must have proven the job owner dead. If a matching journal entry still
    exists, return false so the staging sweep can retain its richer host logs.
    """
    root = store._root
    run_id = job.run_id
    location_id = getattr(request, "record_id", None)
    location_version = getattr(request, "record_version", None)
    payload = getattr(request, "payload", None)
    if (
        job.type != "location_build"
        or not isinstance(run_id, str)
        or not _SAFE_ID.fullmatch(run_id)
        or getattr(getattr(request, "kind", None), "value", None) != "location_build"
        or getattr(request, "binding", None) != "location"
        or not isinstance(location_id, str)
        or not _SAFE_ID.fullmatch(location_id)
        or type(location_version) is not int
        or location_version < 1
        or job.target_id != location_id
        or not isinstance(payload, dict)
        or payload.get("run_id") != run_id
    ):
        raise ValueError("recovered Location request does not match its job and run identity")

    entries = _read_staging_journal(root)
    if any(
        entry.get("job_id") == job.job_id or entry.get("run_id") == run_id
        for entry in entries
    ):
        return False

    try:
        existing = store.load(GenerationRun, run_id)
    except RecordNotFound:
        existing = None
    if existing is not None:
        if (
            existing.target_kind != "location"
            or existing.target_id != location_id
            or existing.target_version != location_version
        ):
            raise ValueError("recovered Location run_id maps to a different GenerationRun")
        return True

    report_relative = f"generations/{run_id}/report.json"
    log_relative = f"generations/{run_id}/build.log"
    report_path = _project_path_no_reparse(root, report_relative)
    log_path = _project_path_no_reparse(root, log_relative)
    report_info = _optional_regular_artifact_info(report_path)
    log_info = _optional_regular_artifact_info(log_path)
    if report_info is None and log_info is None:
        return False

    prior_report = _read_diagnostic_json(root, report_relative)
    input_hashes = prior_report.get("input_hashes") if isinstance(prior_report, dict) else None
    if not _valid_location_input_hashes(input_hashes):
        try:
            location = store.load(Location, location_id, version=location_version)
            from orchestrator.service.compose import location_build_input_hashes

            input_hashes = location_build_input_hashes(store, location)
        except Exception as exc:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"could not recover Location build input hashes from version {location_version}: {exc}",
                job_id=job.job_id,
                run_id=run_id,
                cause=exc,
            ) from exc
    entry = {
        "job_id": job.job_id,
        "run_id": run_id,
        "location_id": location_id,
        "location_version": location_version,
        "script_sha256": input_hashes["script"],
        "input_hashes": input_hashes,
    }
    _persist_recovered_location_run(
        root,
        job,
        entry,
        None,
        recovered_from_durable_artifacts=True,
    )
    return True


def _optional_regular_artifact_info(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"recovered Location artifact is not a regular single-link file: {path.name}")
    return info


def _valid_location_input_hashes(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if not isinstance(value.get("script"), str) or not re.fullmatch(r"[0-9a-f]{64}", value["script"]):
        return False
    return all(
        isinstance(key, str)
        and (key == "script" or re.fullmatch(r"asset:[A-Za-z0-9_-]{1,64}", key))
        and isinstance(digest, str)
        and bool(re.fullmatch(r"[0-9a-f]{64}", digest))
        for key, digest in value.items()
    )


def _read_diagnostic_json(root: ProjectRoot, relative: str) -> dict[str, Any] | None:
    try:
        path = _project_path_no_reparse(root, relative)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _TERMINAL_REPORT_LIMIT:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read_diagnostic_tail(root: ProjectRoot, relative: str) -> str:
    try:
        path = _project_path_no_reparse(root, relative)
    except (OSError, ValueError):
        return ""
    return _read_tail(path)


def _staging_request_matches(root: ProjectRoot, job_id: str, entry: dict[str, Any]) -> bool:
    if not _SAFE_ID.fullmatch(job_id):
        return False
    request = _read_diagnostic_json(root, f"state/jobs/requests/{job_id}.json")
    if request is None:
        return False
    payload = request.get("payload")
    return bool(
        request.get("schema_version") == 1
        and request.get("kind") == "location_build"
        and request.get("binding") == "location"
        and request.get("record_id") == entry.get("location_id")
        and request.get("record_version") == entry.get("location_version")
        and isinstance(payload, dict)
        and payload.get("run_id") == entry.get("run_id")
    )


def _project_path_no_reparse(root: ProjectRoot, relative: str) -> Path:
    """Resolve a project-relative path only after rejecting reparse-point components."""
    components = relative.replace("\\", "/").split("/")
    if not components or any(part in {"", ".", ".."} for part in components):
        raise ValueError(f"unsafe contained path {relative!r}")
    candidate = root.path
    partial: list[str] = []
    for component in components:
        partial.append(component)
        candidate = candidate / component
        if _is_reparse_point(candidate):
            raise ValueError(f"reparse point is not allowed in contained path {relative!r}")
    root.resolve(relative)
    return candidate


def _staging_entry_path(root: ProjectRoot, relative: str) -> Path:
    if not _STAGING_RELATIVE.fullmatch(relative):
        raise ValueError(f"unsafe staging journal path {relative!r}")
    parent = _project_path_no_reparse(root, "tmp/location-build-staging")
    target = parent / relative.rsplit("/", 1)[-1]
    if target.parent != parent:
        raise ValueError(f"staging journal target escaped its parent: {relative!r}")
    return target


def _is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    attributes = getattr(info, "st_file_attributes", 0)
    return (
        stat.S_ISLNK(info.st_mode)
        or bool(attributes & _REPARSE_POINT_ATTRIBUTE)
        or bool(getattr(info, "st_reparse_tag", 0))
    )


def _find_reparse_points(root: Path, *, limit: int = 256) -> list[Path]:
    """List author-folder reparse points without ever descending into one."""
    if _is_reparse_point(root):
        return [root]
    found: list[Path] = []
    pending = [root]
    scanned = 0
    while pending and len(found) < limit:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                scanned += 1
                if scanned > 100_000:
                    raise OSError("author folder reparse scan exceeded 100000 entries; build rejected")
                path = Path(entry.path)
                info = entry.stat(follow_symlinks=False)
                attributes = getattr(info, "st_file_attributes", 0)
                is_reparse = (
                    stat.S_ISLNK(info.st_mode)
                    or bool(attributes & _REPARSE_POINT_ATTRIBUTE)
                    or bool(getattr(info, "st_reparse_tag", 0))
                )
                if is_reparse:
                    found.append(path)
                elif stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                if len(found) >= limit:
                    break
    return found


class _StagingTreeRemovalError(OSError):
    def __init__(self, message: str, undeletable_paths: tuple[str, ...]) -> None:
        super().__init__(message)
        self.undeletable_paths = undeletable_paths


def _safe_remove_tree(path: Path) -> None:
    """Delete without following reparse points, continuing after individual failures."""
    pending = [(path, False)]
    failures: list[str] = []
    failure_paths: set[str] = set()
    failure_count = 0

    def record_failure(failed_path: Path, exc: OSError) -> None:
        nonlocal failure_count
        failure_count += 1
        try:
            failure_paths.add(failed_path.relative_to(path).as_posix())
        except ValueError:
            failure_paths.add(failed_path.name)
        if len(failures) < 16:
            failures.append(f"{failed_path}: {type(exc).__name__}: {exc}")

    def unlink_direct(current: Path) -> None:
        try:
            os.unlink(current)
        except FileNotFoundError:
            pass
        except OSError as exc:
            record_failure(current, exc)

    def remove_file(current: Path, info: os.stat_result, is_reparse: bool) -> None:
        try:
            os.unlink(current)
        except FileNotFoundError:
            return
        except PermissionError as exc:
            if is_reparse or not stat.S_ISREG(info.st_mode):
                record_failure(current, exc)
                return
            try:
                current_info = current.lstat()
            except FileNotFoundError:
                return
            except OSError as recheck_exc:
                record_failure(current, recheck_exc)
                return
            current_attributes = getattr(current_info, "st_file_attributes", 0)
            current_is_reparse = (
                stat.S_ISLNK(current_info.st_mode)
                or bool(current_attributes & _REPARSE_POINT_ATTRIBUTE)
                or bool(getattr(current_info, "st_reparse_tag", 0))
            )
            if current_is_reparse or not stat.S_ISREG(current_info.st_mode):
                record_failure(current, exc)
                return
            if current_info.st_nlink != 1:
                # Unlinking a hard link removes only this staging name. Never chmod its target.
                unlink_direct(current)
                return
            if not (current_attributes & _READONLY_ATTRIBUTE):
                record_failure(current, exc)
                return

            # Recheck no-follow metadata immediately before chmod; the entry may have changed
            # since the first lstat or the permission failure.
            try:
                chmod_info = current.lstat()
            except FileNotFoundError:
                return
            except OSError as recheck_exc:
                record_failure(current, recheck_exc)
                return
            chmod_attributes = getattr(chmod_info, "st_file_attributes", 0)
            chmod_is_reparse = (
                stat.S_ISLNK(chmod_info.st_mode)
                or bool(chmod_attributes & _REPARSE_POINT_ATTRIBUTE)
                or bool(getattr(chmod_info, "st_reparse_tag", 0))
            )
            if chmod_is_reparse or not stat.S_ISREG(chmod_info.st_mode):
                record_failure(current, exc)
                return
            if chmod_info.st_nlink != 1:
                unlink_direct(current)
                return
            if not (chmod_attributes & _READONLY_ATTRIBUTE):
                record_failure(current, exc)
                return
            try:
                # Only a regular, non-reparse, single-link file can have its read-only bit cleared.
                os.chmod(current, stat.S_IWRITE)
                os.unlink(current)
            except FileNotFoundError:
                return
            except OSError as retry_exc:
                record_failure(current, retry_exc)
        except OSError as exc:
            record_failure(current, exc)

    while pending:
        current, visited = pending.pop()
        if visited:
            try:
                os.rmdir(current)
            except FileNotFoundError:
                pass
            except OSError as exc:
                record_failure(current, exc)
            continue
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            record_failure(current, exc)
            continue
        attributes = getattr(info, "st_file_attributes", 0)
        is_reparse = (
            stat.S_ISLNK(info.st_mode)
            or bool(attributes & _REPARSE_POINT_ATTRIBUTE)
            or bool(getattr(info, "st_reparse_tag", 0))
        )
        is_directory = stat.S_ISDIR(info.st_mode) or bool(attributes & 0x10)
        if is_reparse:
            if is_directory:
                try:
                    os.rmdir(current)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    record_failure(current, exc)
            else:
                remove_file(current, info, is_reparse=True)
        elif is_directory:
            pending.append((current, True))
            children: list[Path] = []
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        children.append(Path(entry.path))
            except OSError as exc:
                record_failure(current, exc)
            pending.extend((child, False) for child in reversed(children))
        else:
            remove_file(current, info, is_reparse=False)

    if failure_count:
        details = "; ".join(failures)
        if failure_count > len(failures):
            details += f"; {failure_count - len(failures)} additional removal failure(s)"
        raise _StagingTreeRemovalError(
            _bounded(f"could not fully remove {path}: {details}", 4096),
            tuple(sorted(failure_paths)),
        )


def _copy_author_structure_blend(
    source: Path,
    author_root: Path,
    destination: Path,
    destination_root: ProjectRoot,
    destination_relative: str,
) -> None:
    """Open the single accepted author output without following links and copy it."""
    stream = _open_regular_file_no_follow(source, author_root)
    with stream:
        destination_root.write_stream(destination_relative, stream)
    copied = _project_path_no_reparse(destination_root, destination_relative)
    info = copied.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OSError("copied inspection input is not a regular single-link file")


def _open_regular_file_no_follow(path: Path, allowed_root: Path) -> BinaryIO:
    """Return a binary stream for one regular file after a no-follow, handle-based check."""
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        class _FileTime(ctypes.Structure):
            _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

        class _ByHandleFileInformation(ctypes.Structure):
            _fields_ = [
                ("attributes", wintypes.DWORD),
                ("creation", _FileTime),
                ("access", _FileTime),
                ("write", _FileTime),
                ("volume_serial", wintypes.DWORD),
                ("size_high", wintypes.DWORD),
                ("size_low", wintypes.DWORD),
                ("link_count", wintypes.DWORD),
                ("file_index_high", wintypes.DWORD),
                ("file_index_low", wintypes.DWORD),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
            ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.GetFileInformationByHandle.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_ByHandleFileInformation),
        ]
        kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
        kernel32.GetFinalPathNameByHandleW.argtypes = [
            wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
        ]
        kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        generic_read = 0x80000000
        file_read_attributes = 0x0080
        share_read = 0x00000001
        open_existing = 3
        open_reparse_point = 0x00200000
        sequential_scan = 0x08000000
        handle = kernel32.CreateFileW(
            str(path), generic_read | file_read_attributes, share_read,
            None, open_existing, open_reparse_point | sequential_scan, None,
        )
        invalid = wintypes.HANDLE(-1).value
        if handle == invalid:
            raise ctypes.WinError(ctypes.get_last_error())
        transferred = False
        try:
            information = _ByHandleFileInformation()
            if not kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
                raise ctypes.WinError(ctypes.get_last_error())
            if information.attributes & (_REPARSE_POINT_ATTRIBUTE | 0x10):
                raise OSError("Location author output is a reparse point or directory")
            if information.link_count != 1:
                raise OSError("Location author output has more than one hard link")
            size = 32768
            buffer = ctypes.create_unicode_buffer(size)
            length = kernel32.GetFinalPathNameByHandleW(handle, buffer, size, 0)
            if not length:
                raise ctypes.WinError(ctypes.get_last_error())
            if length >= size:
                buffer = ctypes.create_unicode_buffer(length + 1)
                length = kernel32.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0)
                if not length or length >= len(buffer):
                    raise ctypes.WinError(ctypes.get_last_error())
            final_name = buffer.value
            if final_name.startswith("\\\\?\\UNC\\"):
                final_name = "\\\\" + final_name[8:]
            elif final_name.startswith("\\\\?\\"):
                final_name = final_name[4:]
            final_norm = ntpath.normcase(ntpath.normpath(final_name))
            root_norm = ntpath.normcase(ntpath.normpath(str(allowed_root.resolve(strict=True))))
            if ntpath.commonpath((root_norm, final_norm)) != root_norm:
                raise OSError("Location author output final path is outside its author folder")
            expected_norm = ntpath.normcase(ntpath.normpath(str((allowed_root / path.name).resolve(strict=False))))
            if final_norm != expected_norm:
                raise OSError("Location author output final path does not identify structure.blend")
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            transferred = True
            stream = os.fdopen(fd, "rb")
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                stream.close()
                raise OSError("Location author output is not a regular single-link file")
            return stream
        finally:
            if not transferred:
                kernel32.CloseHandle(handle)

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("Location author output is not a regular single-link file")
        final_path = Path(f"/proc/self/fd/{fd}").resolve(strict=True) if Path(f"/proc/self/fd/{fd}").exists() else path.resolve(strict=True)
        root_resolved = allowed_root.resolve(strict=True)
        if not final_path.is_relative_to(root_resolved):
            raise OSError("Location author output final path is outside its author folder")
        if final_path != (root_resolved / path.name):
            raise OSError("Location author output final path does not identify structure.blend")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


class LocationBuildAdapter:
    """Run the agent author stage and trusted inspection in separate AppContainer processes."""

    def __init__(self, root: ProjectRoot, settings: Settings, *, store: ProjectStore | None = None) -> None:
        self.root = root
        self.settings = settings
        self.store = store or ProjectStore(root)
        self._control = PerJobWorkerControl("Blender Location build")
        self._run_lock = threading.Lock()

    @property
    def worker(self) -> PerJobWorkerControl:
        return self._control

    def build_managed(
        self,
        request: LocationBuildRequest,
        job: Job,
        *,
        queue: JobQueue,
        cancel: Callable[[], bool] | None = None,
    ) -> LocationBuildResult:
        request = LocationBuildRequest.model_validate(request.model_dump(mode="python"))
        if not self._run_lock.acquire(blocking=False):
            raise self._error(
                JobErrorKind.WORKER_UNREACHABLE,
                f"a Location build is already active (run_id {request.run_id!r})",
                job,
            )

        identity: AppContainerIdentity | None = None
        process: AppContainerProcess | None = None
        attempt = None
        stage_rel: str | None = None
        stage_root: ProjectRoot | None = None
        report_directory_owned = False
        run_rel = f"generations/{request.run_id}"
        report_rel = f"{run_rel}/report.json"
        log_rel = f"{run_rel}/build.log"
        script_hash: str | None = None
        input_hashes: dict[str, str] = {}
        phase = "preflight"
        inspector_report: dict[str, Any] = {}
        author_stdout = author_stderr = inspect_stdout = inspect_stderr = ""
        report: dict[str, Any] = {
            "schema_version": 1,
            "success": False,
            "failure_phase": phase,
            "location_id": request.location_id,
            "location_version": request.location_version,
            "run_id": request.run_id,
            "objects": [], "lights": [], "materials": [],
            "overall_bounds": None, "content_bounds": None, "previews": [],
            "opened_structure": False,
            "author_folder_reparse_policy": _AUTHOR_REPARSE_POLICY,
            "author_folder_reparse_found": None,
        }
        cpu_preview = bool(job.resource_metrics.get("gpu_cpu_fallback", 0.0))
        preview_paths: list[str] = []
        expected_blend_path = f"{run_rel}/structure.blend"
        result: LocationBuildResult | None = None
        try:
            if (
                queue.root.path != self.root.path
                or queue.lease.worker is not self.worker
                or queue.settings is not self.settings
            ):
                raise ValueError("queue must share the Location build ProjectRoot, settings, and worker lease")
            if request.run_id != job.run_id or request.location_id != job.target_id:
                raise self._error(JobErrorKind.INVALID_MANIFEST, "Location build request does not match its job", job)
            location = self._load_location(request)
            script_bytes = location.build_script.encode("utf-8")
            script_hash = hashlib.sha256(script_bytes).hexdigest()
            input_hashes = {"script": script_hash}
            if self.root.resolve(run_rel).exists():
                raise self._error(
                    JobErrorKind.INVALID_MANIFEST,
                    f"Location build run {request.run_id!r} already has output files; "
                    "Location builds are single-attempt, so submit a new run with a new run_id",
                    job,
                )
            self.root.make_dir(run_rel)
            report_directory_owned = True
            self.root.make_dir(f"{run_rel}/previews")
            staged_asset_sources: dict[str, tuple[Path, str]] = {}
            for asset_id in sorted(location.structure_asset_ids):
                asset = self._load_asset(asset_id, job)
                source_path = self.root.resolve(asset.file_path or "")
                if source_path.is_symlink() or not source_path.is_file() or source_path.stat().st_nlink > 1:
                    raise self._error(JobErrorKind.INVALID_MANIFEST, f"structure Asset {asset_id!r} file is missing or unsafe", job)
                digest = _sha256(source_path)
                if not asset.checksum or digest != asset.checksum:
                    raise self._error(
                        JobErrorKind.CORRUPT_ARTIFACT,
                        f"declared structure Asset {asset_id!r} does not match its registered checksum",
                        job,
                    )
                input_hashes[f"asset:{asset_id}"] = digest
                staged_asset_sources[asset_id] = (source_path, asset.file_path or "")

            identity = ensure_appcontainer_profile(self.settings.location_sandbox.profile_name)
            profile_cache_path = prepare_profile_caches(self.settings.location_sandbox.profile_name)
            _sweep_stale_staging(self.root)
            with _location_staging_lock(self.root):
                stage_rel = _register_staging(self.root, {
                    "job_id": job.job_id,
                    "run_id": request.run_id,
                    "location_id": request.location_id,
                    "location_version": request.location_version,
                    "script_sha256": script_hash,
                    "input_hashes": input_hashes,
                }, lock_held=True)
            stage_root = ProjectRoot(self.root.resolve(stage_rel))
            for directory in (
                "input", "input/assets", "work", "work/author", "work/author/config",
                "work/author/config/scripts", "work/author/config/datafiles", "work/author/config/extensions",
                "work/author/temp", "work/author/cache", "work/author/localappdata",
                "work/inspection", "work/inspection/config",
                "work/inspection/config/scripts", "work/inspection/config/datafiles",
                "work/inspection/config/extensions", "work/inspection/temp", "work/inspection/cache",
                "work/inspection/localappdata",
                "work/inspection/previews",
                "work/hostlogs",
            ):
                stage_root.make_dir(directory)
            stage_root.write_bytes("input/structure_script.py", script_bytes)
            stage_root.write_bytes("input/location_worker.py", Path(__file__).with_name("location_worker.py").read_bytes())
            stage_root.write_bytes("input/location_inspector.py", Path(__file__).with_name("location_inspector.py").read_bytes())
            stage_root.write_bytes("input/location_safety.py", Path(__file__).with_name("location_safety.py").read_bytes())

            staged_assets: dict[str, str] = {}
            for asset_id, (source_path, source_relative) in staged_asset_sources.items():
                suffix = Path(source_relative).suffix.lower()
                if not re.fullmatch(r"\.[a-z0-9]{1,12}", suffix):
                    suffix = ".asset"
                relative = f"input/assets/{asset_id}{suffix}"
                with source_path.open("rb") as source:
                    stage_root.write_stream(relative, source)
                staged_assets[asset_id] = str(stage_root.resolve(relative))
            stage_root.write_text("input/shotwright_location.py", self._asset_helper_source(staged_assets))

            author_dir = str(stage_root.resolve("work/author"))
            author_blend = stage_root.resolve("work/author/structure.blend")
            inspection_dir = str(stage_root.resolve("work/inspection"))
            input_dir = str(stage_root.resolve("input"))
            inspection_input_dir = stage_root.path / "work" / "inspection_input"
            inspection_blend = inspection_input_dir / "structure.blend"
            custom_views = [view.model_dump(mode="json") for view in request.preview_views]
            view_count = len(custom_views) if custom_views else 5
            staged_preview_paths = [
                str(stage_root.resolve(f"work/inspection/previews/view_{index:02d}.png"))
                for index in range(1, view_count + 1)
            ]
            flat_plan_path = str(stage_root.resolve("work/inspection/previews/plan_flatlit.png"))
            author_payload = {
                "seed": int.from_bytes(hashlib.sha256(
                    json.dumps(input_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).digest()[:4], "big"),
                "input_dir": input_dir,
                "author_dir": author_dir,
                "script_path": str(stage_root.resolve("input/structure_script.py")),
                "temp_dir": str(stage_root.resolve("work/author/temp")),
                "blend_path": str(author_blend),
            }
            stage_root.write_text("input/author_payload.json", json.dumps(author_payload, sort_keys=True, indent=2))
            inspection_payload = {
                "inspection_dir": inspection_dir,
                "temp_dir": str(stage_root.resolve("work/inspection/temp")),
                "blend_path": str(inspection_blend),
                "report_path": str(stage_root.resolve("work/inspection/report.json")),
                "preview_paths": staged_preview_paths,
                "flat_plan_path": flat_plan_path,
                "preview_views": custom_views,
                "cpu_preview": cpu_preview,
                "author_folder_reparse_found": False,
                "project_root": str(self.root.path),
            }
            stage_root.write_text("input/inspection_payload.json", json.dumps(inspection_payload, sort_keys=True, indent=2))

            check_blender_appcontainer_readiness(self.settings.binaries.blender_exe)
            author_environment = self._sandbox_environment(
                stage_root=stage_root,
                cache_path=stage_root.resolve("work/author/cache"),
                phase="author",
            )

            grant_run_access(stage_root.resolve("input"), identity.sid_text, writable=False)
            grant_run_access(stage_root.resolve("work/author"), identity.sid_text, writable=True)
            phase = "author_run"
            report["failure_phase"] = phase
            author_stdout_path = stage_root.resolve("work/hostlogs/author.stdout.log")
            author_stderr_path = stage_root.resolve("work/hostlogs/author.stderr.log")
            author_argv = self._blender_command(
                stage_root.resolve("input/location_worker.py"),
                stage_root.resolve("input/author_payload.json"),
            )
            exit_author = self._run_phase(
                author_argv, stage_root.resolve("work/author"), author_environment,
                author_stdout_path, author_stderr_path, identity, queue, job, cancel,
                progress_range=(0.10, 0.50),
                profile_name=self.settings.location_sandbox.profile_name,
                profile_cache_path=profile_cache_path,
                stage_root=stage_root,
                phase="author",
            )
            job.progress = max(job.progress, 0.50)
            author_stdout, author_stderr = _read_tail(author_stdout_path), _read_tail(author_stderr_path)
            report["author_exit_code"] = exit_author
            if exit_author != 0:
                error = "Location author script failed inside Blender"
                if author_stderr.strip():
                    error += ": " + _bounded(author_stderr.strip(), _TERMINAL_MESSAGE_LIMIT - len(error) - 2)
                raise self._error(JobErrorKind.INTERNAL, error, job)
            # Reuse the pre-authoring path; do not resolve through anything the
            # author process may have placed in its writable tree.
            author_folder = Path(author_dir)
            try:
                reparse_points = _find_reparse_points(author_folder)
            except OSError as scan_error:
                report["author_folder_reparse_found"] = None
                report["author_folder_reparse_scan_error"] = _bounded(str(scan_error), _TERMINAL_MESSAGE_LIMIT)
                raise self._error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "could not verify the Location author folder for reparse points; build rejected",
                    job,
                    cause=scan_error,
                ) from scan_error
            report["author_folder_reparse_found"] = bool(reparse_points)
            report["author_folder_reparse_paths"] = [
                str(path.relative_to(author_folder)).replace("\\", "/")
                for path in reparse_points[:32]
            ]
            if reparse_points:
                report["author_folder_reparse_rejected"] = True
                raise self._error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "Location author folder contained a reparse point; build rejected",
                    job,
                )

            if not author_blend.exists():
                raise self._error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "Location author stage did not create a regular, single-link structure.blend",
                    job,
                )
            stage_root.make_dir("work/inspection_input")
            _copy_author_structure_blend(
                author_blend,
                author_folder,
                inspection_blend,
                stage_root,
                "work/inspection_input/structure.blend",
            )
            grant_run_access(inspection_input_dir, identity.sid_text, writable=False)
            # The host has copied the sole accepted author output. Delete the author tree
            # without following any reparse points; its ACL is never changed after authoring.
            _safe_remove_tree(author_folder)
            grant_run_access(stage_root.resolve("work/inspection"), identity.sid_text, writable=True)
            inspection_environment = self._sandbox_environment(
                stage_root=stage_root,
                cache_path=stage_root.resolve("work/inspection/cache"),
                phase="inspection",
            )
            phase = "inspection_run"
            report["failure_phase"] = phase
            inspect_stdout_path = stage_root.resolve("work/hostlogs/inspection.stdout.log")
            inspect_stderr_path = stage_root.resolve("work/hostlogs/inspection.stderr.log")
            inspect_argv = self._blender_command(
                stage_root.resolve("input/location_inspector.py"),
                stage_root.resolve("input/inspection_payload.json"),
            )
            job.progress = max(job.progress, 0.55)
            exit_inspect = self._run_phase(
                inspect_argv, stage_root.resolve("work/inspection"), inspection_environment,
                inspect_stdout_path, inspect_stderr_path, identity, queue, job, cancel,
                progress_range=(0.60, 0.95),
                profile_name=self.settings.location_sandbox.profile_name,
                profile_cache_path=profile_cache_path,
                stage_root=stage_root,
                phase="inspection",
            )
            job.progress = max(job.progress, 0.95)
            inspect_stdout, inspect_stderr = _read_tail(inspect_stdout_path), _read_tail(inspect_stderr_path)
            inspector_report = self._read_inspection_report(stage_root, job)
            if inspector_report:
                report = inspector_report
            if cpu_preview:
                warning = "Location structure previews rendered on CPU because GPU admission/measurement was unavailable."
                report["preview_render_device"] = "CPU"
                warnings = report.get("warnings")
                if not isinstance(warnings, list):
                    warnings = []
                    report["warnings"] = warnings
                if warning not in warnings:
                    warnings.append(warning)
            report["author_folder_reparse_policy"] = _AUTHOR_REPARSE_POLICY
            report.setdefault("author_folder_reparse_found", False)
            report.setdefault("author_folder_reparse_rejected", False)
            report["worker_report_available"] = bool(inspector_report)
            report["author_exit_code"] = exit_author
            report["inspection_exit_code"] = exit_inspect
            report["failure_phase"] = report.get("failure_phase") or phase
            if self._cancelled(cancel):
                raise self._error(JobErrorKind.CANCELLED, "Location build cancelled after trusted inspection", job)

            report_rel = f"{run_rel}/report.json"
            log_rel = f"{run_rel}/build.log"
            error_kind: JobErrorKind | None = None
            error_message = None
            previews_to_copy: list[tuple[str, str, dict[str, Any]]] = []
            reported_previews = report.get("previews") if isinstance(report.get("previews"), list) else []
            by_staged_path = {
                item.get("path"): item for item in reported_previews if isinstance(item, dict)
            }
            for index, staged_path in enumerate(staged_preview_paths, start=1):
                staged_relative = f"work/inspection/previews/view_{index:02d}.png"
                try:
                    staged_file = _project_path_no_reparse(stage_root, staged_relative)
                    staged_info = staged_file.lstat()
                except (OSError, ValueError):
                    continue
                if not stat.S_ISREG(staged_info.st_mode) or staged_info.st_nlink != 1:
                    continue
                _validate_preview_png(staged_file, job)
                output_relative = f"{run_rel}/previews/view_{index:02d}.png"
                metadata = by_staged_path.get(staged_path, {})
                metadata.update({"path": output_relative, "sha256": _sha256(staged_file)})
                previews_to_copy.append((staged_relative, output_relative, metadata))
            try:
                flat_plan_file = _project_path_no_reparse(stage_root, "work/inspection/previews/plan_flatlit.png")
                flat_plan_info = flat_plan_file.lstat()
            except (OSError, ValueError):
                flat_plan_info = None
                flat_plan_file = None
            if flat_plan_file is not None and stat.S_ISREG(flat_plan_info.st_mode) and flat_plan_info.st_nlink == 1:
                _validate_preview_png(flat_plan_file, job)
                flat_relative = f"{run_rel}/previews/plan_flatlit.png"
                metadata = next((item for item in reported_previews if isinstance(item, dict) and item.get("name") == "plan_flatlit"), {})
                metadata.update({"path": flat_relative, "sha256": _sha256(flat_plan_file)})
                previews_to_copy.append(("work/inspection/previews/plan_flatlit.png", flat_relative, metadata))

            inspect_success = bool(
                exit_inspect == 0
                and report.get("success") is True
                and report.get("opened_structure") is True
                and report.get("author_folder_reparse_found") is False
            )
            staged_blend = inspection_blend
            blend_hash: str | None = None
            if inspect_success:
                blend_info = staged_blend.lstat()
                if _is_reparse_point(staged_blend) or not stat.S_ISREG(blend_info.st_mode) or blend_info.st_nlink != 1:
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "inspected structure.blend is no longer a regular file", job)
                blend_hash = _sha256(staged_blend)
                inspector_hash = report.get("structure_blend_sha256")
                if inspector_hash != blend_hash:
                    raise self._error(
                        JobErrorKind.CORRUPT_ARTIFACT,
                        "trusted inspection report hash does not match the authored structure.blend",
                        job,
                    )
            success = bool(inspect_success and len(previews_to_copy) == view_count + 1 and blend_hash)
            if not inspect_success:
                error_kind = (
                    JobErrorKind.INTERNAL
                    if report.get("rejections") or exit_inspect != 0
                    else JobErrorKind.CORRUPT_ARTIFACT
                )
                error_message = str(report.get("error") or "trusted Location inspection did not accept the structure")
            elif not success:
                error_kind = JobErrorKind.CORRUPT_ARTIFACT
                error_message = "trusted Location inspection did not produce every complete preview image"

            for staged_relative, output_relative, _metadata in previews_to_copy:
                _copy_contained(stage_root, staged_relative, self.root, output_relative)
                preview_paths.append(output_relative)
            if success:
                _copy_contained(stage_root, "work/inspection_input/structure.blend", self.root, expected_blend_path)

            stdout_tail = _bounded(_combined_logs(author_stdout, inspect_stdout), _LOG_TAIL_BYTES)
            stderr_tail = _bounded(_combined_logs(author_stderr, inspect_stderr), _LOG_TAIL_BYTES)
            report.update({
                "success": success,
                "warnings": list(job.warnings),
                "failure_kind": error_kind.value if error_kind else None,
                "error": error_message or report.get("error"),
                "exit_code": exit_inspect,
                "author_exit_code": exit_author,
                "inspection_exit_code": exit_inspect,
                "location_id": request.location_id,
                "location_version": request.location_version,
                "run_id": request.run_id,
                "script_sha256": script_hash,
                "input_hashes": input_hashes,
                "structure_blend_path": expected_blend_path if success else None,
                "structure_blend_sha256": blend_hash if success else None,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
                "author_stdout_tail": author_stdout,
                "author_stderr_tail": author_stderr,
                "inspection_stdout_tail": inspect_stdout,
                "inspection_stderr_tail": inspect_stderr,
                "traceback": report.get("traceback"),
                "previews": [item[2] for item in previews_to_copy],
                "current_at_completion": self._current_location_version(request.location_id) == request.location_version,
                "seed": author_payload["seed"],
            })
            report["failure_phase"] = None if success else report.get("failure_phase") or phase
            if not success:
                report = _bounded_location_report(report)
            self.root.write_text(report_rel, json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
            self.root.write_text(log_rel, _combined_log(author_stdout, author_stderr, inspect_stdout, inspect_stderr))
            result = LocationBuildResult(
                success=success,
                location_id=request.location_id,
                location_version=request.location_version,
                run_id=request.run_id,
                script_sha256=script_hash,
                input_hashes=input_hashes,
                blend_path=expected_blend_path if success else "",
                report_path=report_rel,
                preview_paths=tuple(preview_paths),
                log_path=log_rel,
                exit_code=exit_inspect,
                stdout_tail=stdout_tail,
                stderr_tail=stderr_tail,
                traceback=report.get("traceback"),
                report=report,
                error_kind=error_kind.value if error_kind else None,
                error_message=error_message,
                staging_relative=stage_rel,
            )
            if success:
                job.progress = 1.0
            return result
        except JobError as exc:
            if report_directory_owned and script_hash is not None:
                result = self._persist_exception_report(
                    exc, request, job, stage_root, report, report_rel, log_rel,
                    script_hash, input_hashes, phase,
                    author_stdout, author_stderr, inspect_stdout, inspect_stderr,
                    preview_paths, stage_rel,
                )
                setattr(exc, "location_build_result", result)
            raise
        except RecordNotFound as exc:
            mapped = self._error(JobErrorKind.INVALID_MANIFEST, str(exc), job, cause=exc)
            if report_directory_owned and script_hash is not None:
                result = self._persist_exception_report(
                    mapped, request, job, stage_root, report, report_rel, log_rel,
                    script_hash, input_hashes, phase,
                    author_stdout, author_stderr, inspect_stdout, inspect_stderr,
                    preview_paths, stage_rel,
                )
                setattr(mapped, "location_build_result", result)
            raise mapped from exc
        except OSError as exc:
            kind = JobErrorKind.DISK_EXHAUSTED if getattr(exc, "errno", None) == 28 else JobErrorKind.WORKER_UNREACHABLE
            mapped = self._error(kind, f"Location build adapter I/O failed: {exc}", job, cause=exc)
            if report_directory_owned and script_hash is not None:
                result = self._persist_exception_report(
                    mapped, request, job, stage_root, report, report_rel, log_rel,
                    script_hash, input_hashes, phase,
                    author_stdout, author_stderr, inspect_stdout, inspect_stderr,
                    preview_paths, stage_rel,
                )
                setattr(mapped, "location_build_result", result)
            raise mapped from exc
        except Exception as exc:
            mapped = JobError.from_exception(exc, job_id=job.job_id, run_id=job.run_id)
            if report_directory_owned and script_hash is not None:
                result = self._persist_exception_report(
                    mapped, request, job, stage_root, report, report_rel, log_rel,
                    script_hash, input_hashes, phase,
                    author_stdout, author_stderr, inspect_stdout, inspect_stderr,
                    preview_paths, stage_rel,
                )
                setattr(mapped, "location_build_result", result)
            raise mapped from exc
        finally:
            if process is not None:
                if process.poll() is None:
                    self._control.terminate()
                process.close()
            if attempt is not None:
                attempt.finished.set()
            if identity is not None:
                identity.close()
            self._run_lock.release()

    def _run_phase(
        self,
        argv: list[str],
        cwd: Path,
        environment: dict[str, str],
        stdout_path: Path,
        stderr_path: Path,
        identity: AppContainerIdentity,
        queue: JobQueue,
        job: Job,
        cancel: Callable[[], bool] | None,
        deadline: float | None = None,
        *,
        profile_name: str,
        profile_cache_path: Path,
        stage_root: ProjectRoot,
        phase: str,
        progress_range: tuple[float, float] | None = None,
    ) -> int:
        del deadline
        attempt = self._control.begin()
        cpu_preview = bool(job.resource_metrics.get("gpu_cpu_fallback", 0.0))
        process: AppContainerProcess | None = None
        if progress_range is not None:
            start_progress, end_progress = progress_range
            job.progress = max(job.progress, start_progress)
        else:
            start_progress, end_progress = 0.0, 0.0

        def check_disk_reserve() -> None:
            minimum_gib = float(self.settings.resources.min_free_disk_gb)
            volumes: dict[str, tuple[str, Path]] = {}
            for label, path in (
                ("Location staging", stage_root.path),
                ("AppContainer profile", profile_cache_path),
            ):
                drive = path.drive.casefold() if path.drive else str(path.anchor).casefold()
                volumes.setdefault(drive, (label, path))
            for label, path in volumes.values():
                try:
                    available_gib = shutil.disk_usage(path).free / (1024**3)
                except OSError as exc:
                    raise self._error(
                        JobErrorKind.WORKER_UNREACHABLE,
                        f"could not monitor free disk space for {label}: {exc}",
                        job,
                        cause=exc,
                    ) from exc
                if available_gib < minimum_gib:
                    raise self._error(
                        JobErrorKind.DISK_EXHAUSTED,
                        f"Location build stopped because free disk space on the {label} volume fell below "
                        f"the configured minimum of {minimum_gib:g} GiB (available {available_gib:.2f} GiB)",
                        job,
                    )

        try:
            try:
                check_disk_reserve()
                process = self._control.launch(
                    attempt,
                    lambda: launch_appcontainer_process(
                        argv,
                        profile_sid=identity.sid_handle,
                        cwd=cwd,
                        environment=environment,
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                    ),
                    lease_owned=lambda: cpu_preview or bool(queue.lease._owned),
                    cancelled=lambda: self._cancelled(cancel),
                )
            except JobError:
                raise
            except Exception as exc:
                raise self._error(
                    JobErrorKind.WORKER_UNREACHABLE,
                    f"AppContainer Blender process launch failed: {exc}", job, cause=exc,
                ) from exc
            last_progress_tick = time.monotonic()
            while process.poll() is None:
                try:
                    check_disk_reserve()
                except JobError:
                    self._control.terminate()
                    raise
                if self._cancelled(cancel) or attempt.stopped:
                    self._control.terminate()
                    raise self._error(JobErrorKind.CANCELLED, "Location build cancelled", job)
                if not cpu_preview and not queue.lease._owned:
                    self._control.terminate()
                    raise self._error(JobErrorKind.CANCELLED, "GPU lease was lost during Location build", job)
                if progress_range is not None:
                    now_tick = time.monotonic()
                    if now_tick - last_progress_tick >= 1.0:
                        cap = max(start_progress, end_progress - 0.02)
                        step = max(0.01, (end_progress - start_progress) / 20.0)
                        job.progress = max(job.progress, min(cap, job.progress + step))
                        last_progress_tick = now_tick
                time.sleep(0.1)
            if progress_range is not None:
                job.progress = max(job.progress, end_progress)
            return process.wait()
        finally:
            primary_error = sys.exc_info()[1]
            cleanup_errors: list[BaseException] = []
            tree_stopped = True
            cache_warnings: list[str] = []
            try:
                if process is not None:
                    tree_stopped = self._control.terminate()
                    process.close()
                    if process.poll() is None:
                        try:
                            process.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            tree_stopped = False
                    if process.poll() is None:
                        tree_stopped = False
            except BaseException as cleanup_error:
                tree_stopped = False
                cleanup_errors.append(cleanup_error)
            if not tree_stopped:
                cleanup_errors.append(self._error(
                        JobErrorKind.WORKER_UNREACHABLE,
                        "Location Blender process tree did not stop; persistent profile caches were retained",
                        job,
                    ))
            else:
                phase_root = stage_root.resolve(f"work/{phase}")
                for cache_name in ("cache", "localappdata"):
                    cache_dir = phase_root / cache_name
                    for delay in (0.0, 0.05, 0.1, 0.2):
                        if delay > 0:
                            time.sleep(delay)
                        try:
                            _safe_remove_tree(cache_dir)
                            break
                        except _StagingTreeRemovalError as remove_exc:
                            if delay >= 0.2:
                                msg = f"Left locked {phase} {cache_name} entry after sandbox exit: {remove_exc}"
                                if msg not in cache_warnings:
                                    cache_warnings.append(msg)
                                break
                        except BaseException as cleanup_error:
                            cleanup_errors.append(cleanup_error)
                            break
                try:
                    with collect_profile_cache_warnings(cache_warnings):
                        prepare_profile_caches(profile_name)
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            for warning in cache_warnings:
                if warning not in job.warnings:
                    job.warnings.append(warning)
            try:
                if cleanup_errors:
                    if primary_error is None:
                        first_error = cleanup_errors.pop(0)
                        for secondary_error in cleanup_errors:
                            first_error.add_note(
                                "another Location cleanup action failed: "
                                f"{type(secondary_error).__name__}: {secondary_error}"
                            )
                        raise first_error
                    for cleanup_error in cleanup_errors:
                        primary_error.add_note(
                            "Location cache cleanup also failed: "
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
            finally:
                attempt.finished.set()

    def _persist_exception_report(
        self,
        error: JobError,
        request: LocationBuildRequest,
        job: Job,
        stage_root: ProjectRoot | None,
        prior_report: dict[str, Any],
        report_rel: str,
        log_rel: str,
        script_hash: str,
        input_hashes: dict[str, str],
        phase: str,
        author_stdout: str,
        author_stderr: str,
        inspect_stdout: str,
        inspect_stderr: str,
        preview_paths: list[str],
        staging_relative: str | None,
    ) -> LocationBuildResult:
        tails = {
            "author_stdout_tail": author_stdout or (
                _read_tail(stage_root.resolve("work/hostlogs/author.stdout.log")) if stage_root else ""
            ),
            "author_stderr_tail": author_stderr or (
                _read_tail(stage_root.resolve("work/hostlogs/author.stderr.log")) if stage_root else ""
            ),
            "inspection_stdout_tail": inspect_stdout or (
                _read_tail(stage_root.resolve("work/hostlogs/inspection.stdout.log")) if stage_root else ""
            ),
            "inspection_stderr_tail": inspect_stderr or (
                _read_tail(stage_root.resolve("work/hostlogs/inspection.stderr.log")) if stage_root else ""
            ),
        }
        stdout_tail = _bounded(_combined_logs(tails["author_stdout_tail"], tails["inspection_stdout_tail"]), _LOG_TAIL_BYTES)
        stderr_tail = _bounded(_combined_logs(tails["author_stderr_tail"], tails["inspection_stderr_tail"]), _LOG_TAIL_BYTES)
        report = dict(prior_report)
        report.update({
            "success": False,
            "failure_phase": phase,
            "failure_kind": error.kind.value,
            "error": _bounded(error.message, _TERMINAL_MESSAGE_LIMIT),
            "exit_code": None,
            "location_id": request.location_id,
            "location_version": request.location_version,
            "run_id": request.run_id,
            "script_sha256": script_hash,
            "input_hashes": input_hashes,
            "structure_blend_path": None,
            "structure_blend_sha256": None,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
            **tails,
            "traceback": report.get("traceback") or "".join(traceback.format_exception(error))[-16384:] or None,
            "terminal_error_kind": error.kind.value,
            "terminal_error_message": _bounded(error.message, _TERMINAL_MESSAGE_LIMIT),
        })
        report = _bounded_location_report(report)
        self.root.make_dir(f"generations/{request.run_id}")
        log_text = _combined_log(
            tails["author_stdout_tail"], tails["author_stderr_tail"],
            tails["inspection_stdout_tail"], tails["inspection_stderr_tail"],
        )
        self.root.write_text(report_rel, json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
        self.root.write_text(log_rel, log_text)
        return LocationBuildResult(
            success=False,
            location_id=request.location_id,
            location_version=request.location_version,
            run_id=request.run_id,
            script_sha256=script_hash,
            input_hashes=dict(input_hashes),
            blend_path="",
            report_path=report_rel,
            preview_paths=tuple(preview_paths),
            log_path=log_rel,
            exit_code=None,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            traceback=report.get("traceback"),
            report=report,
            error_kind=error.kind.value,
            error_message=error.message,
            staging_relative=staging_relative,
        )

    def _blender_command(self, script_path: Path, payload_path: Path) -> list[str]:
        return [
            str(self.settings.binaries.blender_exe), "--background", "--factory-startup",
            "--disable-autoexec", "--python-exit-code", "1", "--python", str(script_path),
            "--", str(payload_path),
        ]

    def _load_location(self, request: LocationBuildRequest) -> Location:
        try:
            location = self.store.load(Location, request.location_id, version=request.location_version)
        except RecordNotFound as exc:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location {request.location_id!r} version {request.location_version} does not exist",
                cause=exc,
            ) from exc
        if location.location_id != request.location_id or location.version != request.location_version:
            raise JobError(JobErrorKind.INVALID_MANIFEST, "Location identity does not match the build request")
        return location

    def _load_asset(self, asset_id: str, job: Job) -> Asset:
        try:
            asset = self.store.load(Asset, asset_id)
        except RecordNotFound as exc:
            raise self._error(JobErrorKind.INVALID_MANIFEST, f"Location structure references missing Asset {asset_id!r}", job, cause=exc) from exc
        if asset.type not in {"model", "geometry", "mesh", "texture", "hdri"}:
            raise self._error(JobErrorKind.INVALID_MANIFEST, f"Asset {asset_id!r} is not a permitted structure input", job)
        if not asset.file_path or not asset.checksum:
            raise self._error(JobErrorKind.INVALID_MANIFEST, f"structure Asset {asset_id!r} lacks a registered file and checksum", job)
        return asset

    def _current_location_version(self, location_id: str) -> int | None:
        try:
            return self.store.load(Location, location_id).version
        except RecordNotFound:
            return None

    @staticmethod
    def _asset_helper_source(paths: dict[str, str]) -> str:
        return (
            "# Shotwright supplies only the registered structure assets and optional room envelopes.\n"
            f"_ASSET_PATHS = {paths!r}\n"
            "_INTERIOR_REGIONS_PROPERTY = 'shotwright_interior_regions_json'\n"
            "def asset_path(asset_id):\n"
            "    try:\n"
            "        return _ASSET_PATHS[asset_id]\n"
            "    except KeyError as exc:\n"
            "        raise ValueError('asset is not declared in structure_asset_ids: %r' % (asset_id,)) from exc\n"
            "def declare_interior_region(region_id, xy_min_m, xy_max_m, floor_z_m, ceiling_z_m):\n"
            "    import bpy, json, math, re\n"
            "    if not isinstance(region_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', region_id):\n"
            "        raise ValueError('interior region id must match [A-Za-z0-9_-]{1,64}')\n"
            "    def number(value, label):\n"
            "        if isinstance(value, bool) or not isinstance(value, (int, float)):\n"
            "            raise ValueError(label + ' must be a finite number of metres')\n"
            "        result = float(value)\n"
            "        if not math.isfinite(result):\n"
            "            raise ValueError(label + ' must be a finite number of metres')\n"
            "        return result\n"
            "    def point(value, label):\n"
            "        if not isinstance(value, (tuple, list)) or len(value) != 2:\n"
            "            raise ValueError(label + ' must contain exactly [x, y] in metres')\n"
            "        return [number(value[0], label + '[0]'), number(value[1], label + '[1]')]\n"
            "    low = point(xy_min_m, 'xy_min_m')\n"
            "    high = point(xy_max_m, 'xy_max_m')\n"
            "    if any(low[axis] >= high[axis] for axis in range(2)):\n"
            "        raise ValueError('xy_min_m must be strictly below xy_max_m on both axes')\n"
            "    floor = number(floor_z_m, 'floor_z_m')\n"
            "    ceiling = number(ceiling_z_m, 'ceiling_z_m')\n"
            "    if floor >= ceiling:\n"
            "        raise ValueError('floor_z_m must be below ceiling_z_m')\n"
            "    region = {'id': region_id, 'xy_min_m': low, 'xy_max_m': high,\n"
            "              'floor_z_m': floor, 'ceiling_z_m': ceiling}\n"
            "    scene = bpy.context.scene\n"
            "    raw = scene.get(_INTERIOR_REGIONS_PROPERTY)\n"
            "    if raw is None:\n"
            "        regions = []\n"
            "    else:\n"
            "        try:\n"
            "            data = json.loads(raw)\n"
            "        except (TypeError, json.JSONDecodeError) as exc:\n"
            "            raise ValueError('existing interior region data is malformed') from exc\n"
            "        if not isinstance(data, dict) or data.get('schema_version') != 1 or not isinstance(data.get('regions'), list):\n"
            "            raise ValueError('existing interior region data has an unsupported schema')\n"
            "        regions = data['regions']\n"
            "    if any(isinstance(item, dict) and item.get('id') == region_id for item in regions):\n"
            "        raise ValueError('interior region ids must be unique: %r' % region_id)\n"
            "    regions.append(region)\n"
            "    regions.sort(key=lambda item: item['id'])\n"
            "    encoded = json.dumps(\n"
            "        {'schema_version': 1, 'regions': regions}, sort_keys=True,\n"
            "        separators=(',', ':'), allow_nan=False)\n"
            "    if len(encoded.encode('utf-8')) > 64 * 1024:\n"
            "        raise ValueError('Location interior region JSON exceeds 64 KiB')\n"
            "    scene[_INTERIOR_REGIONS_PROPERTY] = encoded\n"
            "    return dict(region)\n"
        )

    def _sandbox_environment(
        self, *, stage_root: ProjectRoot, cache_path: Path, phase: str,
    ) -> dict[str, str]:
        source = os.environ
        allowed = ("PATH", "SystemRoot", "WINDIR", "OS", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS")
        environment = {key: source[key] for key in allowed if source.get(key)}
        if phase not in {"author", "inspection"}:
            raise ValueError(f"unknown Location sandbox phase {phase!r}")
        resources = str(stage_root.resolve(f"work/{phase}"))
        config = str(stage_root.resolve(f"work/{phase}/config"))
        temp_dir = str(stage_root.resolve(f"work/{phase}/temp"))
        local_app_data = str(stage_root.resolve(f"work/{phase}/localappdata"))
        environment.update({
            "LOCALAPPDATA": local_app_data,
            "XDG_CACHE_HOME": str(cache_path),
            "CUDA_CACHE_PATH": str(cache_path),
            "OPTIX_CACHE_PATH": str(cache_path),
            "BLENDER_USER_RESOURCES": resources,
            "BLENDER_USER_CONFIG": config,
            "BLENDER_USER_SCRIPTS": str(stage_root.resolve(f"work/{phase}/config/scripts")),
            "BLENDER_USER_DATAFILES": str(stage_root.resolve(f"work/{phase}/config/datafiles")),
            "BLENDER_USER_EXTENSIONS": str(stage_root.resolve(f"work/{phase}/config/extensions")),
            "TEMP": temp_dir,
            "TMP": temp_dir,
            "TMPDIR": temp_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        return environment

    def _read_inspection_report(self, stage_root: ProjectRoot, job: Job) -> dict[str, Any]:
        relative = "work/inspection/report.json"
        try:
            path = _project_path_no_reparse(stage_root, relative)
            info = path.lstat()
        except (OSError, ValueError):
            return {}
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return {}
        if info.st_size > _TERMINAL_REPORT_LIMIT:
            raise self._error(
                JobErrorKind.CORRUPT_ARTIFACT,
                "trusted Location inspection report exceeds the 1 MiB receipt limit",
                job,
            )
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(report, dict) or report.get("schema_version") != 1:
            raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "trusted Location inspection report schema is invalid", job)
        report["worker_report_available"] = True
        return report

    @staticmethod
    def _cancelled(cancel: Callable[[], bool] | None) -> bool:
        return bool(cancel and cancel())

    @staticmethod
    def _error(
        kind: JobErrorKind,
        message: str,
        job: Job,
        *,
        cause: BaseException | None = None,
    ) -> JobError:
        return JobError(kind, message, job_id=job.job_id, run_id=job.run_id, cause=cause)


def cleanup_location_staging_after_receipt(
    root: ProjectRoot,
    relative: str,
    *,
    job_id: str,
    run_id: str,
    job_lock_held: bool = False,
) -> None:
    """Delete this job's contained staging tree after its GenerationRun is durable.

    The caller may pass ``job_lock_held=True`` when it already owns the per-job lock.
    Journal changes take the staging lock briefly, while tree deletion holds only the
    per-job lock.
    """
    if (
        not isinstance(job_id, str) or not _SAFE_ID.fullmatch(job_id)
        or not isinstance(run_id, str) or not _SAFE_ID.fullmatch(run_id)
    ):
        raise ValueError("Location staging cleanup requires a valid job and run identity")
    if type(job_lock_held) is not bool:
        raise ValueError("Location staging cleanup job_lock_held must be a bool")
    if job_lock_held:
        _cleanup_location_staging_after_receipt_locked(root, relative, job_id=job_id, run_id=run_id)
        return
    with job_record_lock(root, job_id):
        _cleanup_location_staging_after_receipt_locked(root, relative, job_id=job_id, run_id=run_id)


def _cleanup_location_staging_after_receipt_locked(
    root: ProjectRoot,
    relative: str,
    *,
    job_id: str,
    run_id: str,
) -> None:
    """Perform terminal cleanup while the matching per-job lock is held."""
    with _location_staging_lock(root):
        entries = _read_staging_journal(root)
        matching = [entry for entry in entries if entry.get("stage_relative") == relative]
        target = _staging_entry_path(root, relative)
        if not matching:
            if _is_reparse_point(target) or target.exists():
                raise ValueError("Location staging tree exists without its matching journal entry")
            return
        if len(matching) != 1 or (
            matching[0].get("job_id") != job_id
            or matching[0].get("run_id") != run_id
        ):
            raise ValueError("Location staging journal identity does not match its terminal receipt")
        _schedule_staging_cleanup_retry(matching[0], time.time())
        _write_staging_journal(root, entries)
        entry = dict(matching[0])
    try:
        _safe_remove_tree(target)
    except OSError as exc:
        entry["staging_cleanup_error"] = _bounded(f"{type(exc).__name__}: {exc}", 4096)
        entry["staging_cleanup_failure_kind"] = type(exc).__name__
        undeletable_paths = getattr(exc, "undeletable_paths", None)
        if isinstance(undeletable_paths, tuple):
            entry["staging_cleanup_undeletable_paths"] = list(undeletable_paths)
        else:
            entry.pop("staging_cleanup_undeletable_paths", None)
        _schedule_staging_cleanup_retry(entry, time.time(), increment=False)
        try:
            _merge_staging_cleanup_result(root, entry, keep_entry=True)
        except (OSError, ValueError) as journal_exc:
            raise JobError(
                JobErrorKind.WORKER_UNREACHABLE,
                f"could not persist the retry state for Location staging {relative}: {journal_exc}; "
                f"cleanup error: {exc}",
                cause=journal_exc,
            ) from exc
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not safely remove Location staging directory {relative}: {exc}",
            cause=exc,
        ) from exc
    try:
        _merge_staging_cleanup_result(root, entry, keep_entry=False)
    except (OSError, ValueError) as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"Location staging directory {relative} was removed but its journal entry remains: {exc}",
            cause=exc,
        ) from exc


def _staging_state_exists(root: ProjectRoot) -> bool:
    """Check staging paths without creating the job-record lock as a side effect."""
    return (
        root.resolve(_STAGING_JOURNAL).exists()
        or root.resolve(_STAGING_DIRECTORY).exists()
    )


def _read_tail(path: Path) -> str:
    try:
        info = path.lstat()
    except OSError:
        return ""
    if _is_reparse_point(path) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - _LOG_TAIL_BYTES))
        return stream.read(_LOG_TAIL_BYTES).decode("utf-8", "replace")


def _bounded(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[-limit:]


def _bounded_location_report(value: dict[str, Any]) -> dict[str, Any]:
    def clip(item: Any, depth: int = 0, *, preserve_list: bool = False) -> Any:
        if isinstance(item, str):
            return item if len(item) <= 8192 else item[:4096] + "...[truncated]..." + item[-4096:]
        if isinstance(item, list):
            rows = item if preserve_list else item[:200]
            return [clip(row, depth + 1) for row in rows]
        if isinstance(item, dict):
            return {
                str(key)[:128]: clip(row, depth + 1, preserve_list=key == "interior_regions")
                for key, row in list(item.items())[:200]
            }
        if depth > 12:
            return "[truncated]"
        if item is None or isinstance(item, (bool, int, float)):
            return item
        return str(item)[:1024]

    report = clip(value)
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if len(encoded.encode("utf-8")) <= _TERMINAL_REPORT_LIMIT:
        return report
    compact = {
        key: report.get(key) for key in (
            "schema_version", "success", "failure_phase", "failure_kind", "error",
            "terminal_error_kind", "terminal_error_message", "location_id",
            "location_version", "run_id", "script_sha256", "input_hashes",
            "opened_structure", "structure_blend_sha256", "interior_regions_sha256",
            "current_at_completion",
        "job_id", "recovered_after_owner_exit", "recovered_inspection_report_available",
        "recovered_log_sections", "author_folder_reparse_policy",
            "author_folder_reparse_found", "recovery_diagnostic_note",
            "staging_cleanup_failure_kind", "staging_cleanup_error", "staging_cleanup_attempts",
            "staging_cleanup_undeletable_paths", "staging_cleanup_undeletable_count",
            "staging_cleanup_undeletable_sha256",
        ) if key in report
    }
    for key in ("rejections", "objects", "lights", "materials", "previews"):
        rows = report.get(key)
        if isinstance(rows, list):
            compact[key] = rows[:25]
            compact[f"{key}_total"] = len(rows)
    for key in (
        "stdout_tail", "stderr_tail", "author_stdout_tail", "author_stderr_tail",
        "inspection_stdout_tail", "inspection_stderr_tail", "traceback",
    ):
        text = report.get(key)
        if isinstance(text, str):
            compact[key] = _bounded(text, 4096)
    compact["report_truncated"] = True
    if isinstance(report.get("interior_regions"), list):
        compact["interior_regions"] = report["interior_regions"]
    if len(json.dumps(compact, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")) > _TERMINAL_REPORT_LIMIT:
        minimal = {
            key: compact.get(key) for key in (
                "schema_version", "success", "failure_phase", "failure_kind", "error",
                "terminal_error_kind", "terminal_error_message", "location_id",
                "location_version", "run_id", "script_sha256", "opened_structure",
                "structure_blend_sha256", "interior_regions_sha256", "current_at_completion",
                "job_id", "recovered_after_owner_exit", "recovered_inspection_report_available",
                "recovered_log_sections", "author_folder_reparse_policy",
                "author_folder_reparse_found", "recovery_diagnostic_note",
                "staging_cleanup_failure_kind", "staging_cleanup_error", "staging_cleanup_attempts",
                "staging_cleanup_undeletable_paths", "staging_cleanup_undeletable_count",
                "staging_cleanup_undeletable_sha256",
            ) if key in compact
        }
        minimal["input_hashes"] = dict(list(report.get("input_hashes", {}).items())[:32])
        minimal["report_truncated"] = True
        if isinstance(report.get("interior_regions"), list):
            minimal["interior_regions"] = report["interior_regions"]
        for key in ("rejections", "objects", "lights", "materials", "previews"):
            rows = report.get(key)
            if isinstance(rows, list):
                summaries = []
                for row in rows[:25]:
                    if isinstance(row, dict):
                        summaries.append({
                            name: str(row[name])[:512]
                            for name in ("kind", "name", "path", "scene", "node_tree", "node", "owner", "message")
                            if name in row
                        })
                minimal[key] = summaries
                minimal[f"{key}_total"] = len(rows)
        for key in ("stdout_tail", "stderr_tail", "author_stderr_tail", "inspection_stderr_tail", "traceback"):
            text = report.get(key)
            if isinstance(text, str):
                minimal[key] = _bounded(text, 2048)
        compact = minimal
    return compact


def _combined_logs(*parts: str) -> str:
    return "\n".join(part for part in parts if part)


def _combined_log(author_stdout: str, author_stderr: str, inspect_stdout: str, inspect_stderr: str) -> str:
    sections = (
        ("author stdout", author_stdout), ("author stderr", author_stderr),
        ("inspection stdout", inspect_stdout), ("inspection stderr", inspect_stderr),
    )
    return "".join(f"=== {label} ===\n{content}{'' if content.endswith(chr(10)) else chr(10)}" for label, content in sections)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _validate_preview_png(path: Path, job: Job) -> None:
    try:
        from PIL import Image, ImageFile

        prior_truncated_setting = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != (640, 360):
                    raise ValueError(f"preview is {image.format} {image.width}x{image.height}, expected PNG 640x360")
                image.verify()
            with Image.open(path) as image:
                image.load()
                if image.format != "PNG" or image.size != (640, 360):
                    raise ValueError("preview changed or was incomplete during full decode")
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = prior_truncated_setting
    except Exception as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location preview {path.name!r} is not a completely decodable 640x360 PNG: {exc}",
            job_id=job.job_id, run_id=job.run_id, cause=exc,
        ) from exc


def _copy_contained(source_root: ProjectRoot, source_relative: str, destination_root: ProjectRoot, destination_relative: str) -> None:
    source_path = _project_path_no_reparse(source_root, source_relative)
    info = source_path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Location output is not a regular single-link file: {source_relative}")
    with source_path.open("rb") as source:
        destination_root.write_stream(destination_relative, source)
