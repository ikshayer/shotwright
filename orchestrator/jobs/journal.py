"""Project-local append-only persistence for job snapshots."""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from typing import Any

from orchestrator.domain.entities import Job
from orchestrator.jobs.lease import _ProcessLock
from orchestrator.platform.containment import ProjectRoot

JOB_STATES = frozenset({"queued", "running", "completed", "failed", "cancelled"})
TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
JOB_DIRECTORY = "state/jobs"
_LOGGER = logging.getLogger(__name__)


def utc_now_iso() -> str:
    """Return an ISO 8601 UTC timestamp with a trailing ``Z``."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc_iso(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp string into an aware UTC datetime, or return None."""
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def stamp_job_state(job: Job, state: str, *, now: str | None = None) -> None:
    """Populate lifecycle timestamps on ``job`` when entering ``state``."""
    stamp = now or utc_now_iso()
    if job.created_at is None:
        job.created_at = stamp
    if state == "running" and job.started_at is None:
        job.started_at = stamp
    elif state in TERMINAL_STATES and job.finished_at is None:
        job.finished_at = stamp


def elapsed_seconds(
    record: Mapping[str, Any], *, now: datetime | None = None
) -> float:
    """Return elapsed execution seconds for a job snapshot."""
    started = parse_utc_iso(record.get("started_at"))
    if started is None:
        return 0.0
    finished = parse_utc_iso(record.get("finished_at"))
    end = finished if finished is not None else (now or datetime.now(timezone.utc))
    return round(max(0.0, (end - started).total_seconds()), 3)


class JobJournalError(ValueError):
    """A job journal contains invalid complete records."""


@contextmanager
def job_record_lock(
    root: ProjectRoot,
    job_id: str,
    *,
    blocking: bool = True,
) -> Iterator[None]:
    """Serialize writers and recovery decisions for one job across processes.

    Lock order with the runner condition is per-job OS lock first. Never acquire
    this lock while holding the runner condition.
    """
    root.make_dir(JOB_DIRECTORY)
    lock_path = root.resolve(f"{JOB_DIRECTORY}/{job_id}.lock")
    with _ProcessLock(lock_path, blocking=blocking):
        yield


def append_job(
    root: ProjectRoot,
    job: Job,
    *,
    lock_held: bool = False,
    append_deadline: float | None = None,
) -> None:
    """Append a snapshot. Timed callers acquire the per-job OS lock before calling."""
    if lock_held:
        _append_job(root, job, deadline=append_deadline)
        return
    if append_deadline is not None:
        raise ValueError("a timed journal append requires the per-job lock to be held")
    with job_record_lock(root, job.job_id):
        _append_job(root, job)


def _append_job(root: ProjectRoot, job: Job, *, deadline: float | None = None) -> None:
    """Append one snapshot; caller holds the cross-process job-record lock."""
    job.log_path = f"{JOB_DIRECTORY}/{job.job_id}.jsonl"
    record = job.model_dump(mode="json")
    _validate_record(record)
    root.append_line(job.log_path, json.dumps(record, sort_keys=True), deadline=deadline)


def canonical_job_id(root: ProjectRoot, job_id: str) -> str:
    """Get the Windows directory entry's spelling without replaying the journal."""
    if os.name != "nt":
        return job_id
    # ProjectRoot resolves this particular filename via the OS. Do not choose
    # among case-folded directory matches or adopt an unrelated link target's ID.
    journal = root.resolve(f"{JOB_DIRECTORY}/{job_id}.jsonl")
    if journal.suffix.casefold() == ".jsonl" and journal.stem.casefold() == job_id.casefold():
        return journal.stem
    return job_id


def read_job(root: ProjectRoot, job_id: str) -> dict[str, Any] | None:
    """Read a job journal and apply state precedence."""
    journal_relative = f"{JOB_DIRECTORY}/{job_id}.jsonl"
    journal_path = root.resolve(journal_relative)
    if not journal_path.exists():
        legacy_relative = f"{JOB_DIRECTORY}/{job_id}.json"
        if root.resolve(legacy_relative).exists():
            raise JobJournalError(
                f"legacy job record {legacy_relative!r} is no longer supported; "
                f"expected {journal_relative!r}"
            )
        return None

    data = journal_path.read_bytes()
    lines = data.splitlines(keepends=True)
    snapshots: list[dict[str, Any]] = []
    for index, raw_line in enumerate(lines):
        try:
            parsed = json.loads(raw_line.decode("utf-8"))
            _validate_record(parsed)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            _LOGGER.warning(
                "skipping invalid journal line %d for job %r: %s", index + 1, job_id, exc
            )
            continue
        except JobJournalError as exc:
            _LOGGER.warning(
                "skipping invalid journal line %d for job %r: %s", index + 1, job_id, exc
            )
            continue
        snapshots.append(parsed)
    if not snapshots:
        raise JobJournalError(
            f"job journal for {job_id!r} ({journal_relative}) contains no complete snapshot"
        )

    resolved_snapshot: dict[str, Any] | None = None
    for snapshot in snapshots:
        if resolved_snapshot is not None and resolved_snapshot["state"] in TERMINAL_STATES:
            break
        resolved_snapshot = snapshot
    if resolved_snapshot is None:
        return None
    return _resolve_recorded_failure(resolved_snapshot, snapshots, job_id).copy()


def _resolve_recorded_failure(
    resolved: dict[str, Any], snapshots: list[dict[str, Any]], job_id: str
) -> dict[str, Any]:
    """A recorded ``failed`` entry is reported over ``completed`` or ``cancelled``.

    First-terminal-wins exists to make a *cancel racing a completion* deterministic, where
    either answer is legitimate because the operator cancelled as the work finished. That
    argument never covered a **failure**. Nothing concurrent produces a failure that is safe
    to discard, and the two cases it hid are both ones an operator must see:

    - `completed` then `failed` — the job reported an artifact and then failed, so the
      success claim no longer holds.
    - `cancelled` then `failed` — teardown after the cancel failed, typically a lease that
      could not be released. Suppressing it strands the GPU with nothing in the record
      saying so, which is the worst of the three outcomes.

    A failure *caused* by a cancel is reported by the queue as `cancelled`, not `failed`, so
    a `failed` entry following a cancel is genuinely new information rather than an echo.

    The failing snapshot itself is returned, not merely its state, so the record carries the
    error kind, message and traceback. The first `failed` entry is chosen, so resolution
    stays deterministic for a fixed journal however many there are. This is NOT a severity
    ordering — `completed` then `cancelled` still reports `completed`, as ratified.

    Note what this does not fix: resolution picks one snapshot, and a snapshot is a
    point-in-time record. A `cancelled` entry written by `JobRunner.cancel` while the worker
    is still running is reported thereafter, so its `lease_holder_pid` keeps naming a holder
    the queue has since released. Reporting `state` from one snapshot and other fields from
    another would be a different contract; see JOURNAL_CONTRACT.md.
    """
    if resolved["state"] not in {"completed", "cancelled"}:
        return resolved
    failure = next((snapshot for snapshot in snapshots if snapshot["state"] == "failed"), None)
    if failure is None:
        return resolved
    _LOGGER.warning(
        "job %r journal records state %s and a later failure; reporting the failure: %s",
        job_id,
        resolved["state"],
        failure.get("error_message") or failure.get("error_kind") or "no cause recorded",
    )
    return failure


def discover_job_ids(root: ProjectRoot) -> list[str]:
    """Return sorted job IDs from top-level files under ``state/jobs/``.

    Enumerates both ``*.jsonl`` journals and unsupported old ``*.json`` records so
    discovery surfaces old records through ``read_job`` instead of skipping them.
    Subdirectories such as ``state/jobs/requests/`` are ignored.
    """
    jobs_path = root.resolve(JOB_DIRECTORY)
    if not jobs_path.is_dir():
        return []
    job_ids = {
        path.stem
        for pattern in ("*.jsonl", "*.json")
        for path in jobs_path.glob(pattern)
        if path.is_file()
    }
    return sorted(job_ids)


def read_job_records(root: ProjectRoot, job_ids: list[str]) -> list[dict[str, Any]]:
    """Read each requested job journal once."""
    records = []
    canonical_ids: dict[str, str] = {}
    for job_id in sorted(set(job_ids)):
        canonical_ids.setdefault(os.path.normcase(job_id), job_id)
    for job_id in (canonical_ids[key] for key in sorted(canonical_ids)):
        record = read_job(root, job_id)
        if record is not None:
            records.append(record)
    return records


def _validate_record(record: Any) -> None:
    if not isinstance(record, dict):
        raise JobJournalError("job record must be a JSON object")
    state = record.get("state")
    if not isinstance(state, str) or state not in JOB_STATES:
        raise JobJournalError(f"job record has unsupported state {state!r}")
