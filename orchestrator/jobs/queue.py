"""Resource preflight, persisted job lifecycle, and serialized GPU execution."""

from __future__ import annotations

import math
import os
import shutil
import threading
import time
import logging
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Protocol, TypeVar

from orchestrator.domain.entities import Job
from orchestrator.jobs.gpu_slot import GpuSlotBusy
from orchestrator.jobs.journal import append_job, stamp_job_state
from orchestrator.jobs.lease import GpuLease, LeaseAttempt, NvmlProbe, current_process_identity
from orchestrator.platform.containment import ATOMIC_WRITE_DIRECTORY, ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind, failure_diagnostics
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore

_LOGGER = logging.getLogger(__name__)
T = TypeVar("T")

#: The job that currently holds the shared GPU execution slot in this process, so a job
#: blocked behind it (in any project) can say who it is waiting for.
_SLOT_HOLDER_LOCK = threading.Lock()
_SLOT_HOLDER: list[Job] = []


def _set_slot_holder(job: Job | None) -> None:
    with _SLOT_HOLDER_LOCK:
        _SLOT_HOLDER[:] = [job] if job is not None else []


def _clear_slot_holder(job: Job) -> None:
    with _SLOT_HOLDER_LOCK:
        if _SLOT_HOLDER and _SLOT_HOLDER[0] is job:
            _SLOT_HOLDER.clear()


def _slot_holder_label(waiter: Job) -> str | None:
    with _SLOT_HOLDER_LOCK:
        holder = _SLOT_HOLDER[0] if _SLOT_HOLDER else None
    if holder is None or holder is waiter:
        return None
    reason = f"; it is waiting for {holder.waiting_for}" if holder.waiting_for else ""
    return f"GPU slot: held by {holder.type} job {holder.job_id[:8]} ({holder.current_phase}){reason}"


class HostResources(Protocol):
    def free_ram_gb(self) -> float: ...
    def free_disk_gb(self, path: Path) -> float: ...


class AdmissionShortage(JobError):
    """A RAM, VRAM or disk shortfall that may clear once memory or space is released.

    ``shortage`` is the short human reason shown as the job's ``waiting_for`` while it waits.
    """

    def __init__(self, kind: JobErrorKind, message: str, *, shortage: str,
                 resource: str, **fields: object) -> None:
        super().__init__(kind, message, **fields)  # type: ignore[arg-type]
        self.shortage = shortage
        #: "ram", "vram" or "disk".
        self.resource = resource


class Quarantine(Protocol):
    def quarantine(self, paths: Sequence[Path]) -> Path: ...


def _raise_walk_error(error: OSError) -> None:
    """A project-size scan must not silently undercount an unreadable subtree."""
    if isinstance(error, FileNotFoundError):
        return
    raise error


def _safe_file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


class SystemHostResources:
    """Host RAM and volume availability from psutil and the OS."""

    def free_ram_gb(self) -> float:
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("psutil is required to measure host RAM") from exc
        return psutil.virtual_memory().available / (1024**3)

    def free_disk_gb(self, path: Path) -> float:
        return shutil.disk_usage(path).free / (1024**3)

    def total_ram_gb(self) -> float:
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("psutil is required to measure host RAM") from exc
        return psutil.virtual_memory().total / (1024**3)

    def total_disk_gb(self, path: Path) -> float:
        return shutil.disk_usage(path).total / (1024**3)


class ProjectQuarantine:
    """Move partial outputs into a project-local quarantine directory."""

    def __init__(self, root: ProjectRoot) -> None:
        self.root = root

    def quarantine(self, paths: Sequence[Path]) -> Path:
        destination_relative = f"quarantine/{time.strftime('%Y%m%d')}-{uuid.uuid4().hex}"
        destination = self.root.make_dir(destination_relative)
        for index, source in enumerate(paths):
            source_resolved = source.resolve(strict=True)
            try:
                relative = source_resolved.relative_to(self.root.path)
            except ValueError as exc:
                raise JobError(JobErrorKind.INVALID_MANIFEST,
                               f"partial artifact is outside the project root: {source}", cause=exc) from exc
            # Resolve both ends through the single containment authority.
            contained_source = self.root.resolve(relative.as_posix())
            target_relative = f"{destination_relative}/{index:04d}-{contained_source.name}"
            target = self.root.resolve(target_relative)
            shutil.move(str(contained_source), str(target))
        return destination


class JobQueue:
    def __init__(self, root: ProjectRoot, settings: Settings, lease: GpuLease, store: ProjectStore, *,
                 nvml: NvmlProbe, host: HostResources, quarantine: Quarantine,
                 clock: Callable[[], float] = time.monotonic,
                 attempt_limit: int | None = None,
                 admission_wait_seconds: float | None = 0.0,
                 reclaim_idle_workers: Callable[[], list[tuple[str, float]]] | None = None) -> None:
        if attempt_limit is not None and (type(attempt_limit) is not int or attempt_limit < 1):
            raise ValueError("attempt_limit must be a positive integer when supplied")
        self.root, self.settings, self.lease, self.store = root, settings, lease, store
        self.nvml, self.host, self.quarantine, self.clock = nvml, host, quarantine, clock
        self.owner_pid, self.owner_create_time = current_process_identity()
        self.attempt_limit = attempt_limit
        #: How long a RAM, VRAM or disk shortfall may wait to clear: 0 fails at once, None
        #: waits until resources are there or the job is cancelled.
        self.admission_wait_seconds = admission_wait_seconds
        #: Stops Shotwright's own idle resident workers (never one running a job) and returns
        #: (description, GB of memory returned) for each. Called while a shortage waits.
        self.reclaim_idle_workers = reclaim_idle_workers
        self._watch_context = threading.local()
        self._recovery_lock = threading.Lock()
        self._recovery_stop = threading.Event()
        self._recovery_threads: dict[str, threading.Thread] = {}

    def preflight(self, job: Job) -> None:
        memory = self.nvml.device_memory()
        allowance = self.settings.resources.foreign_vram_allowance_mb
        baseline = self.lease.baseline_mb if self.lease._owned else memory.used_mb
        foreign_allowance = baseline if allowance is None else float(allowance)
        own_pid = self.lease.worker.pid()
        foreign = [usage for usage in self.nvml.process_usage()
                   if usage.pid != own_pid and usage.used_mb > foreign_allowance]
        if foreign:
            offender = max(foreign, key=lambda item: item.used_mb)
            raise AdmissionShortage(JobErrorKind.OUT_OF_MEMORY,
                           f"foreign GPU process {offender.name} (PID {offender.pid}) uses "
                           f"{offender.used_mb:.0f} MiB, above the {foreign_allowance:.0f} MiB allowance",
                           shortage=f"VRAM: {offender.name} (PID {offender.pid}) holds {offender.used_mb:.0f} MiB",
                           resource="vram",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        # Device free already excludes every allocation; do not add foreign use back.
        usable_free_mb = memory.free_mb - max(0.0, memory.used_mb - baseline)
        if usable_free_mb < job.required_vram_gb * 1024:
            raise AdmissionShortage(JobErrorKind.OUT_OF_MEMORY,
                           f"free VRAM precondition failed: {usable_free_mb / 1024:.2f} GB available, "
                           f"{job.required_vram_gb:.2f} GB required",
                           shortage=f"VRAM: {usable_free_mb / 1024:.1f} of {job.required_vram_gb:.1f} GB free",
                           resource="vram",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        self._preflight_host(job, cpu_only=False)

    def preflight_gpu_capacity(self, job: Job) -> None:
        """Reject only GPU reservations that exceed the device's total VRAM.

        Current free memory is intentionally checked by ``preflight`` only after
        this job owns the GPU lease. Sampling it at submission time counts VRAM
        held by Shotwright's own active work and would incorrectly reject jobs
        that are supposed to wait in the queue.
        """
        self.check_host_capacity(job)
        try:
            memory = self.nvml.device_memory()
        except Exception as exc:  # noqa: BLE001 - live admission is repeated after lease acquisition.
            self._append_warning(
                job,
                "Total device VRAM could not be checked at submission "
                f"({type(exc).__name__}: {exc}); full resource admission will run after GPU lease acquisition.",
            )
            return
        total_mb = memory.total_mb
        if (
            isinstance(total_mb, bool)
            or not isinstance(total_mb, (int, float))
            or not math.isfinite(total_mb)
            or total_mb <= 0
        ):
            self._append_warning(
                job,
                "Total device VRAM probe returned an invalid capacity; full resource admission "
                "will run after GPU lease acquisition.",
            )
            return
        required_mb = job.required_vram_gb * 1024
        if required_mb > total_mb:
            raise JobError(
                JobErrorKind.OUT_OF_MEMORY,
                f"GPU request is impossible: {job.required_vram_gb:.2f} GB VRAM required, "
                f"but the device has {total_mb / 1024:.2f} GB total",
                job_id=job.job_id,
                shot_id=job.shot_id,
                run_id=job.run_id,
                admission=True,
            )

    def preflight_cpu(self, job: Job) -> None:
        """Admit a job that the caller has classified as not using a GPU."""
        self.check_host_capacity(job)
        self._preflight_host(job, cpu_only=True)

    def check_host_capacity(self, job: Job) -> None:
        """Refuse a RAM or disk need larger than the machine itself: waiting cannot help.

        Hosts that cannot report totals (or whose probe fails) are skipped here; live
        admission still measures free space.
        """
        total_ram = getattr(self.host, "total_ram_gb", None)
        if callable(total_ram):
            try:
                total = float(total_ram())
            except Exception:  # noqa: BLE001 - live admission measures free RAM again.
                total = math.nan
            if math.isfinite(total) and total > 0 and job.required_ram_gb > total:
                raise JobError(
                    JobErrorKind.OUT_OF_MEMORY,
                    f"host RAM request is impossible: {job.required_ram_gb:.2f} GB required, "
                    f"but the machine has {total:.2f} GB total",
                    job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id, admission=True,
                )
        total_disk = getattr(self.host, "total_disk_gb", None)
        if callable(total_disk):
            try:
                total = float(total_disk(self.root.path))
            except Exception:  # noqa: BLE001 - live admission measures free disk again.
                total = math.nan
            needed = job.required_disk_gb + self.settings.resources.min_free_disk_gb
            if math.isfinite(total) and total > 0 and needed > total:
                raise JobError(
                    JobErrorKind.DISK_EXHAUSTED,
                    f"disk request is impossible: {needed:.2f} GB required (job plus the "
                    f"free-space floor), but the project volume has {total:.2f} GB total",
                    job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id, admission=True,
                )

    def await_admission(
        self,
        job: Job,
        admit: Callable[[Job], None],
        *,
        cancel_check: Callable[[], bool] | None = None,
        poll_seconds: float = 1.0,
        yield_if_priority: Callable[[], bool] | None = None,
        try_gpu_slot: Callable[[], AbstractContextManager[bool]] | None = None,
    ) -> bool:
        """Run ``admit`` until it passes, waiting while a RAM, VRAM or disk shortfall may clear.

        Only an ``AdmissionShortage`` waits. A request larger than the machine and any other
        error fail as before. The wait has no deadline unless ``admission_wait_seconds`` is
        set; it ends when resources are there or the job is cancelled. A shortage never
        retries or restarts the worker (the error is marked ``admission``). Every poll
        re-measures the machine, so nothing needs to signal a wake-up; each poll also checks
        for cancellation and keeps a held GPU lease alive. On a RAM or VRAM shortage the
        owner's idle resident workers are stopped first. The reason is published as
        ``job.waiting_for`` and cleared when the job is admitted.
        """
        self.check_host_capacity(job)
        started = time.monotonic()
        limit = self.admission_wait_seconds
        persisted_at = 0.0
        persisted_label: str | None = None
        last_heartbeat = time.monotonic()
        reclaimed: list[str] = []
        try:
            while True:
                if cancel_check is not None and cancel_check():
                    raise JobError(
                        JobErrorKind.CANCELLED,
                        "job cancelled while waiting for resources",
                        job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                    )
                if yield_if_priority is not None and yield_if_priority():
                    return False
                try:
                    admit(job)
                except AdmissionShortage as shortage:
                    # A runner may let a queued short job use the serialized
                    # execution lane while this job is still queued for resources.
                    # The caller releases the lease before resuming this admission.
                    if yield_if_priority is not None and yield_if_priority():
                        return False
                    waited = time.monotonic() - started
                    if limit is not None and waited >= limit:
                        if limit > 0:
                            shortage.message = f"{shortage.message} (still short after waiting {limit:g} s)"
                            shortage.args = (shortage.message,)
                        shortage.admission = True
                        raise
                    if shortage.resource in {"ram", "vram"} and self.reclaim_idle_workers is not None:
                        reclaimed.extend(
                            self._reclaim_idle_safely(
                                job,
                                cancel_check=cancel_check,
                                try_gpu_slot=try_gpu_slot,
                            )
                        )
                    note = f"; stopped idle {', '.join(reclaimed)}" if reclaimed else ""
                    job.waiting_for = f"{shortage.shortage}{note}; waiting for it to clear"
                    now = time.monotonic()
                    if shortage.resource != persisted_label or now - persisted_at >= 5.0:
                        self._persist(job)
                        persisted_label, persisted_at = shortage.resource, now
                else:
                    if cancel_check is not None and cancel_check():
                        raise JobError(
                            JobErrorKind.CANCELLED,
                            "job cancelled while waiting for resources",
                            job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                        )
                    if yield_if_priority is not None and yield_if_priority():
                        return False
                    return True
                if cancel_check is not None and cancel_check():
                    raise JobError(
                        JobErrorKind.CANCELLED,
                        "job cancelled while waiting for resources",
                        job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                    )
                if self.lease._owned and time.monotonic() - last_heartbeat >= max(1.0, self.lease.ttl_seconds / 3):
                    try:
                        self.lease.heartbeat()
                    except (RuntimeError, OSError) as exc:
                        self._append_warning(job, f"Lease heartbeat failed while waiting: {type(exc).__name__}: {exc}")
                        _LOGGER.warning("lease heartbeat failed for job %s: %s", job.job_id, exc)
                    last_heartbeat = time.monotonic()
                pause = poll_seconds
                if limit is not None:
                    pause = min(pause, max(0.0, limit - (time.monotonic() - started)))
                time.sleep(pause)
        finally:
            job.waiting_for = None

    def _reclaim_idle_safely(
        self,
        job: Job,
        *,
        cancel_check: Callable[[], bool] | None = None,
        try_gpu_slot: Callable[[], AbstractContextManager[bool]] | None = None,
    ) -> list[str]:
        """Reclaim idle workers only while holding the GPU slot and project lease."""
        if getattr(self.lease, "_owned", False) and getattr(self.lease, "_retained_job_id", None) is None:
            return self._reclaim_idle(job)
        try_reclaim_hold = getattr(self.lease, "try_reclaim_hold", None)
        if not callable(try_reclaim_hold):
            return []

        def retain_reclaim_hold(attempt: LeaseAttempt, cleanup_error: Exception) -> None:
            record = getattr(self.lease, "_record", None)
            holder_pid = record.get("pid") if isinstance(record, dict) and isinstance(record.get("pid"), int) else None
            if holder_pid is None:
                holder_pid = self.lease.worker.pid() or os.getpid()
            reason = (
                "GPU lease cleanup failed after memory reclaim: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
            self._append_warning(job, reason)
            _LOGGER.warning(
                "retaining GPU slot after reclaim cleanup failure for job %s: %s",
                job.job_id,
                cleanup_error,
            )
            if self.lease.mark_retained(
                attempt,
                job_id=job.job_id,
                lease_holder_pid=holder_pid,
                reason=reason,
            ):
                job.gpu_slot_retained = True
                self._start_retained_slot_recovery(
                    job_id=job.job_id,
                    attempt=attempt,
                    watch_thread=None,
                    watch_done=None,
                    after_cuda_error=False,
                    reclaim_only=True,
                )

        slot_guard = try_gpu_slot() if try_gpu_slot is not None else nullcontext(True)
        with slot_guard as got_slot:
            if not got_slot:
                return []
            with try_reclaim_hold(cancel_check=cancel_check, on_retain=retain_reclaim_hold) as got_lease:
                if not got_lease:
                    return []
                if cancel_check is not None and cancel_check():
                    raise JobError(
                        JobErrorKind.CANCELLED,
                        "job cancelled while waiting for resources",
                        job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                    )
                return self._reclaim_idle(job)

    def _reclaim_idle(self, job: Job) -> list[str]:
        """Stop idle resident workers; record what stopped and what memory came back."""
        try:
            stopped = self.reclaim_idle_workers() if self.reclaim_idle_workers else []
        except Exception as exc:  # noqa: BLE001 - reclaim is best effort; waiting continues.
            self._append_warning(job, f"Could not stop idle workers: {type(exc).__name__}: {exc}")
            _LOGGER.warning("idle worker reclaim failed for job %s: %s", job.job_id, exc)
            return []
        labels = []
        for description, freed_gb in stopped:
            labels.append(f"{description} (~{freed_gb:.1f} GB)")
            self._append_warning(
                job, f"Stopped idle {description} to free about {freed_gb:.1f} GB of memory for this job."
            )
        return labels

    def _preflight_host(self, job: Job, *, cpu_only: bool) -> None:
        free_ram = self.host.free_ram_gb()
        if free_ram < job.required_ram_gb:
            remediation = (
                "Free host RAM or close host-memory consumers, then retry the stage or "
                "reduce its host-memory requirement."
                if cpu_only else None
            )
            raise AdmissionShortage(JobErrorKind.OUT_OF_MEMORY,
                           f"free host RAM precondition failed: {free_ram:.2f} GB available, "
                           f"{job.required_ram_gb:.2f} GB required",
                           shortage=f"RAM: {free_ram:.1f} of {job.required_ram_gb:.1f} GB free",
                           resource="ram",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                           remediation=remediation)
        free_disk = self.host.free_disk_gb(self.root.path)
        disk_required = job.required_disk_gb + self.settings.resources.min_free_disk_gb
        if free_disk < disk_required:
            raise AdmissionShortage(JobErrorKind.DISK_EXHAUSTED,
                           f"free disk precondition failed: {free_disk:.2f} GB available, "
                           f"{disk_required:.2f} GB required",
                           shortage=f"Disk: {free_disk:.1f} of {disk_required:.1f} GB free",
                           resource="disk",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        if free_disk < disk_required + 10.0:
            self._append_warning(
                job,
                f"Low disk space: {free_disk:.2f} GiB free (hard refusal minimum "
                f"{self.settings.resources.min_free_disk_gb:.2f} GiB + {job.required_disk_gb:.2f} GiB job).",
            )
        if self.root.path.exists():
            project_size_bytes = 0
            for current, directories, filenames in os.walk(
                self.root.path, onerror=_raise_walk_error
            ):
                if Path(current) == self.root.path:
                    directories[:] = [
                        name
                        for name in directories
                        if os.path.normcase(name) != os.path.normcase(ATOMIC_WRITE_DIRECTORY)
                    ]
                project_size_bytes += sum(
                    _safe_file_size(Path(current) / name) for name in filenames
                )
            project_size = project_size_bytes / 1024**3
            job.resource_metrics["project_size_gb"] = round(project_size, 3)
            if project_size + job.required_disk_gb >= 40.0:
                self._append_warning(
                    job,
                    f"Large project storage: {project_size:.2f} GiB used (40 GiB advisory threshold).",
                )

    @staticmethod
    def _append_warning(job: Job, message: str) -> None:
        if message not in job.warnings:
            job.warnings.append(message)

    def run(self, job: Job, worker_fn: Callable[[Job], T], *,
            partial_artifacts: Sequence[Path] = (),
            startup_allowance_seconds: float | None = None,
            on_success: Callable[[T], None] | None = None,
            on_started: Callable[[], None] | None = None,
            yield_if_priority: Callable[[], bool] | None = None,
            on_priority_yield: Callable[[], None] | None = None,
            cancel_check: Callable[[], bool] | None = None,
            journal_terminal: bool = True) -> T:
        del startup_allowance_seconds  # Deprecated: jobs run until done or cancelled.
        job.current_phase = "queued"
        self._transition(job, "queued")
        last_error: JobError | None = None
        acquired_here = False
        attempt: LeaseAttempt | None = None
        release_failed = False
        while True:
            acquired_here = False
            release_failed = False
            watch_thread: threading.Thread | None = None
            watch_done: threading.Event | None = None
            retained_after_cuda_error = False
            try:
                job.attempts += 1
                job.current_phase = "acquiring_lease"
                try:
                    if cancel_check is None:
                        self.lease.acquire(timeout_seconds=None)
                    else:
                        self.lease.acquire(
                            timeout_seconds=None,
                            cancel_check=self._reporting_cancel_check(job, cancel_check),
                        )
                except GpuSlotBusy as exc:
                    raise JobError(
                        JobErrorKind.WORKER_UNREACHABLE,
                        str(exc) or "shared GPU execution slot is busy",
                        job_id=job.job_id,
                        shot_id=job.shot_id,
                        run_id=job.run_id,
                        cause=exc,
                    ) from exc
                acquired_here = True
                _set_slot_holder(job)
                job.waiting_for = None
                attempt = self.lease.attempt
                # Recorded the moment the lease is held, not after preflight: a preflight that
                # fails while the release then also fails left a terminal record claiming no
                # holder for a lease that was genuinely still held.
                job.lease_holder_pid = self.lease.worker.pid()
                start = self.clock()
                self._persist(job)
                if cancel_check is not None and cancel_check():
                    raise JobError(
                        JobErrorKind.CANCELLED,
                        "job cancelled while acquiring the GPU lease",
                        job_id=job.job_id,
                        shot_id=job.shot_id,
                        run_id=job.run_id,
                    )
                admitted = self.await_admission(
                    job, self.preflight, cancel_check=cancel_check,
                    yield_if_priority=yield_if_priority,
                )
                if not admitted or (yield_if_priority is not None and yield_if_priority()):
                    self._release_lease(job)
                    acquired_here = False
                    job.attempts = max(0, job.attempts - 1)
                    self._persist(job)
                    if on_priority_yield is not None:
                        on_priority_yield()
                    continue
                if cancel_check is not None and cancel_check():
                    raise JobError(
                        JobErrorKind.CANCELLED,
                        "job cancelled while acquiring the GPU lease",
                        job_id=job.job_id,
                        shot_id=job.shot_id,
                        run_id=job.run_id,
                    )
                job.current_phase = "running"
                self._transition(job, "running")
                if on_started is not None:
                    on_started()
                try:
                    try:
                        result = self._watch(worker_fn, job)
                    finally:
                        watch_thread = getattr(self._watch_context, "worker_thread", None)
                        watch_done = getattr(self._watch_context, "worker_done", None)
                        for attr in ("worker_thread", "worker_done"):
                            if hasattr(self._watch_context, attr):
                                delattr(self._watch_context, attr)
                except JobError as error:
                    last_error = JobError.from_exception(error, job_id=job.job_id,
                                                         shot_id=job.shot_id, run_id=job.run_id)
                    retained_after_cuda_error = not last_error.admission and (
                        last_error.kind is JobErrorKind.OUT_OF_MEMORY
                        or "cuda error" in last_error.message.lower()
                    )
                    if (last_error.kind is JobErrorKind.INTERNAL
                            and "watchdog could not confirm worker stopped" in last_error.message):
                        try:
                            self._record_gpu_seconds(job, self.clock() - start)
                        except Exception as record_error:  # noqa: BLE001 - metric failure annotates the primary job error.
                            last_error.add_note(
                                f"GPU usage metric update also failed: "
                                f"{type(record_error).__name__}: {record_error}"
                            )
                        release_failed = True
                        break
                    self._record_gpu_seconds(job, self.clock() - start)
                    try:
                        self._release_lease(
                            job,
                            after_cuda_error=retained_after_cuda_error,
                        )
                    except Exception:
                        release_failed = True
                        raise
                    acquired_here = False
                    policy = last_error.kind.policy.retry
                    effective_limit = (
                        min(self.attempt_limit, policy.max_attempts if policy else 1)
                        if self.attempt_limit is not None
                        else (policy.max_attempts if policy else 1)
                    )
                    if not last_error.retryable or job.attempts >= effective_limit:
                        break
                    if policy is not None:
                        time.sleep(policy.delay_before_retry(job.attempts))
                    job.current_phase = "queued"
                    self._transition(job, "queued", error=last_error)
                else:
                    self._record_gpu_seconds(job, self.clock() - start)
                    try:
                        self._release_lease(job)
                    except Exception:
                        release_failed = True
                        raise
                    acquired_here = False
                    if on_success is not None:
                        try:
                            on_success(result)
                        except Exception as exc:  # noqa: BLE001 - success persistence is terminal for this attempt.
                            last_error = JobError.from_exception(
                                exc, job_id=job.job_id, shot_id=job.shot_id,
                                run_id=job.run_id, origin="runner",
                            )
                            break
                    job.current_phase = "completed"
                    self._transition(job, "completed")
                    return result
            except Exception as exc:  # noqa: BLE001 - worker callables may expose arbitrary failure types.
                if isinstance(exc, JobError):
                    last_error = JobError.from_exception(
                        exc,
                        job_id=job.job_id,
                        shot_id=job.shot_id,
                        run_id=job.run_id,
                        origin="job_queue",
                    )
                else:
                    last_error = JobError.from_exception(exc, job_id=job.job_id,
                                                         shot_id=job.shot_id, run_id=job.run_id)
                retained_after_cuda_error = retained_after_cuda_error or (
                    not last_error.admission and (
                        last_error.kind is JobErrorKind.OUT_OF_MEMORY
                        or "cuda error" in last_error.message.lower()
                    )
                )
                if (last_error.kind is JobErrorKind.INTERNAL
                        and "watchdog could not confirm worker stopped" in last_error.message):
                    release_failed = True
                if acquired_here and not release_failed:
                    # Do not discard a lease when measured release fails; it remains held.
                    try:
                        self._release_lease(
                            job,
                            after_cuda_error=retained_after_cuda_error,
                        )
                        acquired_here = False
                    except Exception as release_error:  # noqa: BLE001 - keep release failure as the terminal cause.
                        last_error = JobError.from_exception(release_error, job_id=job.job_id,
                                                             shot_id=job.shot_id, run_id=job.run_id)
                        release_failed = True
                if release_failed:
                    break
                retry_policy = last_error.kind.policy.retry
                effective_limit = (
                    min(self.attempt_limit, retry_policy.max_attempts if retry_policy else 1)
                    if self.attempt_limit is not None
                    else (retry_policy.max_attempts if retry_policy else 1)
                )
                if not last_error.retryable or job.attempts >= effective_limit:
                    break
                if retry_policy is not None:
                    time.sleep(retry_policy.delay_before_retry(job.attempts))
                job.current_phase = "queued"
                self._transition(job, "queued", error=last_error)
        assert last_error is not None
        if acquired_here and release_failed and attempt is not None and self.lease.mark_retained(
            attempt, job_id=job.job_id, lease_holder_pid=job.lease_holder_pid, reason=last_error.message,
        ):
            job.gpu_slot_retained = True
            self._start_retained_slot_recovery(
                job_id=job.job_id,
                attempt=attempt,
                watch_thread=watch_thread,
                watch_done=watch_done,
                after_cuda_error=retained_after_cuda_error,
            )
        if last_error.kind is JobErrorKind.CANCELLED:
            job.current_phase = "cancelled"
            try:
                self.quarantine.quarantine(partial_artifacts)
            finally:
                if journal_terminal:
                    self._transition(job, "cancelled", error=last_error)
        else:
            job.current_phase = "failed"
            if journal_terminal:
                self._transition(job, "failed", error=last_error)
        raise last_error

    def _reporting_cancel_check(self, job: Job, cancel_check: Callable[[], bool]) -> Callable[[], bool]:
        """Cancel check that also publishes who the job is queued behind while it waits for the slot."""
        next_report = 0.0

        def check() -> bool:
            nonlocal next_report
            now = time.monotonic()
            if now >= next_report:
                next_report = now + 2.0
                label = _slot_holder_label(job)
                if label != job.waiting_for:
                    job.waiting_for = label
                    self._persist(job)
            return cancel_check()

        return check

    def _release_lease(self, job: Job, *, after_cuda_error: bool = False) -> None:
        """Release the lease and clear the pid together, so the field cannot go stale.

        `lease_holder_pid` means "the pid holding the lease now". It was set beside the
        acquisition but cleared at only one of three exits, so a completed record — and a
        re-queued one between attempts — kept naming a pid that had already let go.
        Pairing the two here is what keeps them from drifting apart again.

        If the release raises, the pid is deliberately left in place: a measured release
        failure means the lease is still held, and the record should still say by whom.
        """
        _clear_slot_holder(job)
        self.lease.release(
            self.settings.resources.vram_floor_mb,
            self.settings.resources.vram_release_timeout_seconds,
            after_cuda_error=after_cuda_error,
        )
        job.lease_holder_pid = None

    def _worker_tree_exited(self) -> bool:
        worker = self.lease.worker
        confirm_stopped = getattr(worker, "confirm_stopped", None)
        if callable(confirm_stopped):
            try:
                return bool(confirm_stopped())
            except Exception:  # noqa: BLE001 - unconfirmed stop keeps slot retained.
                return False
        if worker.pid() is None:
            return True
        try:
            return bool(worker.terminate())
        except Exception:  # noqa: BLE001 - unconfirmed stop keeps slot retained.
            return False

    def _snapshot_worker_descendants(self) -> None:
        snapshot = getattr(self.lease.worker, "snapshot_descendants", None)
        if callable(snapshot):
            try:
                snapshot()
            except Exception:  # noqa: BLE001 - best-effort descendant capture.
                pass

    def _start_retained_slot_recovery(
        self,
        *,
        job_id: str,
        watch_thread: threading.Thread | None,
        watch_done: threading.Event | None,
        after_cuda_error: bool,
        attempt: LeaseAttempt | None = None,
        reclaim_only: bool = False,
    ) -> None:
        """Watch a retained worker/process tree and release the GPU slot once its exit is confirmed."""
        retained = attempt if attempt is not None else self.lease.attempt
        if retained is None:
            return
        try:
            with self.lease.retained_attempt(retained) as release:
                if release is None:
                    return
                if not reclaim_only:
                    self._snapshot_worker_descendants()
        except (JobError, OSError, ValueError):
            # The project record may be temporarily unreadable. Retry under the
            # same guard in the watcher without masking the original job error.
            pass

        def recover() -> None:
            interval = 0.02
            try:
                while not self._recovery_stop.is_set():
                    try:
                        # Even a stop probe can mutate the supervisor or terminate
                        # a legacy worker. Pin the same attempt through release.
                        with self.lease.retained_attempt(retained) as release:
                            if release is None:
                                return
                            if reclaim_only:
                                release(unload_worker=False, open_retry_seconds=0.0)
                                return
                            self._snapshot_worker_descendants()
                            if ((watch_done is None or watch_done.is_set())
                                    and (watch_thread is None or not watch_thread.is_alive())
                                    and self._worker_tree_exited()):
                                release(
                                    self.settings.resources.vram_floor_mb,
                                    self.settings.resources.vram_release_timeout_seconds,
                                    after_cuda_error=after_cuda_error,
                                    open_retry_seconds=0.0,
                                )
                                return
                    except Exception:  # noqa: BLE001 - keep watching if release precondition still fails.
                        pass
                    if watch_done is not None and not watch_done.is_set():
                        watch_done.wait(0.05)
                        continue
                    if watch_thread is not None and watch_thread.is_alive():
                        watch_thread.join(timeout=0.05)
                        continue
                    self._recovery_stop.wait(interval)
                    interval = min(0.25, interval * 1.5)
            finally:
                with self._recovery_lock:
                    if self._recovery_threads.get(job_id) is threading.current_thread():
                        self._recovery_threads.pop(job_id)

        with self._recovery_lock:
            thread = threading.Thread(
                target=recover,
                name=f"gpu-slot-recovery-{job_id}",
                daemon=True,
            )
            self._recovery_threads[job_id] = thread
            thread.start()

    def _watch(self, worker_fn: Callable[[Job], T], job: Job) -> T:
        """Run work in a managed thread; maintain lease heartbeats and progress updates."""
        result: list[T] = []
        errors: list[BaseException] = []
        done = threading.Event()

        def invoke() -> None:
            try:
                result.append(worker_fn(job))
            except Exception as exc:  # noqa: BLE001 - worker callables may expose arbitrary failure types.
                errors.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=invoke, name=f"job-{job.job_id}", daemon=True)
        self._watch_context.worker_thread = thread
        self._watch_context.worker_done = done
        last_persisted_progress = float(job.progress)
        last_persisted_phase = job.current_phase
        last_persisted_at = time.monotonic()
        thread.start()
        last_heartbeat = time.monotonic()
        while not done.wait(0.01):
            heartbeat_interval = max(1.0, self.lease.ttl_seconds / 3)
            if time.monotonic() - last_heartbeat >= heartbeat_interval:
                try:
                    self.lease.heartbeat()
                except (RuntimeError, OSError):
                    pass
                except JobError as exc:
                    self._stop_worker_fail_closed(
                        message="watchdog could not confirm worker stopped after lease heartbeat failure",
                        cause=exc,
                        done=done,
                        prefer_request_stop=True,
                    )
                    raise
                last_heartbeat = time.monotonic()
            current_progress = float(job.progress)
            current_phase = job.current_phase
            now_monotonic = time.monotonic()
            if (
                current_phase != last_persisted_phase
                or (
                    current_progress > last_persisted_progress
                    and (
                        current_progress - last_persisted_progress >= 0.05
                        or current_progress >= 1.0
                        or now_monotonic - last_persisted_at >= 2.0
                    )
                )
            ):
                self._persist(job)
                last_persisted_progress = current_progress
                last_persisted_phase = current_phase
                last_persisted_at = now_monotonic
        if errors:
            error = errors[0]
            if isinstance(error, JobError):
                raise error
            raise JobError.from_exception(error, job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        return result[0] if result else None  # type: ignore[return-value]

    def _stop_worker_fail_closed(
        self,
        *,
        message: str,
        cause: BaseException | None = None,
        done: threading.Event | None = None,
        prefer_request_stop: bool = False,
    ) -> None:
        """Stop the worker and fail closed on any stop/terminate error or unconfirmed exit."""
        request_stop = getattr(self.lease.worker, "request_queue_stop", None) if prefer_request_stop else None
        try:
            if callable(request_stop):
                request_stop()
                if done is not None and not done.wait(0.5) and not self.lease.worker.terminate():
                    raise JobError(JobErrorKind.INTERNAL, message, cause=cause) from cause
            elif not self.lease.worker.terminate():
                raise JobError(JobErrorKind.INTERNAL, message, cause=cause) from cause
        except JobError as stop_exc:
            if "watchdog could not confirm worker stopped" in stop_exc.message:
                raise
            raise JobError(JobErrorKind.INTERNAL, message, cause=stop_exc) from stop_exc
        except Exception as stop_exc:  # noqa: BLE001 - fail closed when worker stop/terminate raises.
            raise JobError(JobErrorKind.INTERNAL, message, cause=stop_exc) from stop_exc
        if done is not None and not done.wait(0.5):
            raise JobError(JobErrorKind.INTERNAL, message, cause=cause) from cause

    def _record_gpu_seconds(self, job: Job, elapsed: float) -> None:
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
            raise JobError(JobErrorKind.INTERNAL, "measured lease duration must be finite and nonnegative",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        prior = float(job.resource_metrics.get("gpu_seconds", 0.0) or 0.0)
        job.resource_metrics["gpu_seconds"] = prior + float(elapsed)

    def _transition(self, job: Job, state: str, *, error: JobError | None = None) -> None:
        if job.owner_pid is None and job.owner_create_time is None:
            job.owner_pid, job.owner_create_time = self.owner_pid, self.owner_create_time
        job.current_phase = state
        job.state = state
        stamp_job_state(job, state)
        job.error_kind = error.kind.value if error else None
        job.admission_refused = bool(error and error.admission)
        if error is None:
            job.error_message = None
            job.error_cause = None
            job.error_traceback = None
            job.error_traceback_truncated = False
            job.error_origin = None
        else:
            origin = error.origin or "job_queue"
            details = failure_diagnostics(
                error, origin=origin, secrets=self.settings.diagnostic_secrets()
            )
            for name, value in details.items():
                setattr(job, name, value)
        self._persist(job)

    def _persist(self, job: Job) -> None:
        append_job(self.root, job)

