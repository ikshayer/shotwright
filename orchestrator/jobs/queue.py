"""Resource preflight, persisted job lifecycle, and serialized GPU execution."""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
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

T = TypeVar("T")


class HostResources(Protocol):
    def free_ram_gb(self) -> float: ...
    def free_disk_gb(self, path: Path) -> float: ...


class Quarantine(Protocol):
    def quarantine(self, paths: Sequence[Path]) -> Path: ...


def _budget_seconds(value: object, mapping: str, key: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise JobError(JobErrorKind.INVALID_MANIFEST,
                       f"jobs/budgets.json {mapping}[{key!r}] must be finite and nonnegative")
    return float(value)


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
                 attempt_limit: int | None = None) -> None:
        if attempt_limit is not None and (type(attempt_limit) is not int or attempt_limit < 1):
            raise ValueError("attempt_limit must be a positive integer when supplied")
        self.root, self.settings, self.lease, self.store = root, settings, lease, store
        self.nvml, self.host, self.quarantine, self.clock = nvml, host, quarantine, clock
        self.owner_pid, self.owner_create_time = current_process_identity()
        self.attempt_limit = attempt_limit
        self._budget_lock = threading.Lock()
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
            raise JobError(JobErrorKind.OUT_OF_MEMORY,
                           f"foreign GPU process {offender.name} (PID {offender.pid}) uses "
                           f"{offender.used_mb:.0f} MiB, above the {foreign_allowance:.0f} MiB allowance",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        # Device free already excludes every allocation; do not add foreign use back.
        usable_free_mb = memory.free_mb - max(0.0, memory.used_mb - baseline)
        if usable_free_mb < job.required_vram_gb * 1024:
            raise JobError(JobErrorKind.OUT_OF_MEMORY,
                           f"free VRAM precondition failed: {usable_free_mb / 1024:.2f} GB available, "
                           f"{job.required_vram_gb:.2f} GB required",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        self._preflight_host(job, cpu_only=False)

    def preflight_cpu(self, job: Job) -> None:
        """Admit a job that the caller has classified as not using a GPU."""
        self._preflight_host(job, cpu_only=True)

    def _preflight_host(self, job: Job, *, cpu_only: bool) -> None:
        free_ram = self.host.free_ram_gb()
        if free_ram < job.required_ram_gb:
            remediation = (
                "Free host RAM or close host-memory consumers, then retry the stage or "
                "reduce its host-memory requirement."
                if cpu_only else None
            )
            raise JobError(JobErrorKind.OUT_OF_MEMORY,
                           f"free host RAM precondition failed: {free_ram:.2f} GB available, "
                           f"{job.required_ram_gb:.2f} GB required",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id,
                           remediation=remediation)
        free_disk = self.host.free_disk_gb(self.root.path)
        disk_required = job.required_disk_gb + self.settings.budget.min_free_disk_gb
        if free_disk < disk_required:
            raise JobError(JobErrorKind.DISK_EXHAUSTED,
                           f"free disk precondition failed: {free_disk:.2f} GB available, "
                           f"{disk_required:.2f} GB required",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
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
            if project_size + job.required_disk_gb > self.settings.budget.disk_ceiling_gb:
                raise JobError(JobErrorKind.BUDGET_EXCEEDED,
                               "project disk ceiling would be exceeded by this job",
                               job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)

    def run(self, job: Job, worker_fn: Callable[[Job], T], *,
            partial_artifacts: Sequence[Path] = (),
            startup_allowance_seconds: float | None = None,
            on_success: Callable[[T], None] | None = None,
            journal_terminal: bool = True) -> T:
        if startup_allowance_seconds is not None:
            try:
                finite_allowance = math.isfinite(startup_allowance_seconds)
            except (OverflowError, TypeError):
                finite_allowance = False
            if (isinstance(startup_allowance_seconds, bool)
                    or not isinstance(startup_allowance_seconds, (int, float))
                    or not finite_allowance or startup_allowance_seconds < 0):
                raise ValueError("startup_allowance_seconds must be a finite nonnegative number")
        startup_allowance = (
            self.settings.resources.startup_allowance_seconds
            if startup_allowance_seconds is None
            else startup_allowance_seconds
        )
        self._transition(job, "queued")
        budget_key = job.shot_id or job.job_id
        try:
            shot_remaining, episode_remaining = self._remaining_budget(job, budget_key)
            if shot_remaining <= 0:
                raise self._budget_exhausted(job, "per-shot")
            if episode_remaining <= 0:
                raise self._budget_exhausted(job, "per-episode")
            self.preflight(job)
        except JobError as error:
            if journal_terminal:
                self._transition(job, "failed", error=error)
            raise
        deadline = self.clock() + self.settings.budget.per_shot_wall_clock_seconds
        last_error: JobError | None = None
        retry_policy = None
        acquired_here = False
        attempt: LeaseAttempt | None = None
        release_failed = False
        while True:
            now = self.clock()
            if now >= deadline:
                last_error = JobError(JobErrorKind.BUDGET_EXCEEDED, "per-shot wall-clock budget exceeded",
                                      job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
                break
            shot_remaining, episode_remaining = self._remaining_budget(job, budget_key)
            remaining_gpu = min(shot_remaining, episode_remaining)
            if remaining_gpu <= 0:
                last_error = self._budget_exhausted(
                    job, "per-shot" if shot_remaining <= episode_remaining else "per-episode",
                )
                break
            # Lease contention consumes the ordinary wall-clock allowance, not the
            # GPU-minute ledger. GPU allowance is recomputed once the lease is held.
            acquired_here = False
            release_failed = False
            watch_thread: threading.Thread | None = None
            watch_done: threading.Event | None = None
            retained_after_cuda_error = False
            try:
                if job.attempts >= self.settings.budget.retries_per_shot + 1:
                    raise JobError(JobErrorKind.BUDGET_EXCEEDED, "per-shot attempt ceiling reached",
                                   job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
                job.attempts += 1
                try:
                    self.lease.acquire(timeout_seconds=max(0.0, deadline - self.clock()))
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
                attempt = self.lease.attempt
                # Recorded the moment the lease is held, not after preflight: a preflight that
                # fails while the release then also fails left a terminal record claiming no
                # holder for a lease that was genuinely still held.
                job.lease_holder_pid = self.lease.worker.pid()
                start = self.clock()
                # Re-read after any bounded lease wait: another queue may have used
                # the remaining project budget while this attempt waited for admission.
                shot_remaining, episode_remaining = self._remaining_budget(job, budget_key)
                remaining_gpu = min(shot_remaining, episode_remaining)
                if remaining_gpu <= 0:
                    raise self._budget_exhausted(
                        job, "per-shot" if shot_remaining <= episode_remaining else "per-episode",
                    )
                gpu_deadline = start + remaining_gpu
                attempt_deadline = min(deadline, gpu_deadline)
                deadline_message = (
                    "remaining per-shot/per-episode GPU-minute budget exceeded"
                    if gpu_deadline < deadline else "per-shot wall-clock budget exceeded"
                )
                if start >= attempt_deadline:
                    raise JobError(JobErrorKind.BUDGET_EXCEEDED, "GPU-minute budget exhausted before worker start",
                                   job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
                self._persist(job)
                self.preflight(job)
                self._transition(job, "running")
                try:
                    self._watch_context.startup_allowance_seconds = startup_allowance
                    self._watch_context.deadline_message = deadline_message
                    try:
                        result = self._watch(worker_fn, job, attempt_deadline)
                    finally:
                        watch_thread = getattr(self._watch_context, "worker_thread", None)
                        watch_done = getattr(self._watch_context, "worker_done", None)
                        for attr in (
                            "startup_allowance_seconds",
                            "deadline_message",
                            "worker_thread",
                            "worker_done",
                        ):
                            if hasattr(self._watch_context, attr):
                                delattr(self._watch_context, attr)
                except JobError as error:
                    last_error = JobError.from_exception(error, job_id=job.job_id,
                                                         shot_id=job.shot_id, run_id=job.run_id)
                    retained_after_cuda_error = (
                        last_error.kind is JobErrorKind.OUT_OF_MEMORY
                        or "cuda error" in last_error.message.lower()
                    )
                    if (last_error.kind is JobErrorKind.INTERNAL
                            and "watchdog could not confirm worker stopped" in last_error.message):
                        try:
                            self._charge_budget(job, budget_key, self.clock() - start)
                        except Exception as charge_error:  # noqa: BLE001 - a ledger failure annotates the primary job error.
                            last_error.add_note(
                                f"GPU usage ledger update also failed: "
                                f"{type(charge_error).__name__}: {charge_error}"
                            )
                        release_failed = True
                        break
                    self._charge_budget(job, budget_key, self.clock() - start)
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
                    budget_attempt_limit = self.settings.budget.retries_per_shot + 1
                    if (self.attempt_limit is None and policy is not None
                            and job.attempts >= budget_attempt_limit < policy.max_attempts):
                        last_error = JobError(JobErrorKind.BUDGET_EXCEEDED,
                                              "per-shot attempt ceiling reached",
                                              job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
                    effective_limit = min(
                        self.attempt_limit or budget_attempt_limit,
                        policy.max_attempts if policy else 1,
                    )
                    if not last_error.retryable or job.attempts >= effective_limit:
                        break
                    retry_policy = last_error.kind.policy.retry
                    if retry_policy is not None:
                        time.sleep(retry_policy.delay_before_retry(job.attempts))
                    self._transition(job, "queued", error=last_error)
                else:
                    self._charge_budget(job, budget_key, self.clock() - start)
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
                    self._transition(job, "completed")
                    return result
            except Exception as exc:  # noqa: BLE001 - worker callables may expose arbitrary failure types.
                if isinstance(exc, JobError):
                    last_error = exc
                else:
                    last_error = JobError.from_exception(exc, job_id=job.job_id,
                                                         shot_id=job.shot_id, run_id=job.run_id)
                retained_after_cuda_error = retained_after_cuda_error or (
                    last_error.kind is JobErrorKind.OUT_OF_MEMORY
                    or "cuda error" in last_error.message.lower()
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
                budget_attempt_limit = self.settings.budget.retries_per_shot + 1
                if (self.attempt_limit is None and retry_policy is not None
                        and job.attempts >= budget_attempt_limit < retry_policy.max_attempts):
                    last_error = JobError(JobErrorKind.BUDGET_EXCEEDED, "per-shot attempt ceiling reached",
                                          job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
                effective_limit = min(
                    self.attempt_limit or budget_attempt_limit,
                    retry_policy.max_attempts if retry_policy else 1,
                )
                if not last_error.retryable or job.attempts >= effective_limit:
                    break
                if retry_policy is not None:
                    time.sleep(retry_policy.delay_before_retry(job.attempts))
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
        # The pid is NOT cleared here. `_release_lease` clears it exactly when a release
        # succeeds, so a terminal record still naming a pid means the lease is genuinely
        # still held by it — which is precisely the case an operator has to clean up.
        # Clearing unconditionally here erased that, in the one record that reports it.
        # A caller with terminal receipts to write passes journal_terminal=False and
        # journals the terminal state itself, after those receipts. Journalling it here
        # first would let a crash in between leave a terminal job with no receipt, which
        # restart reconciliation (it only replays queued/running jobs) cannot repair.
        if last_error.kind is JobErrorKind.CANCELLED:
            try:
                self.quarantine.quarantine(partial_artifacts)
            finally:
                if journal_terminal:
                    self._transition(job, "cancelled", error=last_error)
        elif journal_terminal:
            self._transition(job, "failed", error=last_error)
        raise last_error

    def _release_lease(self, job: Job, *, after_cuda_error: bool = False) -> None:
        """Release the lease and clear the pid together, so the field cannot go stale.

        `lease_holder_pid` means "the pid holding the lease now". It was set beside the
        acquisition but cleared at only one of three exits, so a completed record — and a
        re-queued one between attempts — kept naming a pid that had already let go.
        Pairing the two here is what keeps them from drifting apart again.

        If the release raises, the pid is deliberately left in place: a measured release
        failure means the lease is still held, and the record should still say by whom.
        """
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
    ) -> None:
        """Watch a retained worker/process tree and release the GPU slot once its exit is confirmed."""
        retained = attempt if attempt is not None else self.lease.attempt
        if retained is None:
            return
        try:
            with self.lease.retained_attempt(retained) as release:
                if release is None:
                    return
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
                            self._snapshot_worker_descendants()
                            if ((watch_done is None or watch_done.is_set())
                                    and (watch_thread is None or not watch_thread.is_alive())
                                    and self._worker_tree_exited()):
                                release(
                                    self.settings.resources.vram_floor_mb,
                                    self.settings.resources.vram_release_timeout_seconds,
                                    after_cuda_error=after_cuda_error,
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

    def _watch(self, worker_fn: Callable[[Job], T], job: Job, deadline: float) -> T:
        """Run work in a managed thread; detect stalls and require confirmed worker stop."""
        result: list[T] = []
        errors: list[BaseException] = []
        done = threading.Event()
        deadline_message = getattr(
            self._watch_context,
            "deadline_message",
            "per-shot wall-clock budget exceeded",
        )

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
        last_progress = job.progress
        startup_started = self.clock()
        last_change = startup_started
        startup_complete = False
        last_persisted_progress = float(job.progress)
        last_persisted_at = time.monotonic()
        thread.start()
        last_heartbeat = time.monotonic()
        configured_floor = self.settings.resources.throughput_floor_per_second
        startup_allowance_seconds = getattr(
            self._watch_context,
            "startup_allowance_seconds",
            self.settings.resources.startup_allowance_seconds,
        )
        while not done.wait(0.01):
            now = self.clock()
            if now >= deadline:
                # Adapter supervisors expose a nonblocking stop request; the held-lease
                # cleanup below joins and verifies shutdown. Legacy worker controls without
                # that seam must synchronously confirm termination before the attempt retires.
                self._stop_worker_fail_closed(
                    message="watchdog could not confirm worker stopped before hard deadline",
                    prefer_request_stop=True,
                )
                raise JobError(JobErrorKind.BUDGET_EXCEEDED, deadline_message)
            if configured_floor > 0:
                if not startup_complete:
                    if job.progress > last_progress:
                        last_progress, last_change = job.progress, now
                        startup_complete = True
                    elif now - startup_started >= startup_allowance_seconds:
                        self._fail_throughput_stall()
                elif job.progress > last_progress:
                    progress_rate = (job.progress - last_progress) / max(now - last_change, 1e-9)
                    last_progress, last_change = job.progress, now
                    if progress_rate < configured_floor:
                        self._fail_throughput_stall()
                elif job.progress >= 1.0:
                    # All expected artifacts are complete; allow process teardown and
                    # verification to finish under the hard deadline.
                    pass
                elif now - last_change >= 1.0 / configured_floor:
                    self._fail_throughput_stall()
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
            now_monotonic = time.monotonic()
            if (
                current_progress > last_persisted_progress
                and (
                    current_progress - last_persisted_progress >= 0.05
                    or current_progress >= 1.0
                    or now_monotonic - last_persisted_at >= 2.0
                )
            ):
                self._persist(job)
                last_persisted_progress = current_progress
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

    def _fail_throughput_stall(self) -> None:
        self._stop_worker_fail_closed(
            message="throughput watchdog could not confirm worker stopped",
            prefer_request_stop=False,
        )
        raise JobError(JobErrorKind.BUDGET_EXCEEDED,
                       "VRAM thrash suspected: job progress rate fell below configured floor")

    def _remaining_budget(self, job: Job, key: str) -> tuple[float, float]:
        """Return finite, nonnegative remaining shot and episode GPU seconds."""
        path = "jobs/budgets.json"
        with self._budget_lock:
            budget = self._read_budget(path)
        shot_seconds = _budget_seconds(budget["shot_seconds"].get(key, 0), "shot_seconds", key)
        episode_key = job.episode_id or job.run_id or "unassigned"
        episode_seconds = _budget_seconds(
            budget["episode_seconds"].get(episode_key, 0), "episode_seconds", episode_key,
        )
        shot_limit = self.settings.budget.gpu_minutes_per_shot * 60
        episode_limit = self.settings.budget.gpu_minutes_per_episode * 60
        if (not math.isfinite(shot_limit) or shot_limit <= 0
                or not math.isfinite(episode_limit) or episode_limit <= 0):
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "configured GPU-minute ceilings must be finite and positive")
        shot_remaining = max(0.0, shot_limit - shot_seconds)
        episode_remaining = max(0.0, episode_limit - episode_seconds)
        if not math.isfinite(shot_remaining) or not math.isfinite(episode_remaining):
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "remaining GPU-minute budgets must be finite")
        return shot_remaining, episode_remaining

    def _read_budget(self, path: str) -> dict[str, dict[str, object]]:
        try:
            budget = json.loads(self.root.read_text(path, encoding="utf-8"))
        except FileNotFoundError:
            return {"shot_seconds": {}, "episode_seconds": {}}
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "jobs/budgets.json is not valid JSON", cause=exc) from exc
        if (not isinstance(budget, dict)
                or not isinstance(budget.get("shot_seconds"), dict)
                or not isinstance(budget.get("episode_seconds"), dict)):
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "jobs/budgets.json must contain shot_seconds and episode_seconds objects")
        return budget

    def _budget_exhausted(self, job: Job, scope: str) -> JobError:
        return JobError(JobErrorKind.BUDGET_EXCEEDED, f"{scope} GPU-minute ceiling exhausted",
                        job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)

    def _charge_budget(self, job: Job, key: str, elapsed: float) -> None:
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
            raise JobError(JobErrorKind.INTERNAL, "measured lease duration must be finite and nonnegative",
                           job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
        path = "jobs/budgets.json"
        episode_key = job.episode_id or job.run_id or "unassigned"
        with self._budget_lock:
            budget = self._read_budget(path)
            shot_seconds = _budget_seconds(budget["shot_seconds"].get(key, 0), "shot_seconds", key) + elapsed
            episode_seconds = _budget_seconds(
                budget["episode_seconds"].get(episode_key, 0), "episode_seconds", episode_key,
            ) + elapsed
            # Record the measured consumption before enforcing the hard cap. A job
            # that overruns must not make its consumed GPU time disappear.
            budget["shot_seconds"][key] = shot_seconds
            budget["episode_seconds"][episode_key] = episode_seconds
            self.root.write_text(path, json.dumps(budget, sort_keys=True, indent=2))
        if shot_seconds > self.settings.budget.gpu_minutes_per_shot * 60:
            raise self._budget_exhausted(job, "per-shot")
        if episode_seconds > self.settings.budget.gpu_minutes_per_episode * 60:
            raise self._budget_exhausted(job, "per-episode")

    def _transition(self, job: Job, state: str, *, error: JobError | None = None) -> None:
        if job.owner_pid is None and job.owner_create_time is None:
            job.owner_pid, job.owner_create_time = self.owner_pid, self.owner_create_time
        job.state = state
        stamp_job_state(job, state)
        job.error_kind = error.kind.value if error else None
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

