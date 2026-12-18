"""Audit batch 2 jobs findings J2-J5, written from the brief only."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from orchestrator.domain.entities import Job
from orchestrator.jobs import runtime_ownership
from orchestrator.jobs.gpu_slot import GpuExecutionSlot, GpuSlotBusy
from orchestrator.jobs.lease import GpuLease
from orchestrator.jobs.runtime_ownership import (
    RUNTIME_OWNER_FILE,
    remove_contained_tree,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from tests.jobs.test_lease import FakeNvml, FakeWorker, make_settings
from tests.jobs.test_queue import build, lease_is_free, make_job, persisted


# --- J2: ownership marker is deleted last ---------------------------------------------


def test_j2_partial_runtime_removal_keeps_the_owner_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ProjectRoot(tmp_path)
    runtime = tmp_path / "runtime" / "trellis-abc"
    runtime.mkdir(parents=True)
    (runtime / RUNTIME_OWNER_FILE).write_text("{}", encoding="utf-8")
    for name in ("a.bin", "b.bin", "z.pyd"):
        (runtime / name).write_bytes(b"x")

    real_remove = os.remove
    real_unlink = Path.unlink

    def locked(path: object) -> None:
        if str(path).endswith("z.pyd"):
            raise PermissionError("locked")
        real_remove(path)  # type: ignore[arg-type]

    def locked_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self.name == "z.pyd":
            raise PermissionError("locked")
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "remove", locked)
    monkeypatch.setattr(os, "unlink", locked)
    monkeypatch.setattr(Path, "unlink", locked_unlink)

    with pytest.raises(OSError):
        remove_contained_tree(root, "runtime/trellis-abc")

    assert (runtime / "z.pyd").exists()
    assert (runtime / RUNTIME_OWNER_FILE).exists(), "marker must survive a partial removal"
    assert runtime_ownership  # module imported for the public seam


# --- J3: the execution slot is always released ----------------------------------------


class RecordingSlot(GpuExecutionSlot):
    def __init__(self, root: ProjectRoot) -> None:
        super().__init__(root)
        self.released = 0

    def release(self) -> None:
        self.released += 1
        super().release()


def test_j3_release_after_ownership_loss_still_releases_execution_slot(tmp_path: Path) -> None:
    root = ProjectRoot(tmp_path)
    nvml = FakeNvml()
    slot = RecordingSlot(root)
    lease = GpuLease(
        root, make_settings(), nvml=nvml, worker=FakeWorker(nvml),
        pid_alive=lambda _p: True, execution_slot=slot,
    )
    lease.acquire(0.5)
    # Another process steals the lease record: the heartbeat discovers the loss.
    root.write_text("jobs/gpu_lease.json", '{"token": "someone-else", "pid": 1, "heartbeat": 1e12, "ttl": 30}')
    with pytest.raises(JobError):
        lease.heartbeat()

    lease.release(1024, 0.2)

    assert slot.released >= 1, "GPU execution slot leaked after ownership loss"
    # The slot can be taken again (the retry must not see 'already holds the GPU slot').
    other = GpuExecutionSlot(root)
    other.acquire(0.2)
    other.release()


def test_j3_transient_heartbeat_oserror_does_not_end_a_live_attempt(tmp_path: Path) -> None:
    env = build(tmp_path)
    env.lease.ttl_seconds = 0.3  # heartbeat interval floor is 1 s

    def flaky_heartbeat() -> None:
        raise OSError("transient disk error")

    env.lease.heartbeat = flaky_heartbeat  # type: ignore[method-assign]
    env.queue.clock = time.monotonic

    def work(_j: Job) -> str:
        time.sleep(1.6)
        return "done"

    assert env.queue.run(make_job(job_id="hb"), work) == "done"
    assert persisted(env.root, "hb")["state"] == "completed"


# --- J5: lease/slot acquisition failures are classified --------------------------------


def test_j5_gpu_slot_busy_is_classified_and_retried_not_escaped(tmp_path: Path) -> None:
    env = build(tmp_path)
    calls: list[int] = []

    def busy(timeout_seconds: float) -> None:
        calls.append(1)
        raise GpuSlotBusy("shared GPU execution slot is busy")

    env.lease.acquire = busy  # type: ignore[method-assign]
    job = make_job(job_id="busy")
    with pytest.raises(JobError) as info:
        env.queue.run(job, lambda _j: "never")
    assert not isinstance(info.value, GpuSlotBusy)
    assert len(calls) >= 2, "a busy slot is transient and must be retried under the policy"
    assert persisted(env.root, "busy")["state"] == "failed"


def test_j5_busy_slot_recovers_when_it_frees(tmp_path: Path) -> None:
    env = build(tmp_path)
    real_acquire = env.lease.acquire
    state = {"n": 0}

    def sometimes_busy(timeout_seconds: float) -> None:
        state["n"] += 1
        if state["n"] == 1:
            raise GpuSlotBusy("busy")
        real_acquire(timeout_seconds)

    env.lease.acquire = sometimes_busy  # type: ignore[method-assign]
    assert env.queue.run(make_job(job_id="recover"), lambda _j: "ok") == "ok"
    assert lease_is_free(env)


# --- J4: files vanishing mid-walk are ignored ------------------------------------------


def test_j4_preflight_ignores_files_deleted_mid_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = build(tmp_path)
    (tmp_path / "keep.bin").write_bytes(b"x" * 10)
    real_walk = os.walk

    def walk_with_ghost(*args: object, **kwargs: object):
        for current, dirs, files in real_walk(*args, **kwargs):  # type: ignore[arg-type]
            yield current, dirs, [*files, "vanished-during-walk.bin"]

    monkeypatch.setattr(os, "walk", walk_with_ghost)
    env.queue.preflight(make_job())
