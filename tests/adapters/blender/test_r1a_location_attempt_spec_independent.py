"""Round 1a item B6: a Location build retry never reuses a failed attempt's folder, and a
still-locked sandbox cache file is a warning, never a failed build.

Written from the round 1a brief only. The adapter is replaced by a fake that mimics the real
adapter's rule (a run folder that already has output is refused), so the test checks what the
runner and queue do with a retryable first failure.
"""

from __future__ import annotations

import errno
import logging
import os
import pathlib
from pathlib import Path

import pytest

from orchestrator.adapters.blender import appcontainer
from orchestrator.domain.entities import Location
from orchestrator.jobs.journal import read_job
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.runner import AdapterKind, AdapterRequest
from tests.service.conftest import env  # noqa: F401  (pytest fixture)
from tests.service.test_adapter_integration import (  # noqa: F401  (autouse fixture)
    _render_payloads,
    _shot,
)


class _FolderGuardingLocationAdapter:
    """Fails retryably after leaving output in its run folder, like a cleanup failure would."""

    def __init__(self, root) -> None:
        self.root = root
        self.attempts: list[tuple[str, str]] = []  # (job run_id, outcome)
        self.fail_first_n = 1_000

    def invoke(self, request, job, *, queue):
        run_rel = f"generations/{job.run_id}"
        if self.root.resolve(run_rel).exists():
            self.attempts.append((job.run_id, "refused-existing-folder"))
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location build run {job.run_id!r} already has output files; submit a new run",
            )
        self.root.make_dir(run_rel)
        self.root.write_text(f"{run_rel}/build.log", "attempt output")
        if len([a for a in self.attempts if a[1] == "failed"]) < self.fail_first_n:
            self.attempts.append((job.run_id, "failed"))
            raise JobError(
                JobErrorKind.WORKER_UNREACHABLE,
                "WinError 32: cache file is held open by another process",
            )
        self.attempts.append((job.run_id, "ok"))
        raise AssertionError("this fake only models failing attempts")

    def close(self) -> None:
        pass


def _submit_build(env, run_id: str):
    location = env.store.load(Location, "loc-test")
    return env.runner.submit("p1", AdapterRequest(
        kind=AdapterKind.LOCATION_BUILD,
        payload={"run_id": run_id},
        record_id=location.location_id,
        record_version=location.version,
        episode_id=None,
        binding="location",
    ))


def _wait_idle(env) -> None:
    env.runner.drain()


def test_a_retryable_first_failure_never_makes_a_second_attempt_fail_on_the_old_folder(env) -> None:
    _shot(env.store)
    adapter = _FolderGuardingLocationAdapter(env.root)
    env.registry.adapter = adapter
    job = _submit_build(env, "build-retry-1")
    _wait_idle(env)

    outcomes = [outcome for _run, outcome in adapter.attempts]
    assert "refused-existing-folder" not in outcomes, (
        f"attempt 2 reused attempt 1's run folder: {adapter.attempts}"
    )
    record = read_job(env.root, job.job_id)
    assert "already has output files" not in str(record.get("error_message")), record
    if len(adapter.attempts) > 1:
        # A retrying design must give each attempt its own folder.
        run_ids = [run for run, _ in adapter.attempts]
        assert len(set(run_ids)) == len(run_ids), f"attempts shared a run folder: {run_ids}"


def test_a_single_attempt_failure_tells_the_ai_how_to_retry(env) -> None:
    _shot(env.store)
    adapter = _FolderGuardingLocationAdapter(env.root)
    env.registry.adapter = adapter
    job = _submit_build(env, "build-retry-2")
    _wait_idle(env)

    record = read_job(env.root, job.job_id)
    assert record["state"] in {"failed", "completed"}
    if record["state"] == "failed":
        assert len(adapter.attempts) == 1, "a failed attempt that left output must not be re-run in place"
        message = str(record.get("error_message") or "").lower()
        assert "run_id" in message or "new run" in message or "new build" in message, message


def test_the_real_adapter_still_refuses_to_build_into_a_used_run_folder() -> None:
    source = (
        Path(__file__).resolve().parents[3]
        / "orchestrator" / "adapters" / "blender" / "location_builder.py"
    ).read_text(encoding="utf-8")
    assert "already has output files" in source, "the guard against overwriting output must stay"
    assert "new run" in source[source.index("already has output files"):][:300].lower()


# --- B6: a locked cache file is a warning, not a failure --------------------------------


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    local = tmp_path / "LocalAppData"
    profile_dir = local / "Packages" / "shotwright.test.profile"
    profile_dir.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    return profile_dir


def _locked_error() -> PermissionError:
    return PermissionError(
        errno.EACCES,
        "The process cannot access the file because it is being used by another process",
        None, 32,
    )


def _plant_locked_cache_file(profile: Path) -> Path:
    cache = profile / "AC" / "NVIDIA" / "GLCache" / "ab"
    cache.mkdir(parents=True)
    held = cache / "held-open.toc"
    held.write_bytes(b"opened by the NVIDIA driver in the sandboxed process")
    return held


def test_a_still_locked_cache_file_after_cleanup_does_not_fail_the_build(
    profile: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    held = _plant_locked_cache_file(profile)
    real_unlink = pathlib.Path.unlink

    def locked_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self.name == held.name:
            raise _locked_error()
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pathlib.Path, "unlink", locked_unlink)
    with caplog.at_level(logging.WARNING):
        appcontainer.prepare_profile_caches(profile.name)  # must not raise
    assert held.exists(), "a file that stays locked cannot be deleted"
    assert any(
        record.levelno >= logging.WARNING and "held-open.toc" in record.getMessage()
        for record in caplog.records
    ), "the leftover file must be reported as a warning"


def test_a_cache_file_that_is_released_a_moment_later_is_removed_after_a_short_retry(
    profile: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = _plant_locked_cache_file(profile)
    real_unlink = pathlib.Path.unlink
    attempts: list[int] = []

    def briefly_locked(self: Path, *args: object, **kwargs: object) -> None:
        if self.name == held.name:
            attempts.append(1)
            if len(attempts) <= 2:
                raise _locked_error()
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pathlib.Path, "unlink", briefly_locked)
    appcontainer.prepare_profile_caches(profile.name)
    assert len(attempts) >= 3, "WinError 32 must be retried briefly"
    assert not held.exists(), "once the lock is released the file is removed"


def test_the_retry_is_brief_not_a_long_stall(
    profile: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    held = _plant_locked_cache_file(profile)
    real_unlink = pathlib.Path.unlink

    def always_locked(self: Path, *args: object, **kwargs: object) -> None:
        if self.name == held.name:
            raise _locked_error()
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pathlib.Path, "unlink", always_locked)
    started = time.monotonic()
    appcontainer.prepare_profile_caches(profile.name)
    assert time.monotonic() - started < 15.0


def test_an_unrelated_permission_error_is_not_swallowed_as_a_locked_file(
    profile: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A file that is not read-only and fails with an error other than a sharing violation is
    # a real problem and must still surface rather than become a quiet warning.
    held = _plant_locked_cache_file(profile)
    real_unlink = pathlib.Path.unlink

    def broken_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self.name == held.name:
            raise OSError(errno.EIO, "disk read error")
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pathlib.Path, "unlink", broken_unlink)
    with pytest.raises((OSError, ValueError, JobError)):
        appcontainer.prepare_profile_caches(profile.name)
    assert os.path.exists(held)
