"""Independent spec test: robustness of abandoned Location staging cleanup (fix round 10).

An abandoned staging folder (its owner proven dead) is recovered and deleted by the
builder's sweep. Spec under test: cleanup keeps going past an undeletable entry, clears the
read-only attribute the sandbox set, never follows or modifies a reparse point's target,
backs off per journal entry (attempt count + next-attempt time) so a stuck folder is not
rescanned before every build, never blocks a new build, and never leaves the run's report
and its ``GenerationRun`` receipt disagreeing.

Only the process-liveness probe, the builder clock and (for the "undeletable" cases) the
single deletion primitive ``os.unlink`` are replaced; staging, journal, recovery, report and
receipt code run for real. The deletion wrapper delegates to the real call for every path but
the one it is told to refuse.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator.adapters.blender import location_builder
from orchestrator.adapters.blender.location_builder import LocationBuildAdapter, LocationBuildRequest
from orchestrator.domain.entities import GenerationRun, Job
from orchestrator.jobs.journal import append_job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import parse_settings
from orchestrator.service.runner import get_location_build_report
from orchestrator.store.json_store import ProjectStore
from tests.adapters.blender.test_location_build_staging_spec_independent import _FakeSandbox
from tests.location_support import make_location

T0 = 1_800_000_000.0
_LOCATION_ID = "loc-stage"
_RUN_ID = "abandoned-run-1"
_JOB_ID = "job-abandoned-1"

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows junctions/attributes")


class _Clock:
    """Stands in for the ``time`` module as seen by the builder; everything else delegates."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def __getattr__(self, name: str):
        import time as real_time

        return getattr(real_time, name)


class _Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "project").mkdir()
        self.root = ProjectRoot(tmp_path / "project")
        self.store = ProjectStore(self.root)
        self.store.create(make_location(_LOCATION_ID))
        self.monkeypatch = monkeypatch
        self.clock = _Clock(T0)
        monkeypatch.setattr(location_builder, "time", self.clock)
        monkeypatch.setattr(location_builder, "process_identity_status", lambda *_a: "dead")
        self.refused: set[Path] = set()
        self.unlink_calls: list[Path] = []
        real_unlink = os.unlink

        def unlink(path, *args, **kwargs):
            resolved = Path(path)
            self.unlink_calls.append(resolved)
            if resolved in self.refused:
                raise PermissionError(5, "refused by test", str(path))
            return real_unlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "unlink", unlink)

    def calls_for(self, path: Path) -> int:
        return sum(1 for call in self.unlink_calls if call == path)

    def abandon(self, job_id: str = _JOB_ID, run_id: str = _RUN_ID) -> Path:
        """An abandoned staging folder: journal entry, dead-owner job and its request file."""
        script_hash = hashlib.sha256(b"script").hexdigest()
        relative = location_builder._register_staging(self.root, {
            "job_id": job_id, "run_id": run_id, "location_id": _LOCATION_ID,
            "location_version": 1, "script_sha256": script_hash,
            "input_hashes": {"script": script_hash},
        })
        append_job(self.root, Job(
            job_id=job_id, type="location_build", run_id=run_id, target_id=_LOCATION_ID,
            state="running", owner_pid=2_000_000_000, owner_create_time=1.0,
        ))
        self.root.write_text(f"state/jobs/requests/{job_id}.json", json.dumps({
            "schema_version": 1, "kind": "location_build", "binding": "location",
            "record_id": _LOCATION_ID, "record_version": 1, "payload": {"run_id": run_id},
        }))
        return self.root.resolve(relative)

    def sweep(self, at: float) -> None:
        self.clock.now = at
        location_builder.recover_location_staging(self.root)

    def journal(self) -> list[dict]:
        return location_builder._read_staging_journal(self.root)


@pytest.fixture
def env(tmp_path, monkeypatch) -> _Env:
    return _Env(tmp_path, monkeypatch)


def _populate(stage: Path, names: list[str]) -> dict[str, Path]:
    files = {}
    for name in names:
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"data " + name.encode())
        files[name] = path
    return files


def _backoff_fields(entry: dict) -> tuple[int, float]:
    attempts = [v for k, v in entry.items() if "attempt" in k and type(v) is int]
    next_at = [v for k, v in entry.items() if "next" in k and type(v) in (int, float)]
    assert attempts, f"journal entry records no attempt count: {entry}"
    assert next_at, f"journal entry records no next-attempt time: {entry}"
    return attempts[0], float(next_at[0])


def test_cleanup_continues_past_an_undeletable_entry_and_records_it(env: _Env) -> None:
    stage = env.abandon()
    files = _populate(stage, [
        "a/one.txt", "a/b/two.txt", "a/b/three.txt", "stuck/keep.bin", "z/last.txt", "top.txt",
    ])
    env.refused.add(files["stuck/keep.bin"])

    env.sweep(T0)

    survivors = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
    assert survivors == ["stuck/keep.bin"], f"everything deletable must go, left: {survivors}"
    entries = env.journal()
    assert [e["stage_relative"] for e in entries] == [f"tmp/location-build-staging/{stage.name}"]
    run = env.store.load(GenerationRun, _RUN_ID)
    cleanup = env.root.resolve(run.settings["cleanup_report_path"]).read_text(encoding="utf-8")
    assert "keep.bin" in cleanup, "the cleanup diagnostics must record what could not be deleted"


@windows_only
def test_read_only_file_is_cleared_and_deleted(env: _Env) -> None:
    stage = env.abandon()
    files = _populate(stage, ["work/author/locked.txt", "work/author/plain.txt"])
    os.chmod(files["work/author/locked.txt"], stat.S_IREAD)

    env.sweep(T0)

    assert not stage.exists(), "a read-only file must not make the folder undeletable"
    assert env.journal() == []


@windows_only
def test_junction_is_removed_without_touching_its_target(env: _Env, tmp_path: Path) -> None:
    import _winapi

    stage = env.abandon()
    _populate(stage, ["plain.txt"])
    target = tmp_path / "outside-target"
    target.mkdir()
    victim = target / "precious.txt"
    victim.write_bytes(b"precious")
    os.chmod(victim, stat.S_IREAD)
    _winapi.CreateJunction(str(target), str(stage / "link"))
    assert (stage / "link" / "precious.txt").exists()

    try:
        env.sweep(T0)

        assert not stage.exists(), "the junction and the rest of the folder must be removed"
        assert victim.read_bytes() == b"precious", "the junction target must be untouched"
        assert not os.stat(victim).st_mode & stat.S_IWRITE, (
            "the target's read-only attribute must not be cleared"
        )
    finally:
        os.chmod(victim, stat.S_IWRITE)


def test_failed_cleanup_backs_off_per_entry_and_retries_after_the_deadline(env: _Env) -> None:
    stage = env.abandon()
    files = _populate(stage, ["ok.txt", "stuck.txt"])
    stuck = files["stuck.txt"]
    env.refused.add(stuck)

    env.sweep(T0)
    first_calls = env.calls_for(stuck)
    assert first_calls >= 1, "the first sweep must attempt the stuck file"
    attempts, next_at = _backoff_fields(env.journal()[0])
    assert attempts >= 1 and next_at > T0

    # Immediately afterwards: no retry, neither by sweep nor by recovery at start-up.
    env.sweep(T0 + 1)
    env.sweep(T0 + 1)
    assert env.calls_for(stuck) == first_calls, "an entry in backoff must not be retried"
    assert _backoff_fields(env.journal()[0]) == (attempts, next_at), "skipping must not advance the schedule"

    # After the deadline the entry is retried, and succeeds once the obstacle is gone.
    env.sweep(next_at + 1)
    assert env.calls_for(stuck) > first_calls, "a due entry must be retried"
    attempts_2, next_at_2 = _backoff_fields(env.journal()[0])
    assert attempts_2 > attempts, "a failed retry must increase the attempt count"
    assert next_at_2 > next_at + 1, "the next deadline must move forward"

    env.refused.clear()
    env.sweep(next_at_2 + 1)
    assert not stage.exists()
    assert env.journal() == []


def test_one_stuck_abandoned_folder_does_not_stop_a_new_build(tmp_path, monkeypatch) -> None:
    env = _Env(tmp_path, monkeypatch)
    stage = env.abandon()
    stuck = _populate(stage, ["stuck.txt"])["stuck.txt"]
    env.refused.add(stuck)

    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"x")
    settings = parse_settings({"binaries": {"blender_exe": str(blender)}})
    adapter = LocationBuildAdapter(env.root, settings, store=env.store)
    sandbox = _FakeSandbox()
    identity = SimpleNamespace(sid_text="S-1-15-2-1", sid_handle=0, close=lambda: None)
    monkeypatch.setattr(location_builder, "launch_appcontainer_process", sandbox)
    monkeypatch.setattr(location_builder, "ensure_appcontainer_profile", lambda _n: identity)
    monkeypatch.setattr(location_builder, "prepare_profile_caches", lambda _n: tmp_path / "cache")
    monkeypatch.setattr(location_builder, "check_blender_appcontainer_readiness", lambda _e: None)
    monkeypatch.setattr(location_builder, "grant_run_access", lambda *_a, **_k: None)
    queue = SimpleNamespace(
        root=env.root, settings=settings,
        lease=SimpleNamespace(worker=adapter.worker, _owned=True),
    )
    request = LocationBuildRequest(location_id=_LOCATION_ID, location_version=1, run_id="new-build-1")
    job = Job(job_id="job-new", type="blender_location_build", run_id="new-build-1", target_id=_LOCATION_ID)

    result = adapter.build_managed(request, job, queue=queue)

    assert result.success, f"{result.error_kind}: {result.error_message}"
    assert [item["script"] for item in sandbox.launches] == ["location_worker.py", "location_inspector.py"]
    assert stuck.exists(), "the stuck folder stays for a later retry"
    remaining = [e["stage_relative"] for e in env.journal()]
    assert f"tmp/location-build-staging/{stage.name}" in remaining
    assert env.calls_for(stuck) >= 1, "the build's sweep did attempt the due stuck entry"


def _assert_receipt_matches_disk(env: _Env) -> GenerationRun:
    run = env.store.load(GenerationRun, _RUN_ID)
    assert run.output_hashes and set(run.output_paths) == set(run.output_hashes)
    for relative, expected in run.output_hashes.items():
        data = env.root.resolve(relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected, f"{relative} does not match its receipt"
    report_path = run.settings["report_path"]
    assert report_path in run.output_hashes
    assert not report_path.replace("\\", "/").startswith(f"generations/{_RUN_ID}/cleanup-reports/"), (
        "report_path must stay the original build report"
    )
    cleanup_path = run.settings.get("cleanup_report_path")
    if cleanup_path is not None:
        assert cleanup_path in run.output_hashes and cleanup_path != report_path
    # Must not raise a corruption error.
    envelope = get_location_build_report(env.store, location_id=_LOCATION_ID, run_id=_RUN_ID)
    assert envelope is not None
    return run


def test_report_update_keeps_run_receipt_and_report_consistent(env: _Env) -> None:
    stage = env.abandon()
    stuck = _populate(stage, ["stuck.txt", "x.txt"])["stuck.txt"]
    env.refused.add(stuck)

    env.sweep(T0)

    run = _assert_receipt_matches_disk(env)
    build_bytes = env.root.resolve(run.settings["report_path"]).read_bytes()
    assert b"stuck.txt" not in build_bytes, "cleanup must not rewrite the build report"
    cleanup = env.root.resolve(run.settings["cleanup_report_path"]).read_text(encoding="utf-8")
    assert "stuck.txt" in cleanup, "the cleanup report must carry the failure"

    # A later failed retry updates the report again; the receipt must follow it.
    next_at = _backoff_fields(env.journal()[0])[1]
    env.sweep(next_at + 1)
    run_2 = _assert_receipt_matches_disk(env)
    assert env.root.resolve(run_2.settings["report_path"]).read_bytes() == build_bytes, (
        "the build report must be unchanged by later cleanup attempts"
    )


def test_crash_while_saving_the_receipt_leaves_a_valid_run(env: _Env, monkeypatch) -> None:
    stage = env.abandon()
    stuck = _populate(stage, ["stuck.txt"])["stuck.txt"]
    env.refused.add(stuck)

    real_save = ProjectStore.save
    crash = {"armed": False, "fired": 0}

    def crashing_save(self, entity, *args, **kwargs):
        if crash["armed"] and isinstance(entity, GenerationRun):
            crash["fired"] += 1
            raise OSError("simulated crash while saving the GenerationRun")
        return real_save(self, entity, *args, **kwargs)

    monkeypatch.setattr(ProjectStore, "save", crashing_save)

    # First sweep persists the recovered failed run, then crashes only the cleanup-report save.
    original_persist = location_builder._persist_recovered_location_run

    def persist_then_arm(*args, **kwargs):
        result = original_persist(*args, **kwargs)
        crash["armed"] = True
        return result

    monkeypatch.setattr(location_builder, "_persist_recovered_location_run", persist_then_arm)
    env.sweep(T0)

    assert crash["fired"] >= 1, "the harness must have interrupted the receipt update"
    _assert_receipt_matches_disk(env)

    # Recovery after the crash: with a working store the report is repaired and stays valid.
    crash["armed"] = False
    next_at = _backoff_fields(env.journal()[0])[1]
    env.sweep(next_at + 1)
    _assert_receipt_matches_disk(env)
