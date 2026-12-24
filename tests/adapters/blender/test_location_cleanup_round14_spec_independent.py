"""Independent spec test: advisory cleanup reports and terminal cleanup locking (round 14).

Cleanup reports are advisory diagnostics, separate from the immutable build report:
pruning failures never block deletion or other entries, the report getter tolerates a
vanished or replaced cleanup report (but not a damaged build report), export ignores cleanup
reports, an identical retry outcome writes nothing, and terminal cleanup takes the per-job lock
without deadlocking when the caller already holds it.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from orchestrator.adapters.blender import location_builder
from orchestrator.adapters.export.snapshot import plan_snapshot
from orchestrator.domain.entities import GenerationRun
from orchestrator.jobs.journal import job_record_lock
from orchestrator.platform.errors import JobError
from orchestrator.service.runner import get_location_build_report
from tests.adapters.blender.test_location_cleanup_after_success_spec_independent import (
    _BUILD_RUN_ID,
    _SuccessfulBuildWithStuckStaging,
)
from tests.adapters.blender.test_location_staging_cleanup_spec_independent import (
    _LOCATION_ID,
    _Env,
    _backoff_fields,
    _populate,
    env,  # noqa: F401  (pytest fixture)
)

_JOIN_SECONDS = 30.0


def _scenario(env: _Env) -> _SuccessfulBuildWithStuckStaging:
    scenario = _SuccessfulBuildWithStuckStaging(env)
    scenario.sweep_with_failing_cleanup()
    return scenario


def _run(scenario: _SuccessfulBuildWithStuckStaging) -> GenerationRun:
    return scenario.store.load(GenerationRun, _BUILD_RUN_ID)


def _cleanup_path(scenario: _SuccessfulBuildWithStuckStaging) -> str:
    return _run(scenario).settings["cleanup_report_path"]


def _next_due(env: _Env) -> float:
    due = [
        _backoff_fields(entry)[1] for entry in env.journal()
        if any("next" in key for key in entry)
    ]
    return max(due, default=1_800_000_000.0) + 1


def _cleanup_files(env: _Env) -> list[str]:
    base = env.root.resolve(f"generations/{_BUILD_RUN_ID}/cleanup-reports")
    if not base.exists():
        return []
    return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())


def _diagnostics_unavailable(envelope: dict) -> bool:
    flag = envelope.get("staging_cleanup_diagnostics_available")
    nested = envelope.get("cleanup_report")
    nested_flag = nested.get("available") if isinstance(nested, dict) else None
    return flag is False or nested_flag is False


# --- 1. pruning failure ---------------------------------------------------------------


def test_prune_failure_does_not_block_tree_deletion_other_entries_or_later_builds(env: _Env) -> None:
    scenario = _scenario(env)
    second_stage = env.abandon(job_id="job-second", run_id="run-second")
    _populate(second_stage, ["second/file.txt"])

    # An orphan cleanup report that cannot be pruned.
    orphan = env.root.resolve(f"generations/{_BUILD_RUN_ID}/cleanup-reports/orphan-dir/cleanup_report.json")
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_text("{}", encoding="utf-8")
    env.refused.add(orphan)
    env.refused.discard(scenario.stuck)  # the staging tree itself becomes deletable

    env.sweep(_next_due(env))  # must not raise

    assert not scenario.stage.exists(), "a pruning failure must not stop the staging tree being deleted"
    assert not second_stage.exists(), "other journal entries must still be processed"
    assert orphan.exists()
    assert "PermissionError" in json.dumps(env.journal()), "the pruning failure must be recorded in diagnostics"

    # A later sweep (what every build performs first) tolerates it, and recovers once possible.
    env.sweep(_next_due(env))
    env.refused.clear()
    env.sweep(_next_due(env))
    assert env.journal() == []
    assert not orphan.exists()


# --- 2. report getter ------------------------------------------------------------------


def test_report_getter_survives_deleted_cleanup_report(env: _Env) -> None:
    scenario = _scenario(env)
    env.root.resolve(_cleanup_path(scenario)).unlink()

    envelope = get_location_build_report(
        scenario.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID, detail="objects")

    assert envelope["success"] is True
    assert envelope["materials"] == scenario.original_report["materials"]
    assert _diagnostics_unavailable(envelope)


def test_report_getter_retries_against_current_receipt_when_cleanup_report_replaced(env: _Env) -> None:
    scenario = _scenario(env)
    stale_receipt = _run(scenario)
    old_path = stale_receipt.settings["cleanup_report_path"]

    # A different outcome replaces the cleanup report (and removes the old file).
    extra = _populate(scenario.stage, ["another/second-stuck.bin"])["another/second-stuck.bin"]
    env.refused.add(extra)
    env.sweep(_next_due(env))
    current = _run(scenario)
    assert current.settings["cleanup_report_path"] != old_path
    assert not env.root.resolve(old_path).exists(), "harness: the old cleanup report must be gone"

    original_load = scenario.store.load
    served_stale = {"done": False}

    def load(entity_type, entity_id, *args, **kwargs):
        if entity_type is GenerationRun and entity_id == _BUILD_RUN_ID and not served_stale["done"]:
            served_stale["done"] = True
            return stale_receipt
        return original_load(entity_type, entity_id, *args, **kwargs)

    scenario.store.load = load  # type: ignore[method-assign]
    try:
        envelope = get_location_build_report(
            scenario.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID, detail="objects")
    finally:
        del scenario.store.load

    assert served_stale["done"]
    assert envelope["success"] is True
    assert not _diagnostics_unavailable(envelope), "one retry against the current receipt must find the new report"
    assert "second-stuck.bin" in json.dumps(envelope, default=str)


def test_report_getter_marks_diagnostics_unavailable_when_retry_also_fails(env: _Env) -> None:
    scenario = _scenario(env)
    for relative in _cleanup_files(env):
        (env.root.resolve(f"generations/{_BUILD_RUN_ID}/cleanup-reports") / relative).unlink()

    envelope = get_location_build_report(
        scenario.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID, detail="objects")

    assert envelope["success"] is True
    assert _diagnostics_unavailable(envelope)


def test_report_getter_still_fails_when_build_report_is_missing(env: _Env) -> None:
    scenario = _scenario(env)
    env.root.resolve(f"generations/{_BUILD_RUN_ID}/report.json").unlink()

    with pytest.raises(JobError):
        get_location_build_report(scenario.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID)


def test_report_getter_still_fails_when_build_report_hash_mismatches(env: _Env) -> None:
    scenario = _scenario(env)
    report = env.root.resolve(f"generations/{_BUILD_RUN_ID}/report.json")
    report.write_text(report.read_text(encoding="utf-8") + "\n ", encoding="utf-8")

    with pytest.raises(JobError):
        get_location_build_report(scenario.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID)


def test_build_report_failure_is_not_masked_when_cleanup_report_is_also_gone(env: _Env) -> None:
    scenario = _scenario(env)
    env.root.resolve(_cleanup_path(scenario)).unlink()
    env.root.resolve(f"generations/{_BUILD_RUN_ID}/report.json").unlink()

    with pytest.raises(JobError):
        get_location_build_report(scenario.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID)


# --- 3. export / snapshot --------------------------------------------------------------


def test_snapshot_omits_cleanup_reports_and_keeps_build_report(env: _Env) -> None:
    scenario = _scenario(env)
    cleanup = _cleanup_path(scenario)
    assert env.root.resolve(cleanup).is_file()

    planned = {item.relative_path for item in plan_snapshot(scenario.store)}

    assert f"generations/{_BUILD_RUN_ID}/report.json" in planned
    assert f"generations/{_BUILD_RUN_ID}/structure.blend" in planned
    assert not any("cleanup-reports" in path or path == cleanup for path in planned)


def test_snapshot_succeeds_when_cleanup_report_disappears(env: _Env) -> None:
    scenario = _scenario(env)
    env.root.resolve(_cleanup_path(scenario)).unlink()

    planned = {item.relative_path for item in plan_snapshot(scenario.store)}

    assert f"generations/{_BUILD_RUN_ID}/report.json" in planned


def test_snapshot_carries_the_receipted_build_report_hash_for_verification(env: _Env) -> None:
    scenario = _scenario(env)
    receipt = _run(scenario)
    build_path = f"generations/{_BUILD_RUN_ID}/report.json"

    planned = {item.relative_path: item for item in plan_snapshot(scenario.store)}

    assert planned[build_path].expected_sha256 == receipt.output_hashes[build_path]


def test_snapshot_fails_when_the_build_report_is_missing(env: _Env) -> None:
    scenario = _scenario(env)
    env.root.resolve(f"generations/{_BUILD_RUN_ID}/report.json").unlink()

    with pytest.raises(Exception):
        plan_snapshot(scenario.store)


# --- 4. identical retry outcome --------------------------------------------------------


def test_identical_retry_with_paths_writes_no_new_report_and_leaves_receipt(env: _Env) -> None:
    scenario = _scenario(env)
    receipt_before = _run(scenario).model_dump(mode="json")
    files_before = _cleanup_files(env)

    env.sweep(_next_due(env))
    env.sweep(_next_due(env))

    assert scenario.stuck.exists(), "harness: the outcome must be the same stuck file"
    assert _cleanup_files(env) == files_before, "an identical outcome must not write a new cleanup report"
    assert _run(scenario).model_dump(mode="json") == receipt_before, "the receipt must not change"


def test_different_outcome_writes_a_new_cleanup_report(env: _Env) -> None:
    scenario = _scenario(env)
    files_before = _cleanup_files(env)
    path_before = _cleanup_path(scenario)
    extra = _populate(scenario.stage, ["extra/new-stuck.bin"])["extra/new-stuck.bin"]
    env.refused.add(extra)

    env.sweep(_next_due(env))

    assert _cleanup_path(scenario) != path_before
    assert _cleanup_files(env) != files_before


def test_identical_retry_with_empty_path_list_writes_nothing(env: _Env, monkeypatch) -> None:
    scenario = _SuccessfulBuildWithStuckStaging(env)
    message = {"text": "metadata access denied"}

    def failing_remove(path):
        raise PermissionError(5, message["text"], str(path))

    monkeypatch.setattr(location_builder, "_safe_remove_tree", failing_remove)
    env.sweep(1_800_000_000.0)
    assert _run(scenario).settings.get("cleanup_report_path"), "harness: a cleanup report must exist"
    receipt_before = _run(scenario).model_dump(mode="json")
    files_before = _cleanup_files(env)

    env.sweep(_next_due(env))
    env.sweep(_next_due(env))

    assert _cleanup_files(env) == files_before, "same kind, text and (empty) paths must not write a report"
    assert _run(scenario).model_dump(mode="json") == receipt_before

    # A different error text is a different outcome.
    message["text"] = "metadata access denied differently"
    env.sweep(_next_due(env))
    assert _cleanup_files(env) != files_before
    assert _run(scenario).settings["cleanup_report_path"] != receipt_before["settings"]["cleanup_report_path"]


# --- 5. terminal cleanup locking -------------------------------------------------------


def _stage_relative(stage: Path) -> str:
    return f"tmp/location-build-staging/{stage.name}"


def _run_in_thread(target) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def wrapper() -> None:
        try:
            target()
        except BaseException as exc:  # noqa: BLE001 - surfaced to the test
            errors.append(exc)

    thread = threading.Thread(target=wrapper, daemon=True)
    thread.start()
    return thread, errors


def test_terminal_cleanup_waits_for_the_per_job_lock(env: _Env) -> None:
    stage = env.abandon(job_id="job-terminal", run_id="run-terminal")
    _populate(stage, ["a/b.txt"])

    with job_record_lock(env.root, "job-terminal"):
        thread, errors = _run_in_thread(lambda: location_builder.cleanup_location_staging_after_receipt(
            env.root, _stage_relative(stage), job_id="job-terminal", run_id="run-terminal",
        ))
        time.sleep(1.0)
        assert thread.is_alive(), "terminal cleanup must wait while another holder has the per-job lock"
        assert stage.exists()

    thread.join(_JOIN_SECONDS)
    assert not thread.is_alive(), "terminal cleanup must proceed once the per-job lock is released"
    assert not errors, errors
    assert not stage.exists()
    assert env.journal() == []


def test_terminal_cleanup_does_not_deadlock_when_caller_holds_the_job_lock(env: _Env) -> None:
    stage = env.abandon(job_id="job-held", run_id="run-held")
    _populate(stage, ["a/b.txt"])

    def under_held_lock() -> None:
        with job_record_lock(env.root, "job-held"):
            location_builder.cleanup_location_staging_after_receipt(
                env.root, _stage_relative(stage), job_id="job-held", run_id="run-held",
                job_lock_held=True,
            )

    thread, errors = _run_in_thread(under_held_lock)
    thread.join(_JOIN_SECONDS)

    assert not thread.is_alive(), "terminal cleanup deadlocked on a job lock its caller already holds"
    assert not errors, errors
    assert not stage.exists()
    assert env.journal() == []
