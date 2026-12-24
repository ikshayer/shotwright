"""Independent spec tests for script-built Locations (service layer).

Written from the design brief and fix round, not from the implementation. Nothing here
launches Blender or an AppContainer; the sandbox adapter is replaced by hand-built results.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.adapters.blender.location_builder import LocationBuildResult
from orchestrator.domain.base import Invalidation
from orchestrator.domain.entities import (
    Beat, BeatSceneDirection, CameraProfile, Episode, Job, Location, Project, Script,
)
from orchestrator.domain.invalidation import field_invalidation
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.compose import load_current_location_build
from orchestrator.service.dependencies import create_location, revise_location
from orchestrator.service.runner import AdapterKind, AdapterRequest, AdapterResult
from orchestrator.service.script_authoring import derive_script_scene_plan
from orchestrator.store.json_store import ProjectStore
from tests.location_support import create_built_location, make_location, seed_structure_build

# --- build gate -----------------------------------------------------------------

def _plain_store(tmp_path: Path) -> ProjectStore:
    from orchestrator.platform.containment import ProjectRoot

    path = tmp_path / "project"
    path.mkdir()
    store = ProjectStore(ProjectRoot(path))
    store.save(Project(project_id="p", title="spec", output_profile="dvr-2005"), expected_version=0)
    return store


def test_a_location_without_a_build_is_refused_with_a_message_naming_build_location(
    tmp_path: Path,
) -> None:
    store = _plain_store(tmp_path)
    store.create(make_location("loc-nobuild"))
    location = store.load(Location, "loc-nobuild")

    with pytest.raises(JobError) as caught:
        load_current_location_build(store, location)

    assert "build_location" in str(caught.value)
    assert "loc-nobuild" in str(caught.value)


def test_a_failed_build_receipt_does_not_satisfy_the_gate(tmp_path: Path) -> None:
    store = _plain_store(tmp_path)
    store.create(make_location("loc-failed"))
    location = store.load(Location, "loc-failed")
    seed_structure_build(store, location, status="failed")

    with pytest.raises(JobError) as caught:
        load_current_location_build(store, location)

    assert "build_location" in str(caught.value)


def test_a_successful_build_satisfies_the_gate(tmp_path: Path) -> None:
    store = _plain_store(tmp_path)
    location = create_built_location(store, "loc-ok")

    run = load_current_location_build(store, location)

    assert run.target_id == "loc-ok" and run.target_version == location.version


def test_revising_the_build_script_makes_the_old_build_stale(tmp_path: Path) -> None:
    store = _plain_store(tmp_path)
    built = create_built_location(store, "loc-stale")
    load_current_location_build(store, built)

    revise_location(
        store,
        built.model_copy(update={
            "build_script": built.build_script + "# a different structure\n",
            "version": built.version + 1,
            "supersedes": built.version,
        }),
        expected_version=built.version,
    )

    with pytest.raises(JobError) as caught:
        load_current_location_build(store, store.load(Location, "loc-stale"))
    assert "build_location" in str(caught.value), (
        "a build of the previous script must not count for the revised Location"
    )


# --- invalidation ---------------------------------------------------------------

@pytest.mark.parametrize("field", ["build_script", "structure_asset_ids"])
def test_structure_inputs_trigger_a_rebuild(field: str) -> None:
    assert field_invalidation(Location, field) is Invalidation.REBUILD


# --- ownership and reuse --------------------------------------------------------

def _episode_store(tmp_path: Path) -> ProjectStore:
    store = _plain_store(tmp_path)
    for episode_id, number in (("ep-1", 1), ("ep-2", 2)):
        store.save(
            Episode(episode_id=episode_id, project_id="p", number=number, duration_target_sec=20),
            expected_version=0,
        )
    store.create(CameraProfile(camera_id="cam", profile_name="cam", camera_mode="cctv"))
    return store


def _script(script_id: str, episode_id: str, location_id: str, entry) -> Script:
    return Script(
        script_id=script_id,
        episode_id=episode_id,
        logline="Something waits.",
        beats=[Beat(
            beat_id="b1", target_sec=5, subtlety=2,
            scene_direction=BeatSceneDirection(
                location_id=location_id, camera_profile="cam", framing="wide",
            ),
        )],
        beat_to_shot={"b1": "shot-1"},
        scenes=[entry],
    )


def _derive(
    store: ProjectStore, script: Script, versions: dict[str, int], *,
    script_version: int = 1, shot_version: int = 0,
):
    return derive_script_scene_plan(
        store,
        episode_id=script.episode_id,
        script_id=script.script_id,
        expected_version=script_version,
        expected_episode_version=store.load_with_version(Episode, script.episode_id)[1],
        expected_shot_versions={"shot-1": shot_version},
        expected_location_versions=versions,
    )


def test_a_blueprint_cannot_take_an_id_owned_by_another_script(tmp_path: Path) -> None:
    store = _episode_store(tmp_path)
    first = _script("script-a", "ep-1", "hall", make_location("hall"))
    store.create(first)
    _derive(store, first, {"hall": 0})
    owner = store.load(Location, "hall").owner_script_id
    assert owner == "script-a"

    second = _script("script-b", "ep-2", "hall", make_location("hall"))
    store.create(second)
    token = store.load_with_version(Location, "hall")[1]
    with pytest.raises(JobError) as caught:
        _derive(store, second, {"hall": token})

    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST
    assert "hall" in str(caught.value) and "script-a" in str(caught.value)
    assert store.load(Location, "hall").owner_script_id == "script-a"
    assert store.load_with_version(Location, "hall")[1] == token


def test_an_owned_location_is_revised_when_its_blueprint_changes(tmp_path: Path) -> None:
    store = _episode_store(tmp_path)
    script = _script("script-a", "ep-1", "hall", make_location("hall"))
    store.create(script)
    _derive(store, script, {"hall": 0})
    assert store.load_with_version(Location, "hall")[1] == 1

    changed = script.model_copy(update={
        "version": 2, "supersedes": 1,
        "scenes": [make_location("hall", build_script="# origin: new\nimport bpy\n")],
    })
    store.revise(changed, expected_version=1)
    _derive(store, changed, {"hall": 1}, script_version=2, shot_version=1)

    location, token = store.load_with_version(Location, "hall")
    assert token == 2
    assert location.build_script.startswith("# origin: new")
    assert location.owner_script_id == "script-a" and location.owner_episode_id == "ep-1"


def test_a_reuse_reference_never_revises_the_referenced_location(tmp_path: Path) -> None:
    from orchestrator.domain.entities import LocationReuseReference

    store = _episode_store(tmp_path)
    standalone = create_location(store, make_location("shared-hall"))
    token = store.load_with_version(Location, standalone.location_id)[1]
    script = _script(
        "script-a", "ep-1", "shared-hall", LocationReuseReference(reuse_location_id="shared-hall"),
    )
    store.create(script)

    _derive(store, script, {})

    assert store.load_with_version(Location, "shared-hall")[1] == token
    assert store.load(Location, "shared-hall").owner_script_id is None


# --- runner error kinds ---------------------------------------------------------

def _job_and_request(env, location: Location, run_id: str):
    job = Job(
        job_id="job-1", type="location_build", run_id=run_id,
        target_id=location.location_id, episode_id=None,
    )
    request = AdapterRequest(
        kind=AdapterKind.LOCATION_BUILD,
        payload={"run_id": run_id, "preview_views": []},
        record_id=location.location_id,
        record_version=location.version,
        episode_id=None,
        binding="location",
    )
    return job, request


def _result(env, location: Location, run_id: str, *, report: dict, success: bool, input_hashes=None):
    from orchestrator.service.compose import location_build_input_hashes

    hashes = input_hashes if input_hashes is not None else location_build_input_hashes(env.store, location)
    prefix = f"generations/{run_id}"
    env.root.make_dir(prefix)
    env.root.write_text(f"{prefix}/report.json", "{}")
    return LocationBuildResult(
        success=success, location_id=location.location_id, location_version=location.version,
        run_id=run_id, script_sha256=hashes.get("script", ""), input_hashes=hashes,
        blend_path="", report_path=f"{prefix}/report.json", preview_paths=(), log_path="",
        exit_code=1, stdout_tail="", stderr_tail="", traceback=None, report=report,
    )


def _failure_for(env, report: dict, *, input_hashes=None) -> JobError:
    env.store.create(make_location("loc-err"))
    location = env.store.load(Location, "loc-err")
    run_id = "run-err"
    job, request = _job_and_request(env, location, run_id)
    result = _result(env, location, run_id, report=report, success=False, input_hashes=input_hashes)
    with pytest.raises(JobError) as caught:
        env.runner._persist_job_success(
            env.store, env.root, request, job,
            AdapterResult(artifact_path=result.report_path, value=result),
        )
    return caught.value


def test_script_failure_is_internal_and_points_at_the_report(env) -> None:
    error = _failure_for(env, {"failure_phase": "location_script", "worker_report_available": True})
    assert error.kind is JobErrorKind.INTERNAL
    assert "get_location_build_report" in error.message
    assert "build_script" in (error.remediation or "")


def test_structure_validation_failure_is_blamed_on_the_script(env) -> None:
    error = _failure_for(env, {"failure_phase": "structure_validation", "worker_report_available": True})
    assert error.kind is JobErrorKind.INTERNAL
    assert "build_script" in (error.remediation or "")


def test_missing_worker_report_is_a_launch_failure_not_a_script_failure(env) -> None:
    error = _failure_for(env, {"worker_report_available": False})
    assert error.kind is JobErrorKind.WORKER_UNREACHABLE
    assert "build_script" not in (error.remediation or "")


def test_worker_startup_failure_is_a_launch_failure(env) -> None:
    error = _failure_for(env, {"failure_phase": "worker_startup", "worker_report_available": True})
    assert error.kind is JobErrorKind.WORKER_UNREACHABLE


def test_input_drift_is_invalid_manifest_distinct_from_script_failure(env) -> None:
    drifted = {"script": "0" * 64}
    error = _failure_for(
        env, {"failure_phase": "location_script", "worker_report_available": True},
        input_hashes=drifted,
    )
    assert error.kind is JobErrorKind.INVALID_MANIFEST
    assert "changed" in error.message or "verified" in error.message
