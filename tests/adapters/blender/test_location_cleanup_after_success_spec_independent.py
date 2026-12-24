"""Independent spec test: a SUCCESSFUL Location build stays usable after staging-cleanup diagnostics.

A build succeeds and is receipted ``completed``; its staging folder then cannot be fully
deleted. Recovery records the cleanup diagnostics against the run. Spec under test: those
diagnostics never turn a good build into a corrupt one. Composing a Shot in the Location, reading
the build report, and exporting the project all keep working, whether the cleanup is still stuck
or later succeeds. The diagnostics stay discoverable (the undeletable path is reported), but the
tests do not care where they are stored or what the files are called.

Only the liveness probe, the builder clock and ``os.unlink`` are replaced (see the sibling
cleanup test module); the receipt, journal, recovery, report, compose and snapshot code are real.
"""

from __future__ import annotations

import json

from orchestrator.adapters.export.snapshot import plan_snapshot
from orchestrator.domain.entities import CameraProfile, Episode, GenerationRun, Project, Shot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.compose import (
    _location_build_report,
    compose_render_request,
    load_current_location_build,
)
from orchestrator.service.dependencies import create_project
from orchestrator.service.runner import get_location_build_report
from tests.adapters.blender.test_location_staging_cleanup_spec_independent import (
    _LOCATION_ID,
    _Env,
    _backoff_fields,
    _populate,
    env,  # noqa: F401  (pytest fixture)
)
from tests.location_support import seed_structure_build
from orchestrator.domain.entities import Location

_BUILD_RUN_ID = "build-success-1"
_STUCK_NAME = "stuck-undeletable.bin"


class _SuccessfulBuildWithStuckStaging:
    def __init__(self, env: _Env) -> None:
        self.env = env
        self.store = env.store
        create_project(self.store, Project(project_id="proj-cleanup", title="Cleanup", output_profile="dvr-2005"))
        _cam = self.store.load(CameraProfile, "dvr-2005")
        _placed = _cam.model_copy(update={"camera_position": (0.0, -4.0, 1.5)})
        self.store.revise(_placed.model_copy(update=_placed.next_version()), expected_version=_cam.version)
        self.location = self.store.load(Location, _LOCATION_ID)
        self.run = seed_structure_build(self.store, self.location, run_id=_BUILD_RUN_ID)
        self.original_report = json.loads(
            env.root.read_text(f"generations/{_BUILD_RUN_ID}/report.json", encoding="utf-8")
        )
        self.stage = env.abandon(job_id="job-success-1", run_id=_BUILD_RUN_ID)
        files = _populate(self.stage, ["ok/one.txt", _STUCK_NAME])
        self.stuck = files[_STUCK_NAME]
        env.refused.add(self.stuck)

    def sweep_with_failing_cleanup(self) -> None:
        self.env.sweep(1_800_000_000.0)
        assert self.stuck.exists(), "harness: the stuck file must survive the first sweep"
        assert self.env.calls_for(self.stuck) >= 1, "harness: cleanup must have tried the stuck file"
        run = self.store.load(GenerationRun, _BUILD_RUN_ID)
        assert run.status == "completed", "recovery must not change a successful run's status"

    def sweep_until_cleanup_succeeds(self) -> None:
        self.env.refused.clear()
        next_at = _backoff_fields(self.env.journal()[0])[1]
        self.env.sweep(next_at + 1)
        assert not self.stage.exists(), "harness: the retried cleanup must delete the folder"

    def assert_composes(self) -> None:
        location = self.store.load(Location, _LOCATION_ID)
        run = load_current_location_build(self.store, location)
        assert run.run_id == _BUILD_RUN_ID
        try:
            report = _location_build_report(self.store, run)
        except JobError as exc:
            assert exc.kind is not JobErrorKind.CORRUPT_ARTIFACT, (
                f"cleanup diagnostics must not corrupt a successful build: {exc}"
            )
            raise
        assert report["success"] is True
        assert report["materials"] == self.original_report["materials"]
        assert report["overall_bounds"] == self.original_report["overall_bounds"]

        shot = Shot(
            shot_id="shot-after-cleanup", episode_id="episode-cleanup", location_id=_LOCATION_ID,
            duration_sec=2.0, camera_profile="dvr-2005",
        )
        self.store.save(Episode(
            episode_id="episode-cleanup", project_id="proj-cleanup", number=1, duration_target_sec=10,
        ), expected_version=0)
        self.store.create(shot)
        request = compose_render_request(
            self.store, shot_id=shot.shot_id, episode_id=shot.episode_id,
            run_id="render-after-cleanup", mode="master",
        )
        assert request.location_structure.build_run_id == _BUILD_RUN_ID
        assert request.location_structure.location_id == _LOCATION_ID

    def assert_report_readable_with_diagnostics(self, *, expect_path: bool) -> None:
        envelope = get_location_build_report(
            self.store, location_id=_LOCATION_ID, run_id=_BUILD_RUN_ID, detail="objects",
        )
        assert envelope["success"] is True
        assert envelope["materials"] == self.original_report["materials"]
        assert envelope["overall_bounds"] == self.original_report["overall_bounds"]
        if expect_path:
            assert _STUCK_NAME in json.dumps(envelope, default=str), (
                "the undeletable path must be exposed in the returned report data"
            )


def _fixture(env: _Env) -> _SuccessfulBuildWithStuckStaging:
    return _SuccessfulBuildWithStuckStaging(env)


def test_location_is_composable_while_staging_cleanup_is_still_failing(env: _Env) -> None:
    scenario = _fixture(env)
    scenario.sweep_with_failing_cleanup()

    scenario.assert_composes()


def test_location_is_composable_after_staging_cleanup_later_succeeds(env: _Env) -> None:
    scenario = _fixture(env)
    scenario.sweep_with_failing_cleanup()
    scenario.sweep_until_cleanup_succeeds()

    scenario.assert_composes()


def test_build_report_is_served_and_exposes_the_cleanup_diagnostics(env: _Env) -> None:
    scenario = _fixture(env)
    scenario.sweep_with_failing_cleanup()

    scenario.assert_report_readable_with_diagnostics(expect_path=True)


def test_build_report_still_served_and_keeps_diagnostics_after_cleanup_succeeds(env: _Env) -> None:
    scenario = _fixture(env)
    scenario.sweep_with_failing_cleanup()
    scenario.sweep_until_cleanup_succeeds()

    # The diagnostics are a historical record of the failed attempt; only the build report's
    # readability is required once the folder is gone.
    scenario.assert_report_readable_with_diagnostics(expect_path=False)


def test_project_snapshot_for_export_succeeds_with_cleanup_diagnostics(env: _Env) -> None:
    scenario = _fixture(env)
    scenario.sweep_with_failing_cleanup()

    files = plan_snapshot(scenario.store)

    planned = {item.relative_path for item in files}
    assert f"generations/{_BUILD_RUN_ID}/report.json" in planned or any(
        path.startswith(f"generations/{_BUILD_RUN_ID}/") and path.endswith("report.json")
        for path in planned
    )
    assert f"generations/{_BUILD_RUN_ID}/structure.blend" in planned
    assert not any(item.relative_path.startswith("tmp/") for item in files)


def test_project_snapshot_succeeds_after_cleanup_later_succeeds(env: _Env) -> None:
    scenario = _fixture(env)
    scenario.sweep_with_failing_cleanup()
    scenario.sweep_until_cleanup_succeeds()

    files = plan_snapshot(scenario.store)

    assert f"generations/{_BUILD_RUN_ID}/structure.blend" in {item.relative_path for item in files}
