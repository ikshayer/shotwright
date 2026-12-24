"""S8 fix pass 2, defects 4 and 5: CPU Location builds and the one rule for "current".

Written from the spec only. The real JobRunner and JobQueue (and, for staleness, the real
API and BlenderAdapter) run against fake workers; no GPU, Blender or ComfyUI.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from orchestrator.domain.entities import Location, ShotOutputKind
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterResult,
)
from tests.location_support import DEFAULT_RUN_ID, _fake_blend_bytes
from tests.service.test_s3_gpu_unavailable_spec_independent import _hide_gpu
from tests.service.test_s8_pinned_render_spec_independent import _AUTH, _Studio
from tests.service.test_s8_queue_recovery_spec_independent import (  # noqa: F401  (fixture)
    _TERMINAL,
    _WAIT,
    _bounded,
    _build_location,
    _drain,
    _queued_rebuild,
    _render_still_url,
    _staleness,
    make_rig,
)

# --- 4. a CPU fallback build leaves the GPU free --------------------------------------------


def _restore_gpu(rig, probe) -> None:
    env = rig.envs["p1"]
    env.lease.nvml = probe
    env._queue.nvml = probe


def _gpu_job_runs(rig, what: str) -> None:
    """A second project's GPU job starts and finishes."""
    job = rig.render("p2", required_vram_gb=2.0)
    rig.until_state("p2", job, *_TERMINAL)
    assert rig.record("p2", job)["state"] == "completed", (what, rig.record("p2", job))


def _build_completed_once(rig, build) -> None:
    rig.until_state("p1", build, *_TERMINAL)
    _drain(rig.runner)
    record = rig.record("p1", build)
    assert record["state"] == "completed", record
    assert rig.workers.attempts(build) == 1
    assert not rig.runner._gpu_lock.locked(), "the GPU slot was left locked"
    assert not rig.runner.has_active_or_pending_jobs()


@pytest.mark.parametrize("gpu_returns", [False, True], ids=["gpu-still-off", "gpu-back"])
def test_a_cpu_build_waiting_for_memory_does_not_block_another_projects_gpu_job(
    make_rig, gpu_returns: bool,
) -> None:
    rig = make_rig("p1", "p2")
    real = rig.envs["p1"]._queue.nvml
    _hide_gpu(rig.envs["p1"])
    build = rig.location_build("p1", "build-cpu", required_ram_gb=30.0)
    rig.until_waiting("p1", build)
    if gpu_returns:
        _restore_gpu(rig, real)

    _gpu_job_runs(rig, "while the CPU build waits")
    assert rig.workers.attempts(build) == 0, "the build ran while memory was still short"
    assert rig.record("p1", build)["state"] == "queued"

    rig.envs["p1"].host.ram_gb = 40.0
    _build_completed_once(rig, build)


def test_a_build_that_loses_the_gpu_while_queued_for_it_does_not_keep_it(make_rig) -> None:
    rig = make_rig("p1", "p2")
    release = rig.workers.held["holder"] = threading.Event()
    holder = rig.mesh("p2", "holder")
    rig.workers.wait_started(holder)
    contended = threading.Event()
    lock = rig.runner._gpu_lock

    class _Watched:
        def acquire(self, *args, **kwargs):
            if lock.acquire(blocking=False):
                return True
            contended.set()
            return lock.acquire(*args, **kwargs)

        release = staticmethod(lock.release)
        locked = staticmethod(lock.locked)

    rig.runner._gpu_lock = _Watched()
    build = rig.location_build("p1", "build-late-fallback", required_ram_gb=30.0)
    assert contended.wait(_WAIT), "the build never queued for the GPU"
    _hide_gpu(rig.envs["p1"])  # it goes away while the build waits for the slot
    release.set()
    rig.until_waiting("p1", build)
    rig.until_state("p2", holder, *_TERMINAL)

    _gpu_job_runs(rig, "while the late-fallback build waits")
    assert rig.workers.attempts(build) == 0

    rig.envs["p1"].host.ram_gb = 40.0
    _build_completed_once(rig, build)


def test_a_cpu_build_does_not_yield_to_a_later_turntable_and_keeps_the_gpu_free(make_rig) -> None:
    rig = make_rig("p1", "p2")
    real = rig.envs["p1"]._queue.nvml
    _hide_gpu(rig.envs["p1"])
    env = rig.envs["p1"]
    condition = threading.Condition()
    checks: list[str] = []
    preflight = env._queue.preflight_cpu

    def counted(job) -> None:
        with condition:
            checks.append(job.job_id)
            condition.notify_all()
        preflight(job)

    env._queue.preflight_cpu = counted  # before the build binds its admission check
    build = rig.location_build("p1", "build-cpu-short", required_ram_gb=30.0)
    rig.until_waiting("p1", build)
    _restore_gpu(rig, real)  # the turntable needs it; the build stays on CPU and keeps its turn

    turntable = rig.turntable("p1")
    with condition:
        seen = checks.count(build.job_id)
        assert condition.wait_for(lambda: checks.count(build.job_id) >= seen + 2, _WAIT), (
            "the build stopped checking for memory"
        )
    assert rig.workers.attempts(turntable) == 0, "first-class jobs must not give way to each other"
    _gpu_job_runs(rig, "while the CPU build waits ahead of the turntable")
    assert rig.workers.attempts(build) == 0

    env.host.ram_gb = 40.0
    _build_completed_once(rig, build)
    rig.until_state("p1", turntable, *_TERMINAL)
    assert rig.workers.started.index(build.job_id) < rig.workers.started.index(turntable.job_id)


def test_a_running_cpu_build_does_not_block_another_projects_gpu_job(make_rig) -> None:
    rig = make_rig("p1", "p2")
    _hide_gpu(rig.envs["p1"])
    release = rig.workers.held["loc-test"] = threading.Event()
    build = rig.location_build("p1", "build-running")
    rig.workers.wait_started(build)

    _gpu_job_runs(rig, "while the CPU build runs")
    assert rig.record("p1", build)["state"] == "running"

    release.set()
    _build_completed_once(rig, build)


# --- 5. one rule for "current" ----------------------------------------------------------------

_REBUILDS = ["identical", "different"]


class _Rebuild:
    """A sandboxed build whose structure bytes either repeat the first build's or do not."""

    def __init__(self, studio: _Studio, kind: str) -> None:
        self.studio = studio
        self.kind = kind

    def invoke(self, request, job, *, queue, cancel=None):
        studio = self.studio
        result = _build_location(
            studio.root, studio.store, request.record_id,
            studio.store.load(Location, request.record_id).version, job.run_id,
        )
        if self.kind == "identical":
            studio.root.write_bytes(result.blend_path, _fake_blend_bytes(DEFAULT_RUN_ID))
        return AdapterResult(artifact_path=result.report_path, value=result)

    def close(self) -> None:
        pass


@pytest.fixture
def rebuilding(tmp_path: Path):
    studios: list[_Studio] = []

    def make(kind: str) -> _Studio:
        studio = _Studio(tmp_path, with_asset=False)
        studios.append(studio)
        studio.runner.adapters = AdapterRegistry({
            **studio.runner.adapters._adapters,
            AdapterKind.LOCATION_BUILD: _Rebuild(studio, kind),
        })
        return studio

    yield make
    for studio in studios:
        studio.blocker.release.set()
        _bounded(lambda: studio.runner.shutdown(timeout_seconds=8), "teardown shutdown")


def _stale_rows(studio: _Studio) -> set:
    return {row for row in _staleness(studio)[1] if row[2] == "location_structure"}


def _assert_renders(studio: _Studio, operation: str = "render_still") -> None:
    job_id = studio.post(operation)
    studio.drain()
    job = studio.job(job_id)
    assert job["state"] == "completed", job


def _assert_refused_as_outdated(studio: _Studio) -> None:
    plans = len(studio.popen.render_plans)
    response = studio.client.post(_render_still_url(), json={}, headers=_AUTH)
    assert response.status_code >= 400, response.text
    assert "rebuild the scene" in response.text, response.text
    assert len(studio.popen.render_plans) == plans


def _rebuild(studio: _Studio, kind: str) -> None:
    job = _queued_rebuild(studio)
    studio.drain()
    assert studio.job(job.job_id)["state"] == "completed", studio.job(job.job_id)
    built = studio.root.read_bytes("generations/build-b/structure.blend")
    assert (built == _fake_blend_bytes(DEFAULT_RUN_ID)) is (kind == "identical")


@pytest.mark.parametrize("rendered_first", [False, True], ids=["unrendered", "rendered"])
@pytest.mark.parametrize("kind", _REBUILDS)
def test_a_scene_built_before_a_rebuild(rebuilding, kind: str, rendered_first: bool) -> None:
    studio = rebuilding(kind)
    studio.build()
    if rendered_first:
        _assert_renders(studio, "render_master")
    before = studio.shot().status

    _rebuild(studio, kind)

    if kind == "identical":
        assert not _stale_rows(studio), "a current scene was marked stale"
        assert studio.shot().status is before
        _assert_renders(studio)
        plan = studio.popen.render_plans[-1]
        assert DEFAULT_RUN_ID in json.dumps(plan), "the render left the scene's own build"
    else:
        assert ("s1", 1, "location_structure") in _stale_rows(studio)
        _assert_refused_as_outdated(studio)


@pytest.mark.parametrize("kind", _REBUILDS)
def test_a_late_first_scene_follows_the_same_rule(rebuilding, kind: str) -> None:
    studio = rebuilding(kind)
    assert not studio.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.SCENE)
    studio.hold()
    rebuild = _queued_rebuild(studio)
    scene_job = studio.post("build_scene")  # composed while the first build is still selected
    studio.release()

    assert studio.job(rebuild.job_id)["state"] == "completed", studio.job(rebuild.job_id)
    assert studio.job(scene_job)["state"] == "completed", studio.job(scene_job)
    receipt = json.loads(studio.root.read_text(studio.scene_output().relative_path))
    assert receipt["location_structure"]["build_run_id"] == DEFAULT_RUN_ID, "not a late scene"
    assert receipt["location_current_at_completion"] is (kind == "identical")

    if kind == "identical":
        assert not _stale_rows(studio), "a current scene was marked stale"
        _assert_renders(studio)
    else:
        assert ("s1", 1, "location_structure") in _stale_rows(studio)
        _assert_refused_as_outdated(studio)
        studio.build()  # the way out the refusal asks for
        _assert_renders(studio)
