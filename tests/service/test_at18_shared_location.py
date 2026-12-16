"""AT-18 through the loopback scene and master operations with fake child processes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.domain.anomaly import AnomalyTiming, LightFlicker
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import (
    CameraProfile,
    Episode,
    GenerationRun,
    Job,
    Location,
    Project,
    Review,
    Shot,
    ShotOutputKind,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobErrorKind
from orchestrator.service.approval import approve_shot
from orchestrator.service.dependencies import revise_camera_profile
from orchestrator.service.runner import AdapterKind, AdapterRegistry, JobRunner, _AdapterShim
from orchestrator.store.json_store import ProjectStore
from tests.adapters.blender.test_supervision_contract import FakePopen, setup
from tests.location_support import FakeSceneWorkerPopen, make_location, seed_structure_build

_EPISODE_ID = "ep1"
_ROOM_ID = "shared-room"
_RIG_ID = "shared-rig"
_TOKEN = "at18-test-token"


class _WorkerBoundary(FakePopen):
    """Route the two Blender process seams: build_scene (shared base) and render (open it)."""

    def __init__(self, root: ProjectRoot) -> None:
        super().__init__()
        self.root = root
        self.plans: list[dict[str, Any]] = []
        self.scene_worker = FakeSceneWorkerPopen()

    def __call__(self, argv: list[str], **kwargs: Any):
        plan_path = Path(argv[-1]).resolve().relative_to(self.root.path).as_posix()
        plan = json.loads(self.root.read_text(plan_path))
        if plan.get("operation") == "build_scene":
            return self.scene_worker(argv, **kwargs)
        self.plans.append(plan)
        assert "--disable-autoexec" in argv
        assert "shared_base" not in plan, "a render opens the saved scene; it never rebuilds the base"
        return super().__call__(argv, **kwargs)


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@dataclass
class _Pipeline:
    root: ProjectRoot
    store: ProjectStore
    runner: JobRunner
    worker: _WorkerBoundary
    client: TestClient
    generations: list[GenerationRun] = field(default_factory=list)

    def submit(self, shot_id: str, stage: str, *, episode_id: str = _EPISODE_ID) -> Job:
        response = self.client.post(f"/projects/p1/episodes/{episode_id}/shots/{shot_id}/{stage}", json={})
        assert response.status_code == 202, response.text
        return self.runner.wait("p1", response.json()["job_id"])

    def render(self, shot_id: str, *, episode_id: str = _EPISODE_ID) -> dict[str, Any]:
        built_scene = self.submit(shot_id, "scene", episode_id=episode_id)
        assert built_scene.state == "completed", built_scene.model_dump()
        rendered = self.submit(shot_id, "master", episode_id=episode_id)
        assert rendered.state == "completed", rendered.model_dump()
        plan = self.worker.plans[-1]
        assert plan["shot_id"] == shot_id
        return plan

    def scene_plan(self) -> dict[str, Any]:
        """The last build_scene worker plan, which carries the shared-base identity."""
        return self.worker.scene_worker.plans[-1]

    def scene_receipt(self, shot_id: str) -> dict[str, Any]:
        output = self.store.list_shot_outputs(
            shot_id, episode_id=_EPISODE_ID, kind=ShotOutputKind.SCENE,
        )[-1]
        return json.loads(self.root.read_text(output.relative_path))

    def relative_path(self, path: str) -> str:
        return Path(path).resolve().relative_to(self.root.path).as_posix()


@pytest.fixture
def pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = ProjectRoot(tmp_path)
    project_path = workspace.make_dir("p1")
    worker = _WorkerBoundary(ProjectRoot(project_path))
    root, settings, adapter, queue, _job = setup(project_path, popen=worker)
    settings.project_root = tmp_path
    store = queue.store
    store.save(Project(project_id="p1", title="AT-18 reuse", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id=_EPISODE_ID, project_id="p1", number=1, duration_target_sec=60), expected_version=0)
    store.create(make_location(location_id=_ROOM_ID, camera_rigs=[_RIG_ID]))
    seed_structure_build(store, store.load(Location, _ROOM_ID))
    store.create(CameraProfile(camera_id=_RIG_ID, profile_name="Living room fixed camera", camera_mode="cctv", camera_position=(0.0, -4.0, 1.5)))
    store.create(Shot(
        shot_id="first", episode_id=_EPISODE_ID, location_id=_ROOM_ID,
        camera_id=_RIG_ID, camera_profile=_RIG_ID, duration_sec=0.1, degrade_seed=17,
    ))
    store.create(Shot(
        shot_id="second", episode_id=_EPISODE_ID, location_id=_ROOM_ID,
        camera_id=_RIG_ID, camera_profile=_RIG_ID, duration_sec=0.2, degrade_seed=97,
        event_sec=0.05,
        anomaly=LightFlicker(
            kind="light_flicker", light_name="Panel0", flicker_fraction=0.5,
            frequency_hz=8, timing=AnomalyTiming(duration_sec=0.1),
        ),
    ))
    store.create(make_location(location_id="other-room"))
    seed_structure_build(store, store.load(Location, "other-room"))
    store.create(Shot(
        shot_id="control", episode_id=_EPISODE_ID, location_id="other-room",
        camera_id=_RIG_ID, camera_profile=_RIG_ID, duration_sec=0.1,
    ))

    registry = AdapterRegistry({
        kind: _AdapterShim(kind, adapter, settings)
        for kind in (AdapterKind.SCENE, AdapterKind.RENDER)
    })
    runner = JobRunner(lambda _project_id: store, settings, queue_for=lambda _project_id: queue, adapters=registry)
    original_render = adapter.render_managed
    generations: list[GenerationRun] = []

    def capture_generation(*args: Any, **kwargs: Any):
        result = original_render(*args, **kwargs)
        generations.append(result.generation_run)
        return result

    monkeypatch.setattr(adapter, "render_managed", capture_generation)
    app = create_app(settings=settings, token=_TOKEN, job_runner=runner)
    try:
        with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Loopback-Token": _TOKEN}) as client:
            yield _Pipeline(root, store, runner, worker, client, generations)
    finally:
        runner.close()


def _approve_fixture_shot(store: ProjectStore, shot_id: str) -> Shot:
    shot, token = store.load_with_version(Shot, shot_id, episode_id=_EPISODE_ID)
    # The test stops after the master; stand in for the degradation/presentation stage.
    fixture_stages = {
        ShotStatus.DRAFT: ShotStatus.PLANNED,
        ShotStatus.PLANNED: ShotStatus.BLOCKING,
        ShotStatus.BLOCKING: ShotStatus.BUILDING,
        ShotStatus.BUILDING: ShotStatus.REVIEW,
    }
    while shot.status is not ShotStatus.REVIEW:
        store.update(shot.model_copy(update={"status": fixture_stages[shot.status]}), expected_version=token)
        shot, token = store.load_with_version(Shot, shot_id, episode_id=_EPISODE_ID)
    review = Review(
        review_id=f"review-{shot_id}", target_id=shot_id, target_version=shot.version,
        target_kind="shot", episode_id=_EPISODE_ID, actor="creator",
        created_at=datetime.now(UTC), approval_state=ShotStatus.APPROVED,
    )
    store.save(review, expected_version=0)
    return approve_shot(store, shot_id, episode_id=_EPISODE_ID, review_id=review.review_id, expected_version=token)


def _assert_reuse_evidence(
    pipeline: _Pipeline, shot_id: str, action: str, base_path: str, digest: str,
) -> None:
    evidence = pipeline.scene_receipt(shot_id)["static_base"]
    assert evidence["action"] == action
    assert evidence["blend_path"] == base_path
    assert evidence["sha256"] == digest
    assert evidence["key"] == pipeline.scene_plan()["shared_base"]["key"]


def test_episode_reuses_the_hashed_structure_base_then_invalidates_both_shots(
    pipeline: _Pipeline,
) -> None:
    pipeline.render("first")
    built = pipeline.scene_plan()["shared_base"]
    assert built["action"] == "built" and built["input"] is None and built["output"]
    base_path = f"scenes/shared/{built['key']}.blend"
    base_bytes = pipeline.root.read_bytes(base_path)
    digest = _digest(base_bytes)
    _assert_reuse_evidence(pipeline, "first", "built", base_path, digest)

    camera, camera_token = pipeline.store.load_with_version(CameraProfile, _RIG_ID)
    post_only = camera.model_copy(update={
        **camera.next_version(), "bitrate_kbps": (camera.bitrate_kbps or 800) + 100,
    })
    assert revise_camera_profile(
        pipeline.store, post_only, expected_version=camera_token,
    ) == ()

    first = pipeline.worker.plans[-1]
    second = pipeline.render("second")
    reopened = pipeline.scene_plan()["shared_base"]
    assert second["frame_end"] != first["frame_end"] and second["seed"] != first["seed"]
    assert reopened["key"] == built["key"]
    assert reopened["action"] == "reused" and reopened["output"] is None
    assert pipeline.relative_path(reopened["input"]["path"]) == base_path
    assert reopened["input"]["sha256"] == digest
    assert reopened["scene"] == built["scene"]
    # The anomaly is shot-owned animation: it rides the shot plan, never the shared base.
    assert pipeline.scene_plan()["anomaly"]["kind"] == "light_flicker"
    assert "anomaly" not in reopened["scene"] and "light_flicker" not in json.dumps(reopened["scene"])
    assert first["outputs"]["blend"] != second["outputs"]["blend"]
    assert second["scene_blend"]["path"] != first["scene_blend"]["path"]
    _assert_reuse_evidence(pipeline, "second", "reused", base_path, digest)

    for shot_id in ("first", "second", "control"):
        _approve_fixture_shot(pipeline.store, shot_id)
    old_masters = {
        shot_id: pipeline.store.list_shot_outputs(
            shot_id, episode_id=_EPISODE_ID, record_version=1, kind=ShotOutputKind.MASTER,
        )
        for shot_id in ("first", "second")
    }
    assert all(len(outputs) == 1 for outputs in old_masters.values())

    location, token = pipeline.store.load_with_version(Location, _ROOM_ID)
    revised = location.model_copy(update={
        **location.next_version(), "build_script": location.build_script + "# moodier\n",
    })
    revision = pipeline.client.post(f"/projects/p1/locations/{_ROOM_ID}/revise", json={
        "location": revised.model_dump(mode="json"),
        "expected_version": token,
    })
    assert revision.status_code == 200, revision.text
    assert set(revision.json()["invalidated"]) == {"first", "second"}
    for shot_id, outputs in old_masters.items():
        stale = pipeline.store.load(Shot, shot_id, episode_id=_EPISODE_ID)
        assert stale.status is ShotStatus.STALE
        assert stale.approval_review_id == f"review-{shot_id}"
        assert _digest(pipeline.root.read_bytes(outputs[0].relative_path)) == outputs[0].content_sha256
    assert pipeline.store.load(Shot, "control", episode_id=_EPISODE_ID).status is ShotStatus.APPROVED

    _stale, shot_token = pipeline.store.load_with_version(Shot, "first", episode_id=_EPISODE_ID)
    response = pipeline.client.post("/projects/p1/episodes/ep1/shots/first/revise", json={
        "changes": {"narrative_beat": "re-render after location revision"},
        "expected_version": shot_token,
    })
    assert response.status_code == 200, response.text
    # The revised Location version has no structure build yet: the scene is refused.
    refused = pipeline.client.post("/projects/p1/episodes/ep1/shots/first/scene", json={})
    assert refused.status_code != 202, "build_scene accepted a Location version with no build"
    assert "build_location" in refused.text
    seed_structure_build(pipeline.store, pipeline.store.load(Location, _ROOM_ID), run_id="build-room-v2")
    next_plan = pipeline.render("first")
    assert next_plan["shot_version"] == 2
    assert pipeline.scene_plan()["shared_base"]["key"] != built["key"]
    assert pipeline.scene_plan()["shared_base"]["input"] is None
    assert pipeline.root.read_bytes(base_path) == base_bytes
    assert pipeline.store.list_shot_outputs(
        "first", episode_id=_EPISODE_ID, record_version=1, kind=ShotOutputKind.MASTER,
    ) == old_masters["first"]


def test_changed_shared_blend_fails_before_launch_instead_of_rebuilding(pipeline: _Pipeline) -> None:
    pipeline.render("first")
    built = pipeline.scene_plan()["shared_base"]
    base_path = f"scenes/shared/{built['key']}.blend"
    pipeline.root.write_bytes(base_path, b"BLENDER-v300 changed fixture")
    launches = len(pipeline.worker.scene_worker.launches)

    failed = pipeline.submit("second", "scene")

    assert failed.state == "failed", failed.model_dump()
    assert failed.error_kind == JobErrorKind.CORRUPT_ARTIFACT
    assert len(pipeline.worker.scene_worker.launches) == launches, "Blender launched on a corrupt base"
    assert pipeline.root.read_bytes(base_path) == b"BLENDER-v300 changed fixture"
    assert pipeline.store.list_shot_outputs("second", episode_id=_EPISODE_ID, kind=ShotOutputKind.SCENE) == ()
    assert pipeline.store.list_shot_outputs("second", episode_id=_EPISODE_ID, kind=ShotOutputKind.MASTER) == ()
