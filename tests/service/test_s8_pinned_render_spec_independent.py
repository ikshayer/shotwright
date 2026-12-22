"""S8 item 2: a queued render uses the versions it was submitted with.

Written from the S8 spec only. The real API, JobRunner, JobQueue and BlenderAdapter run;
only the Blender and FFmpeg processes are fakes. A gated fake job holds the queue while
records are revised or pinned files are tampered with.
"""

from __future__ import annotations

import hashlib
import json
import struct
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.adapters.blender.runner import BlenderAdapter
from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import (
    AssetPlacement,
    CameraProfile,
    Episode,
    Job,
    Location,
    Project,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.jobs.lease import GpuLease
from orchestrator.jobs.queue import JobQueue, ProjectQuarantine
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import Settings, parse_settings
from orchestrator.service.compose import compose_render_request
from orchestrator.service.dependencies import revise_location_fields, revise_shot_fields
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterRequest,
    JobRunner,
    _AdapterShim,
)
from orchestrator.store.json_store import ProjectStore
from tests.adapters.blender.test_supervision_contract import (
    FakePopen,
    Host,
    Nvml,
    _FakeMasterFFmpeg,
)
from tests.api.conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER
from tests.location_support import (
    TRIVIAL_BUILD_SCRIPT,
    FakeSceneWorkerPopen,
    create_built_location,
    seed_structure_build,
)
from tests.service.test_adapter_integration import _advance_shot
from tests.service.test_surface_maps import _model_asset

_WAIT = 20.0
_AUTH = {TOKEN_HEADER: TOKEN}


def _png(bit_depth: int) -> bytes:
    """A small decodable RGB PNG, so that wait_for_job can return it as an image."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    rows = b"".join(b"\x00" + b"\x40" * (4 * 3 * bit_depth // 8) for _ in range(4))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, bit_depth, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class _Frames(FakePopen):
    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        child = super().__call__(argv, **kwargs)
        plan = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        for frame in Path(plan["outputs"]["frames_dir"]).glob("frame_*.png"):
            frame.write_bytes(_png(16 if plan["mode"] == "still" else 8))
        metadata_path = Path(plan["outputs"]["metadata"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["applied_settings"]["output_frame"] = plan.get("render_frame_start", 1)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        return child


class _Popen:
    """Scene builds and renders share one adapter; route each plan to its own fake."""

    def __init__(self) -> None:
        self.render_plans: list[dict[str, Any]] = []
        self.render = _Frames()

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        plan = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        if plan.get("operation") == "build_scene":
            return FakeSceneWorkerPopen()(argv, **kwargs)
        self.render_plans.append(plan)
        return self.render(argv, **kwargs)


class _Blocker:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def invoke(self, request: Any, job: Job, *, queue: Any, cancel: Any = None) -> Any:
        self.entered.set()
        if not self.release.wait(_WAIT):
            raise AssertionError("blocker never released")
        return SimpleNamespace(mesh_path="props/x.glb", result_path="props/x.json")

    def close(self) -> None:
        pass


class _Studio:
    def __init__(self, tmp_path: Path, *, with_asset: bool) -> None:
        path = tmp_path / "p1"
        path.mkdir()
        self.root = ProjectRoot(path)
        exe = self.root.write_bytes("fake-blender.exe", b"executable")
        self.settings = parse_settings({
            "project_root": str(path),
            "binaries": {"blender_exe": str(exe)},
            "resources": {"vram_release_timeout_seconds": 0.05},
        })
        self.store = ProjectStore(self.root)
        self._seed(with_asset)
        self.popen = _Popen()
        adapter = BlenderAdapter(
            self.root, self.settings, popen=self.popen, ffmpeg_popen=_FakeMasterFFmpeg(),
        )
        self.adapter = adapter
        lease = GpuLease(self.root, self.settings, nvml=Nvml(), worker=adapter.worker,
                         pid_alive=lambda _pid: True, ttl_seconds=30)
        queue = JobQueue(self.root, self.settings, lease, self.store, nvml=Nvml(), host=Host(),
                         quarantine=ProjectQuarantine(self.root), admission_wait_seconds=None)
        self.blocker = _Blocker()
        registry = AdapterRegistry({
            AdapterKind.SCENE: _AdapterShim(AdapterKind.SCENE, adapter, self.settings),
            AdapterKind.RENDER: _AdapterShim(AdapterKind.RENDER, adapter, self.settings),
            AdapterKind.PROP_MESH: self.blocker,
        })
        self.runner = JobRunner(lambda _p: self.store, self.settings,
                                queue_for=lambda _p: queue, adapters=registry)
        app = create_app(
            settings=Settings(project_root=tmp_path), token=TOKEN, job_runner=self.runner,
            setup_status_provider=lambda _s: {"stages": []},
        )
        self.client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)

    def _seed(self, with_asset: bool) -> None:
        store = self.store
        store.save(Project(project_id="p1", title="S8", output_profile="dvr-2005"),
                   expected_version=0)
        store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
                   expected_version=0)
        store.create(CameraProfile(camera_id="dvr-2005", profile_name="Fixture camera",
                                   camera_mode="cctv", camera_position=(0.0, -3.0, 1.5)))
        overrides: dict[str, Any] = {}
        if with_asset:
            _model_asset(self.root, store)
            overrides["placements"] = [AssetPlacement(
                asset_id="prop-enamel-pot", position=(1.0, 2.0, 0.0),
                dimensions=(0.4, 0.3, 0.25),
            )]
        create_built_location(store, **overrides)
        shot = Shot(shot_id="s1", episode_id="ep1", location_id="loc-test", duration_sec=1,
                    camera_profile="dvr-2005")
        store.create(shot)
        _advance_shot(store, shot, ShotStatus.BLOCKING)

    # -- actions ---------------------------------------------------------------------------

    def post(self, operation: str, body: dict[str, Any] | None = None) -> str:
        op = next(o for o in OPERATIONS if o.name == operation)
        url = op.path.format(project_id="p1", episode_id="ep1", shot_id="s1")
        response = self.client.post(url, json=body or {}, headers=_AUTH)
        assert response.status_code in (200, 202), response.text
        data = response.json()
        return data.get("body", data)["job_id"]

    def drain(self) -> None:
        errors: list[BaseException] = []

        def run() -> None:
            try:
                self.runner.drain()
            except JobError:
                pass  # outcomes are read from the job records
            except BaseException as error:  # noqa: BLE001
                errors.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(2 * _WAIT)
        assert not thread.is_alive(), "runner never drained"
        assert not errors, errors

    def job(self, job_id: str) -> dict[str, Any]:
        op = next(o for o in OPERATIONS if o.name == "wait_for_job")
        url = op.path.format(project_id="p1", job_id=job_id)
        response = self.client.get(url, params={"timeout_sec": 5, "detail": "true"}, headers=_AUTH)
        assert response.status_code == 200, response.text
        data = response.json()
        return data.get("body", data)

    def build(self) -> str:
        job_id = self.post("build_scene")
        self.drain()
        job = self.job(job_id)
        assert job["state"] == "completed", job
        return self.scene_output().relative_path

    def hold(self) -> None:
        self.runner.submit("p1", AdapterRequest(
            kind=AdapterKind.PROP_MESH, payload={}, record_id="blocker", record_version=0,
            episode_id=None, binding="project",
        ))
        assert self.blocker.entered.wait(_WAIT)

    def release(self) -> None:
        self.blocker.release.set()
        self.drain()

    def revise_location(self, *, rebuild: bool) -> None:
        _head, token = self.store.load_with_version(Location, "loc-test")
        revise_location_fields(
            self.store, "loc-test",
            changes={"build_script": TRIVIAL_BUILD_SCRIPT + "\n# revised\n"},
            expected_version=token,
        )
        if rebuild:
            seed_structure_build(self.store, self.store.load(Location, "loc-test"))

    def revise_shot(self) -> None:
        _head, token = self.store.load_with_version(Shot, "s1", episode_id="ep1")
        revise_shot_fields(self.store, "ep1", "s1",
                           changes={"duration_sec": 2, "narrative_beat": "revised"},
                           expected_version=token)

    # -- reading ---------------------------------------------------------------------------

    def shot(self) -> Shot:
        return self.store.load(Shot, "s1", episode_id="ep1")

    def scene_output(self) -> ShotOutput:
        return self.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.SCENE)[-1]

    def outputs(self, operation: str) -> list[ShotOutput]:
        kind = {"render_still": ShotOutputKind.STILL, "render_preview": ShotOutputKind.PREVIEW,
                "render_master": ShotOutputKind.MASTER}[operation]
        return list(self.store.list_shot_outputs("s1", episode_id="ep1", kind=kind))


def _studio(tmp_path: Path, *, with_asset: bool = False) -> _Studio:
    return _Studio(tmp_path, with_asset=with_asset)


@pytest.fixture
def studios():
    made: list[_Studio] = []
    yield made
    for studio in made:
        studio.blocker.release.set()
        try:
            studio.runner.shutdown(timeout_seconds=10)
        except Exception:  # noqa: BLE001 - teardown only
            pass


@pytest.fixture
def studio(tmp_path: Path, studios) -> _Studio:
    made = _studio(tmp_path)
    studios.append(made)
    return made


def _find(node: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        if key in node:
            found.append(node[key])
        for value in node.values():
            found.extend(_find(value, key))
    elif isinstance(node, list):
        for value in node:
            found.extend(_find(value, key))
    return found


_RENDERS = ["render_still", "render_preview", "render_master"]


@pytest.mark.parametrize("operation", _RENDERS)
@pytest.mark.parametrize("change", ["location", "location_rebuilt", "shot", "both"])
def test_revision_after_acceptance_does_not_fail_or_alter_the_queued_render(
    studio: _Studio, operation: str, change: str,
) -> None:
    scene_path = studio.build()
    receipt = json.loads(studio.root.read_text(scene_path))
    studio.hold()
    job_id = studio.post(operation)

    if change in ("location", "location_rebuilt", "both"):
        studio.revise_location(rebuild=change != "location")
    if change in ("shot", "both"):
        studio.revise_shot()
    head_after_revision = studio.shot()
    studio.release()

    job = studio.job(job_id)
    assert job["state"] == "completed", (job.get("error_message") or job)
    assert set(_find(job, "shot_version")) == {1}, job
    assert set(_find(job, "location_version")) == {1}, job
    output = studio.outputs(operation)[-1]
    assert output.record_version == 1

    plan = studio.popen.render_plans[-1]
    assert plan["shot_version"] == 1
    assert plan["scene_blend"]["sha256"] == receipt["blend_sha256"]
    assert plan["scene_blend"]["path"].endswith(receipt["blend_path"])
    if operation == "render_master":
        assert plan["frame_count"] == round(1 * plan["fps"]), "submitted duration must be used"

    head = studio.shot()
    assert head.version == head_after_revision.version


@pytest.mark.parametrize("operation", _RENDERS)
@pytest.mark.parametrize("change", ["location", "shot"])
def test_an_outdated_result_leaves_the_shot_as_if_revised_after_rendering(
    tmp_path: Path, studios, operation: str, change: str,
) -> None:
    """The existing staleness mechanism defines what "out of date" looks like."""
    def revise(studio: _Studio) -> None:
        if change == "location":
            studio.revise_location(rebuild=False)
        else:
            studio.revise_shot()

    status = []
    for order in ("render-then-revise", "revise-while-queued"):
        folder = tmp_path / order
        folder.mkdir()
        studio = _studio(folder)
        studios.append(studio)
        studio.build()
        studio.hold()
        studio.post(operation)
        if order == "revise-while-queued":
            revise(studio)
        studio.release()
        if order == "render-then-revise":
            revise(studio)
        status.append(studio.shot().status)

    assert status[1] == status[0], (
        f"render-then-revise leaves the Shot {status[0].value}; "
        f"revise-while-queued leaves it {status[1].value}"
    )


@pytest.mark.parametrize("operation", _RENDERS)
def test_unrevised_render_still_reports_its_versions_compactly(
    studio: _Studio, operation: str,
) -> None:
    studio.build()
    studio.hold()
    job_id = studio.post(operation)
    studio.release()
    job = studio.job(job_id)
    assert job["state"] == "completed", job
    assert set(_find(job, "shot_version")) == {1}
    assert set(_find(job, "location_version")) == {1}


def test_several_queued_stills_survive_a_location_revision(studio: _Studio) -> None:
    studio.build()
    studio.hold()
    jobs = [studio.post("render_still") for _ in range(3)]
    studio.revise_location(rebuild=False)
    studio.release()
    assert [studio.job(j)["state"] for j in jobs] == ["completed"] * 3


@pytest.mark.parametrize("operation", _RENDERS)
def test_rebuilding_the_scene_while_queued_never_mixes_old_and_new_inputs(
    studio: _Studio, operation: str,
) -> None:
    old_path = studio.build()
    old = json.loads(studio.root.read_text(old_path))
    studio.hold()
    job_id = studio.post(operation)

    studio.revise_location(rebuild=True)
    # A newer scene appears on the same Shot version, built from the new Location.
    request = compose_render_request(
        studio.store, shot_id="s1", episode_id="ep1", run_id="rebuild-run", mode="master",
        require_built_scene=False,
    )
    assembled = studio.adapter.assemble_scene(request, Job(
        job_id="rebuild-job", type="build_scene", shot_id="s1", run_id="rebuild-run",
    ))
    token = len(studio.store.list_shot_outputs("s1", episode_id="ep1"))
    studio.store.append_shot_output(ShotOutput(
        output_id="rebuilt-scene", episode_id="ep1", shot_id="s1", record_version=1,
        kind=ShotOutputKind.SCENE, relative_path=assembled.scene_path,
        content_sha256=hashlib.sha256(studio.root.read_bytes(assembled.scene_path)).hexdigest(),
    ), expected_version=token)
    studio.release()

    job = studio.job(job_id)
    assert job["state"] == "completed", job
    plan = studio.popen.render_plans[-1]
    assert plan["scene_blend"]["path"].endswith(old["blend_path"]), "render used the newer scene"
    assert plan["scene_blend"]["sha256"] == old["blend_sha256"]
    assert set(_find(job, "location_version")) == {1}


def _pinned_file(studio: _Studio, scene_path: str, which: str) -> str:
    receipt = json.loads(studio.root.read_text(scene_path))
    if which == "scene_blend":
        return receipt["blend_path"]
    if which == "scene_receipt":
        return scene_path
    if which == "build_metadata":
        return receipt["build_metadata_path"]
    if which == "location_structure":
        return receipt["location_structure"]["blend_path"]
    return "assets/models/prop-enamel-pot/mesh.glb"


@pytest.mark.parametrize("operation", ["render_still", "render_master"])
@pytest.mark.parametrize("damage", ["changed", "deleted"])
@pytest.mark.parametrize(
    "which", ["scene_blend", "scene_receipt", "build_metadata", "location_structure", "asset"],
)
def test_a_pinned_file_changed_or_deleted_after_submission_fails_naming_it(
    tmp_path: Path, studios, operation: str, damage: str, which: str,
) -> None:
    studio = _studio(tmp_path, with_asset=which == "asset")
    studios.append(studio)
    scene_path = studio.build()
    relative = _pinned_file(studio, scene_path, which)
    studio.hold()
    job_id = studio.post(operation)

    target = studio.root.resolve(relative)
    if damage == "deleted":
        target.unlink()
    else:
        content = target.read_bytes()
        # Stays parseable where the file is JSON, so only the checksum can catch it.
        target.write_bytes(content + (b"\n " if relative.endswith(".json") else b"tampered"))
    studio.release()

    job = studio.job(job_id)
    assert job["state"] == "failed", f"{which} {damage} went unnoticed: {job['state']}"
    message = str(job.get("error_message") or job.get("error"))
    assert Path(relative).name in message, f"error does not name {relative}: {message}"
    assert not studio.popen.render_plans, "Blender was launched on unverified inputs"


def test_a_queued_build_scene_survives_a_location_revision(studio: _Studio) -> None:
    studio.build()
    before = len(studio.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.SCENE))
    studio.hold()
    job_id = studio.post("build_scene")
    studio.revise_location(rebuild=True)
    studio.release()

    job = studio.job(job_id)
    assert job["state"] == "completed", job
    outputs = studio.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.SCENE)
    assert len(outputs) == before + 1
    receipt = json.loads(studio.root.read_text(outputs[-1].relative_path))
    assert receipt["location_structure"]["location_version"] == 1
