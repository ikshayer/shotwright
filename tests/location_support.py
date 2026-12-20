"""Shared fixtures for tests that need a Location or a scene but not a real structure build.

Shotwright has no built-in room. A Location owns a Blender Python ``build_script`` and a
shot builds on the hash-verified structure the sandboxed ``build_location`` operation
produced. These helpers stand in for that operation: they save a trivial script and a
fake *successful* GenerationRun receipt (``structure.blend`` + ``report.json`` written
through the project's ProjectRoot, with real hashes), which is exactly what
``orchestrator.service.compose.load_current_location_build`` verifies. Nothing here runs
Blender or the sandbox.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from collections.abc import Sequence
from types import SimpleNamespace

from orchestrator.adapters.blender.scene import (
    LightSpec,
    LocationStructureBinding,
    MaterialSpec,
    ObjectSpec,
    RenderRequest,
    SceneSpec,
)
from orchestrator.domain.entities import CameraProfile, GenerationRun, Location
from orchestrator.service.compose import location_build_input_hashes
from orchestrator.store.json_store import ProjectStore, RecordNotFound

TRIVIAL_BUILD_SCRIPT = (
    "import bpy\n"
    "bpy.ops.mesh.primitive_plane_add(size=6)\n"
)

DEFAULT_BOUNDS = ((-3.0, -2.0, 0.0), (3.0, 2.0, 2.7))
DEFAULT_MATERIALS = ("Plaster", "Floor")
DEFAULT_RUN_ID = "build-loc-test-v1"
# Canonical worker-plan digest of ``render_request()`` (primitive scene + the fake
# structure binding), re-pinned for S3 (default 35 mm lens; was S2a: 24 fps 1920x1080 16:9, render_semantics_version 2, render_settings, per-asset anchor).
STATIC_PLAN_SHA256 = "d66169d6dbe0e38be877da6f35f3fd072ba915bceed4e0cb8ce6f04d9fe2f1d2"


def _fake_blend_bytes(run_id: str) -> bytes:
    return b"BLENDER-v500 fake structure blend for " + run_id.encode()


STRUCTURE_SHA256 = hashlib.sha256(_fake_blend_bytes(DEFAULT_RUN_ID)).hexdigest()


def primitive_scene() -> SceneSpec:
    """A deterministic primitive-only scene (floor, seeded clutter, three panels).

    This is a plain fixture of boxes and cylinders. It is not a room and carries no
    shell: structure comes from a Location build, never from a SceneSpec.
    """
    rng = random.Random(1977)
    mats = (
        MaterialSpec(name="Plaster", color=(0.52, 0.5, 0.47, 1), roughness=0.78),
        MaterialSpec(name="Lino", color=(0.3, 0.29, 0.28, 1), roughness=0.42),
        MaterialSpec(name="Clutter", color=(0.36, 0.33, 0.3, 1), roughness=0.65),
    )
    objs: list[ObjectSpec] = [
        ObjectSpec(name="Floor", kind="box", location=(0, 0, -0.025),
                   dimensions=(6, 4, 0.05), material="Lino"),
    ]
    cam = (-2.75, -1.75, 2.52)
    count = 0
    tries = 0
    while count < 22 and tries < 400:
        tries += 1
        kind_idx = count % 3
        x, y = rng.uniform(-2.5, 2.5), rng.uniform(-1.5, 1.5)
        if ((x - cam[0]) ** 2 + (y - cam[1]) ** 2 + (0.5 - cam[2]) ** 2) ** 0.5 < 1.6:
            continue
        if kind_idx == 0:
            side = rng.uniform(0.25, 0.7)
            item = ObjectSpec(name=f"Clutter{count:02d}", kind="box", location=(x, y, 0.3),
                              dimensions=(side, side, side), material="Clutter")
        elif kind_idx == 1:
            radius, depth = rng.uniform(0.1, 0.25), rng.uniform(0.4, 1.1)
            item = ObjectSpec(name=f"Clutter{count:02d}", kind="cylinder", location=(x, y, 0.45),
                              dimensions=(radius * 2, radius * 2, depth), material="Clutter")
        else:
            side = rng.uniform(0.4, 1.0)
            item = ObjectSpec(name=f"Clutter{count:02d}", kind="box", location=(x, y, 0.5),
                              dimensions=(side, side, side), material="Clutter")
        objs.append(item)
        count += 1
    assert count == 22
    lights = (
        LightSpec(name="Panel0", location=(-1.6, 0.1, 2.62), energy=120, color=(1, 0.86, 0.68), size=1.1),
        LightSpec(name="Panel1", location=(1.7, 0.1, 2.62), energy=120, color=(0.80, 0.88, 1), size=1.1),
        LightSpec(name="PanelFar", location=(0.2, 1.1, 2.62), energy=110, color=(1, 0.9, 0.75), size=1.1),
    )
    return SceneSpec(materials=mats, objects=tuple(objs), lights=lights,
                     camera_location=cam, camera_target=(0.3, 0.2, 1.15))


def structure_binding(
    *, location_id: str = "loc-test", location_version: int = 1,
    build_run_id: str = DEFAULT_RUN_ID,
) -> LocationStructureBinding:
    """The binding ``seed_structure_build`` produces for ``loc-test`` version 1."""
    return LocationStructureBinding(
        blend_path=f"generations/{build_run_id}/structure.blend",
        sha256=hashlib.sha256(_fake_blend_bytes(build_run_id)).hexdigest(),
        location_id=location_id,
        location_version=location_version,
        build_run_id=build_run_id,
    )


def render_request(
    *, scene: SceneSpec | None = None, shot_id: str = "shot-1", shot_version: int = 2,
    run_id: str = "run-1", degrade_seed: int = 9, duration_sec: float = 1.01,
    camera_profile: CameraProfile | None = None, **overrides: object,
) -> RenderRequest:
    """A RenderRequest over ``primitive_scene`` with a (fake) structure binding."""
    values: dict[str, object] = {
        "shot_id": shot_id,
        "shot_version": shot_version,
        "run_id": run_id,
        "degrade_seed": degrade_seed,
        "duration_sec": duration_sec,
        "camera_profile": camera_profile or CameraProfile(camera_id="cam", profile_name="test", camera_mode="cctv"),
        "scene": scene or primitive_scene(),
        "location_structure": structure_binding(),
    }
    values.update(overrides)
    return RenderRequest(**values)


def make_location(location_id: str = "loc-test", **overrides: object) -> Location:
    values: dict[str, object] = {
        "location_id": location_id,
        "build_script": TRIVIAL_BUILD_SCRIPT,
    }
    values.update(overrides)
    return Location(**values)


def seed_structure_build(
    store: ProjectStore,
    location: Location,
    *,
    run_id: str | None = None,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = DEFAULT_BOUNDS,
    materials: Sequence[str] = DEFAULT_MATERIALS,
    status: str = "completed",
) -> GenerationRun:
    """Persist a fake structure build receipt for ``location`` at its current version."""
    run_id = run_id or f"build-{location.location_id}-v{location.version}"  # == DEFAULT_RUN_ID for loc-test v1
    root = store._root
    prefix = f"generations/{run_id}"
    root.make_dir(prefix)
    blend = f"{prefix}/structure.blend"
    report = f"{prefix}/report.json"
    root.write_bytes(blend, _fake_blend_bytes(run_id))
    root.write_text(report, json.dumps({
        "success": True,
        "materials": [{"name": name} for name in materials],
        "overall_bounds": {"min": list(bounds[0]), "max": list(bounds[1])},
    }))
    hashes = {
        path: hashlib.sha256(root.read_bytes(path)).hexdigest()
        for path in (blend, report)
    }
    run = GenerationRun(
        run_id=run_id,
        tool="blender_location_build",
        tool_version="test",
        invocation=f"location={location.location_id}@{location.version}",
        output_paths=list(hashes),
        output_hashes=hashes,
        status=status,
        target_kind="location",
        target_id=location.location_id,
        target_version=location.version,
        input_hashes=location_build_input_hashes(store, location),
        completion_order=1 + max(
            (r.completion_order or 0 for r in store.list_generation_runs()
             if r.target_kind == "location" and r.target_id == location.location_id),
            default=0,
        ),
    )
    store.save(run, expected_version=0)
    return run


def create_built_location(
    store: ProjectStore, location_id: str = "loc-test", **overrides: object,
) -> Location:
    """Create a Location and give it a successful structure build; return the stored record."""
    store.create(make_location(location_id, **overrides))
    location = store.load(Location, location_id)
    seed_structure_build(store, location)
    return location


def inject_composed_scene(monkeypatch: object, scene: SceneSpec) -> None:
    """Make the composer return ``scene`` for any Location, as the old room monkeypatch did.

    ``monkeypatch`` is a ``pytest.MonkeyPatch``. The composer still resolves and verifies
    the Location's structure build; only the placement/camera SceneSpec is replaced.
    """
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "orchestrator.service.compose.compose_scene_for_location",
        lambda _location, *, bounds, camera_target=None: scene,
    )


SAVED_SCENE_BLEND_PATH = "scenes/shot-1/v0002/scene-run/scene.blend"
SAVED_SCENE_BLEND_BYTES = b"BLENDER-v300 saved shot scene"
SAVED_SCENE_BLEND_SHA256 = hashlib.sha256(SAVED_SCENE_BLEND_BYTES).hexdigest()


def saved_scene_fields() -> dict[str, str]:
    """RenderRequest fields pointing at the scene ``seed_saved_scene`` writes."""
    return {
        "scene_blend_path": SAVED_SCENE_BLEND_PATH,
        "scene_blend_sha256": SAVED_SCENE_BLEND_SHA256,
    }


def seed_saved_scene(
    root: object, *, structure: LocationStructureBinding | None = None,
) -> None:
    """Write the saved shot scene (.blend + current scene.json receipt) a render opens.

    ``render`` refuses a request without a saved scene whose sidecar binds it to the
    request's Location structure. ``root`` is a ``ProjectRoot``.
    """
    structure = structure or structure_binding()
    store = ProjectStore(root)  # type: ignore[arg-type]
    try:
        store.load(Location, structure.location_id)
    except RecordNotFound:
        create_built_location(store, structure.location_id)
    expected = structure.model_dump(mode="json")
    root.write_bytes(SAVED_SCENE_BLEND_PATH, SAVED_SCENE_BLEND_BYTES)  # type: ignore[attr-defined]
    plan = {
        "shot_id": "shot-1",
        "shot_version": 2,
        "run_id": "run-1",
        "location_structure": expected,
    }
    metadata_relative = SAVED_SCENE_BLEND_PATH.rsplit("/", 1)[0] + "/build-metadata.json"
    metadata = {
        "schema_version": 1,
        "shot_id": plan["shot_id"],
        "shot_version": plan["shot_version"],
        "run_id": plan["run_id"],
        "status": "completed",
    }
    metadata_text = json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False)
    root.write_text(metadata_relative, metadata_text)  # type: ignore[attr-defined]
    root.write_text(  # type: ignore[attr-defined]
        SAVED_SCENE_BLEND_PATH.rsplit("/", 1)[0] + "/scene.json",
        json.dumps({
            "schema_version": 2,
            "plan": plan,
            "blend_path": SAVED_SCENE_BLEND_PATH,
            "blend_sha256": SAVED_SCENE_BLEND_SHA256,
            "location_structure": expected,
            "location_current_at_completion": True,
            "build_metadata_path": metadata_relative,
            "build_metadata_sha256": hashlib.sha256(metadata_text.encode("utf-8")).hexdigest(),
        }),
    )


def persist_scene_plan(root: object, request: RenderRequest) -> SimpleNamespace:
    """Write the scene.json artifact ``build_scene`` leaves, without launching Blender.

    ``BlenderAdapter.assemble_scene`` now runs Blender to open the Location structure;
    tests that only need the persisted plan (credits, receipts) write it directly.
    """
    from orchestrator.adapters.blender.scene import build_scene_plan

    scene_path = (
        f"scenes/{request.shot_id}/v{request.shot_version:04d}/{request.run_id}/scene.json"
    )
    root.write_text(  # type: ignore[attr-defined]
        scene_path,
        json.dumps({"schema_version": 2, "plan": build_scene_plan(request)},
                   sort_keys=True, indent=2, allow_nan=False),
    )
    return SimpleNamespace(scene_path=scene_path)


class FakeSceneWorkerPopen:
    """Popen-shaped fake of the CPU-only build_scene worker: it writes the planned outputs.

    It honours the shared-base plan: a ``built`` base writes the staged static blend,
    a ``reused`` base writes nothing and only reports its key and action.
    """

    pid = 4747

    def __init__(self) -> None:
        self.launches: list[list[str]] = []
        self.plans: list[dict[str, object]] = []
        self.returncode: int | None = None

    def __call__(self, argv: list[str], **_kwargs: object) -> FakeSceneWorkerPopen:
        self.launches.append(argv)
        plan = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        assert plan["operation"] == "build_scene"
        assert "--disable-autoexec" in argv
        self.plans.append(plan)
        Path(plan["outputs"]["blend"]).write_bytes(b"BLENDER-v300 shot scene")
        base = plan["shared_base"]
        evidence: dict[str, object] = {"key": base["key"], "action": base["action"]}
        if base["action"] == "built":
            output = Path(base["output"])
            output.write_bytes(b"BLENDER-v300 static base " + base["key"].encode())
            evidence["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        Path(plan["outputs"]["metadata"]).write_text(
            json.dumps({
                "status": "completed",
                "shot_id": plan["shot_id"],
                "shot_version": plan["shot_version"],
                "run_id": plan["run_id"],
                "shared_base": evidence,
            }),
            encoding="utf-8",
        )
        self.returncode = 0
        return self

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def assemble_scene_with_fake_worker(root: object, request: RenderRequest) -> object:
    """Run the real ``BlenderAdapter.assemble_scene`` against ``FakeSceneWorkerPopen``.

    Returns its ``SceneAssemblyResult``; the scene.json it persists carries the same
    receipt keys (blend path/hash, Location structure binding) the composer re-reads.
    """
    from orchestrator.adapters.blender.runner import BlenderAdapter
    from orchestrator.domain.entities import Job
    from orchestrator.platform.settings import parse_settings

    exe_name = "fake-blender.exe"
    if not root.resolve(exe_name).exists():  # type: ignore[attr-defined]
        root.write_bytes(exe_name, b"not an executable")  # type: ignore[attr-defined]
    settings = parse_settings({
        "project_root": str(root.path),  # type: ignore[attr-defined]
        "binaries": {"blender_exe": str(root.resolve(exe_name))},  # type: ignore[attr-defined]
    })
    adapter = BlenderAdapter(root, settings, popen=FakeSceneWorkerPopen())  # type: ignore[arg-type]
    return adapter.assemble_scene(request, Job(
        job_id=f"job-{request.run_id}", type="build_scene",
        shot_id=request.shot_id, run_id=request.run_id,
    ))
