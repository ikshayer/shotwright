"""S6 item 1: the prop turntable rig reads colour, not glare.

Written from the S6 brief only: camera 20-30 degrees above horizontal, light energies about
0.35-0.4x the old 300/220/180 W, AgX, the four yaws and -Y front kept, and sidecars written by
the old rig still accepted. Blender is never started; the worker's light and view-transform
choices are read from its source with ``ast``.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from orchestrator.adapters.blender import turntable, worker
from orchestrator.api.app import create_app
from orchestrator.domain.entities import GenerationRun, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore
from tests.adapters.blender.test_turntable_contract import (
    TOKEN,
    YAW_ORDER,
    _sheet_bytes,
    _textured_glb,
)

_OLD_ENERGIES = (300.0, 220.0, 180.0)

# The camera the rig used before S6, as recorded in existing turntable sidecars.
_LEGACY_CAMERA = {
    "projection": "orthographic",
    "position_axis": "-Y",
    "look_direction": "+Y",
    "elevation": "slightly_above_object_center",
    "position_offset_m": [0.0, -3.0, 0.18],
    "ortho_scale_m": 1.2,
}


def _elevation_deg(camera: dict) -> float:
    _x, y, z = camera["position_offset_m"]
    return math.degrees(math.atan2(z, abs(y)))


def test_camera_is_20_to_30_degrees_above_horizontal() -> None:
    camera = turntable.turntable_camera_settings()

    assert 20.0 <= _elevation_deg(camera) <= 30.0


def test_camera_still_sits_on_minus_y_looking_plus_y_orthographically() -> None:
    camera = turntable.turntable_camera_settings()

    assert camera["projection"] == "orthographic"
    assert camera["position_axis"] == "-Y"
    assert camera["look_direction"] == "+Y"
    x, y, _z = camera["position_offset_m"]
    assert x == 0.0 and y < 0.0
    assert camera["ortho_scale_m"] > 0


def test_four_yaw_views_are_kept_in_the_plan() -> None:
    assert list(turntable.TURN_TABLE_YAW_ORDER) == [0, 90, 180, 270]
    request = turntable.TurntableRequest(
        mesh_run_id="m", turntable_run_id="t", mesh_path="props/meshes/m/mesh.glb",
        mesh_sha256="a" * 64,
    )
    base = Path("C:/x") if Path("C:/").exists() else Path("/x")
    plan = turntable.build_turntable_plan(
        request, mesh_path=base / "m.glb",
        view_paths=tuple(base / f"v{i}.png" for i in range(4)),
        sheet_path=base / "s.png", sidecar_path=base / "s.json",
        metadata_path=base / "meta.json", temp_dir=base / "tmp",
    )

    assert plan["yaw_order"] == [0, 90, 180, 270]
    assert len(plan["outputs"]["views"]) == 4
    assert plan["camera"] == turntable.turntable_camera_settings()


def _run_turntable_tree() -> ast.FunctionDef:
    source = Path(worker.__file__).read_text(encoding="utf-8")
    return next(
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_run_turntable"
    )


def test_light_energies_are_lowered_to_about_0_35_to_0_4_of_the_old_rig() -> None:
    energies = [
        call.args[2].value
        for call in ast.walk(_run_turntable_tree())
        if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "area_light"
        and len(call.args) >= 3 and isinstance(call.args[2], ast.Constant)
    ]

    assert len(energies) == 3
    for energy, old in zip(energies, _OLD_ENERGIES):
        assert 0.33 * old <= energy <= 0.42 * old, (energy, old)


def test_turntable_uses_the_agx_view_transform() -> None:
    assigned = [
        node.value.value
        for node in ast.walk(_run_turntable_tree())
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        and any(isinstance(t, ast.Attribute) and t.attr == "view_transform" for t in node.targets)
    ]

    assert assigned == ["AgX"]


def test_legacy_camera_helper_matches_the_recorded_old_rig() -> None:
    assert turntable.legacy_turntable_camera_settings() == _LEGACY_CAMERA
    assert turntable.legacy_turntable_camera_settings() != turntable.turntable_camera_settings()


def _get_turntable(tmp_path: Path, camera: dict) -> tuple[int, dict, bytes]:
    projects_path = tmp_path / "projects"
    projects_path.mkdir(parents=True)
    base = ProjectRoot(projects_path)
    base.make_dir("p1")
    root = ProjectRoot(base.resolve("p1"))
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="s6 turntable", output_profile="dvr-2005"),
               expected_version=0)
    mesh_rel = "props/meshes/mesh-read/mesh.glb"
    mesh_bytes = _textured_glb((0.5, 1.0, 2.0), face_count=10_000)
    root.write_bytes(mesh_rel, mesh_bytes)
    mesh_hash = hashlib.sha256(mesh_bytes).hexdigest()
    meta_rel = "props/meshes/mesh-read/metadata.json"
    meta = (json.dumps({"run_id": "mesh-read", "status": "completed",
                        "reference_asset_id": "prop-ref-read", "detail": "clutter",
                        "seed": 70707}, sort_keys=True) + "\n").encode()
    root.write_bytes(meta_rel, meta)
    store.save(GenerationRun(
        run_id="mesh-read", tool="comfyui-trellis2", tool_version="fixture", invocation="{}",
        seed=70707,
        settings={"detail": "clutter", "target_face_num": 10_000,
                  "reference_asset_id": "prop-ref-read"},
        output_paths=[mesh_rel, meta_rel],
        output_hashes={mesh_rel: mesh_hash, meta_rel: hashlib.sha256(meta).hexdigest()},
        status="completed",
    ), expected_version=0)
    sheet_rel = "props/meshes/mesh-read/turntables/turntable-read/turntable.png"
    sidecar_rel = "props/meshes/mesh-read/turntables/turntable-read/turntable.json"
    sheet = _sheet_bytes()
    sheet_hash = hashlib.sha256(sheet).hexdigest()
    sidecar = (json.dumps({
        "mesh_run_id": "mesh-read", "mesh_sha256": mesh_hash, "sheet_sha256": sheet_hash,
        "yaw_order": YAW_ORDER, "camera": camera, "engine": "BLENDER_EEVEE",
        "resolution": [1024, 1024],
    }, sort_keys=True) + "\n").encode()
    root.write_bytes(sheet_rel, sheet)
    root.write_bytes(sidecar_rel, sidecar)
    store.save(GenerationRun(
        run_id="turntable-read", tool="blender", tool_version="5.2.0",
        invocation="turntable request", input_paths=[mesh_rel],
        output_paths=[sheet_rel, sidecar_rel],
        output_hashes={sheet_rel: sheet_hash, sidecar_rel: hashlib.sha256(sidecar).hexdigest()},
        status="completed",
    ), expected_version=0)
    app = create_app(settings=Settings(project_root=base.path), token=TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as client:
        response = client.get("/projects/p1/props/turntables/turntable-read",
                              headers={"X-Loopback-Token": TOKEN})
    return response.status_code, response.json(), sheet


def test_a_legacy_turntable_sidecar_is_still_readable(tmp_path: Path) -> None:
    status, payload, sheet = _get_turntable(tmp_path, dict(_LEGACY_CAMERA))

    assert status == 200, payload
    assert base64.b64decode(payload["images"][0]["data_base64"]) == sheet


def test_a_new_rig_turntable_sidecar_is_readable(tmp_path: Path) -> None:
    status, _payload, _sheet = _get_turntable(tmp_path, turntable.turntable_camera_settings())

    assert status == 200


def test_an_unknown_camera_in_the_sidecar_is_still_refused(tmp_path: Path) -> None:
    camera = dict(_LEGACY_CAMERA, ortho_scale_m=9.9)

    status, _payload, _sheet = _get_turntable(tmp_path, camera)

    assert status != 200
