"""A1.9/A1.11 turntable subprocess, immutable-run, and image read contract tests.

Assumptions: ``TurntableRequest`` lives in ``blender.turntable`` and
``BlenderAdapter.render_turntable(request, job, queue=...)`` is the supervision seam. The
contract names the request and GET operation, but not their Python import paths or signatures.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import struct
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from orchestrator.api.app import create_app
from orchestrator.domain.entities import GenerationRun, Job, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore
from tests.adapters.blender.test_supervision_contract import setup as _blender_setup
from tests.service.test_asset_contract import _tiny_glb


TOKEN = "turntable-contract-token"
YAW_ORDER = [0, 90, 180, 270]


def _sheet_bytes() -> bytes:
    image = Image.new("RGB", (1024, 1024), (160, 160, 160))
    draw = ImageDraw.Draw(image)
    colors = ((90, 100, 110), (120, 110, 100), (100, 120, 110), (110, 100, 120))
    for index, (yaw, color) in enumerate(zip(YAW_ORDER, colors)):
        x = (index % 2) * 512
        y = (index // 2) * 512
        draw.rectangle((x, y, x + 511, y + 511), fill=color)
        draw.text((x + 20, y + 20), str(yaw), fill=(255, 255, 255))
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _textured_glb(bounds: tuple[float, float, float], *, face_count: int = 12) -> bytes:
    """Extend the shared cuboid fixture with embedded UVs and a texture image."""
    raw = _tiny_glb(bounds)
    json_length, _json_kind = struct.unpack_from("<I4s", raw, 12)
    document = json.loads(raw[20:20 + json_length])
    binary_header = 20 + json_length
    binary_length, _binary_kind = struct.unpack_from("<I4s", raw, binary_header)
    binary_start = binary_header + 8
    original_binary = raw[binary_start:binary_start + binary_length]
    positions = original_binary[:document["bufferViews"][0]["byteLength"]]
    index_values = (0, 1, 2) * face_count
    index_bytes = b"".join(struct.pack("<H", value) for value in index_values)
    binary = bytearray(positions + index_bytes)
    document["bufferViews"][1]["byteOffset"] = len(positions)
    document["bufferViews"][1]["byteLength"] = len(index_bytes)
    document["accessors"][1]["count"] = len(index_values)

    uv_bytes = b"".join(struct.pack("<2f", *uv) for uv in (
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
    ))
    uv_offset = len(binary)
    binary.extend(uv_bytes)
    uv_view_index = len(document["bufferViews"])
    document["bufferViews"].append({
        "buffer": 0, "byteOffset": uv_offset, "byteLength": len(uv_bytes), "target": 34962,
    })
    uv_accessor_index = len(document["accessors"])
    document["accessors"].append({
        "bufferView": uv_view_index, "componentType": 5126, "count": 8, "type": "VEC2",
    })
    document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = uv_accessor_index

    texture = Image.new("RGB", (2, 2), (120, 80, 40))
    image_stream = BytesIO()
    texture.save(image_stream, format="PNG")
    image_bytes = image_stream.getvalue()
    image_offset = len(binary)
    binary.extend(image_bytes)
    image_view_index = len(document["bufferViews"])
    document["bufferViews"].append({
        "buffer": 0, "byteOffset": image_offset, "byteLength": len(image_bytes),
    })
    document["images"] = [{"bufferView": image_view_index, "mimeType": "image/png"}]
    document["textures"] = [{"source": 0}]
    document["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    document["meshes"][0]["primitives"][0]["material"] = 0
    document["buffers"][0]["byteLength"] = len(binary)

    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    binary_chunk = bytes(binary) + b"\0" * ((-len(binary)) % 4)
    total_length = 12 + 8 + len(json_chunk) + 8 + len(binary_chunk)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, total_length),
        struct.pack("<I4s", len(json_chunk), b"JSON"), json_chunk,
        struct.pack("<I4s", len(binary_chunk), b"BIN\0"), binary_chunk,
    ))


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _walk_strings(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _walk_strings(child)


class _Child:
    pid = 9922
    returncode = 0

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


class _TurntablePopen:
    """Writes the render outputs named by the actual Blender plan; never starts Blender."""

    def __init__(self) -> None:
        self.plans: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> _Child:
        assert kwargs.get("shell") in (None, False)
        plan_path = Path(argv[-1])
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        self.plans.append(plan)
        strings = list(_walk_strings(plan))
        output_paths = plan["outputs"]
        view_paths = [Path(item) for item in output_paths["views"]]
        metadata_path = Path(output_paths["metadata"])
        mesh_paths = [Path(item) for item in strings if Path(item).name == "mesh.glb"]
        assert len(view_paths) == 4, f"turntable plan must declare four view images: {view_paths!r}"
        mesh_path = next((item for item in mesh_paths if item.is_file()), None)
        assert mesh_path is not None, f"turntable plan did not name its validated mesh: {strings!r}"
        sheet = Image.open(BytesIO(_sheet_bytes()))
        for index, view_path in enumerate(view_paths):
            x = (index % 2) * 512
            y = (index // 2) * 512
            view_path.parent.mkdir(parents=True, exist_ok=True)
            sheet.crop((x, y, x + 512, y + 512)).save(view_path, format="PNG")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps({
            "status": "completed",
            "engine": "BLENDER_EEVEE",
            "tool_version": "fake-blender",
            "build_hash": "fake-build",
        }), encoding="utf-8")
        stream = kwargs.get("stdout")
        if stream is not None:
            try:
                stream.write(b"fake turntable completed\n")
            except TypeError:
                stream.write("fake turntable completed\n")
            stream.flush()
        return _Child()


def _request(mesh_run_id: str, turntable_run_id: str, mesh_path: str, mesh_sha256: str):
    module = importlib.import_module("orchestrator.adapters.blender.turntable")
    request_type = getattr(module, "TurntableRequest")
    return request_type(
        mesh_run_id=mesh_run_id,
        turntable_run_id=turntable_run_id,
        mesh_path=mesh_path,
        mesh_sha256=mesh_sha256,
    )


def test_fake_blender_turntable_runs_are_immutable_and_hash_both_outputs(tmp_path: Path) -> None:
    fake = _TurntablePopen()
    project_path = tmp_path / "turntable-render"
    project_path.mkdir(parents=True)
    root, settings, adapter, queue, _old_job = _blender_setup(
        project_path, floor=0.001, popen=fake,
    )
    mesh_relative = "props/meshes/mesh-run-1/mesh.glb"
    mesh_bytes = _textured_glb((0.5, 1.0, 2.0))
    root.write_bytes(mesh_relative, mesh_bytes)
    mesh_hash = hashlib.sha256(mesh_bytes).hexdigest()
    store = ProjectStore(root)
    mesh_generation = GenerationRun(
        run_id="mesh-run-1", tool="comfyui-trellis2", tool_version="fixture",
        invocation="{}", output_paths=[mesh_relative], output_hashes={
            mesh_relative: mesh_hash,
        }, status="completed",
    )
    store.save(mesh_generation, expected_version=0)
    render = getattr(adapter, "render_turntable")
    completed: list[tuple[str, bytes]] = []

    for run_id in ("turntable-run-1", "turntable-run-2"):
        request = _request("mesh-run-1", run_id, mesh_relative, mesh_hash)
        job = Job(job_id=f"job-{run_id}", type="prop_turntable", target_id="mesh-run-1",
                  run_id=run_id)
        result = render(request, job, queue=queue)
        run = result.generation_run
        assert run.run_id == run_id and run.status == "completed"
        assert len(run.output_paths) == 2
        sheet_rel = next(path for path in run.output_paths if Path(path).name == "turntable.png")
        sidecar_rel = next(path for path in run.output_paths if Path(path).name == "turntable.json")
        sheet_path = root.resolve(sheet_rel)
        sheet = sheet_path.read_bytes()
        sidecar = json.loads(root.read_text(sidecar_rel, encoding="utf-8"))
        assert run.output_hashes[sheet_rel] == hashlib.sha256(sheet).hexdigest()
        assert run.output_hashes[sidecar_rel] == hashlib.sha256(
            root.read_bytes(sidecar_rel)
        ).hexdigest()
        assert sidecar["mesh_run_id"] == "mesh-run-1"
        assert sidecar["mesh_sha256"] == mesh_hash
        assert sidecar["sheet_sha256"] == hashlib.sha256(sheet).hexdigest()
        assert sidecar["yaw_order"] == YAW_ORDER
        with Image.open(sheet_path) as image:
            image.load()
            assert image.size == (1024, 1024)
        completed.append((sheet_rel, sheet))

    first_path, first_bytes = completed[0]
    assert completed[0][0] != completed[1][0]
    assert root.read_bytes(first_path) == first_bytes, "the second turntable run overwrote the first"
    assert "/turntables/turntable-run-1/" in completed[0][0].replace("\\", "/")
    assert "/turntables/turntable-run-2/" in completed[1][0].replace("\\", "/")


def test_get_prop_turntable_returns_the_persisted_image_envelope(tmp_path: Path) -> None:
    projects_path = tmp_path / "projects"
    projects_path.mkdir(parents=True)
    base = ProjectRoot(projects_path)
    base.make_dir("p1")
    root = ProjectRoot(base.resolve("p1"))
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="turntable read fixture", output_profile="dvr-2005"), expected_version=0)

    mesh_rel = "props/meshes/mesh-read/mesh.glb"
    mesh_bytes = _textured_glb((0.5, 1.0, 2.0), face_count=10_000)
    root.write_bytes(mesh_rel, mesh_bytes)
    mesh_hash = hashlib.sha256(mesh_bytes).hexdigest()
    mesh_metadata_rel = "props/meshes/mesh-read/metadata.json"
    mesh_metadata = {
        "run_id": "mesh-read",
        "status": "completed",
        "reference_asset_id": "prop-ref-read",
        "detail": "clutter",
        "seed": 70707,
    }
    mesh_metadata_bytes = (json.dumps(mesh_metadata, sort_keys=True) + "\n").encode()
    root.write_bytes(mesh_metadata_rel, mesh_metadata_bytes)
    store.save(GenerationRun(
        run_id="mesh-read", tool="comfyui-trellis2", tool_version="fixture", invocation="{}",
        seed=70707,
        settings={"detail": "clutter", "target_face_num": 10_000,
                  "reference_asset_id": "prop-ref-read"},
        output_paths=[mesh_rel, mesh_metadata_rel], output_hashes={
            mesh_rel: mesh_hash,
            mesh_metadata_rel: hashlib.sha256(mesh_metadata_bytes).hexdigest(),
        }, status="completed",
    ), expected_version=0)

    sheet_rel = "props/meshes/mesh-read/turntables/turntable-read/turntable.png"
    sidecar_rel = "props/meshes/mesh-read/turntables/turntable-read/turntable.json"
    sheet = _sheet_bytes()
    sheet_hash = hashlib.sha256(sheet).hexdigest()
    sidecar_bytes = (json.dumps({
        "mesh_run_id": "mesh-read",
        "mesh_sha256": mesh_hash,
        "sheet_sha256": sheet_hash,
        "yaw_order": YAW_ORDER,
        "camera": importlib.import_module(
            "orchestrator.adapters.blender.turntable"
        ).turntable_camera_settings(),
        "engine": "BLENDER_EEVEE",
        "resolution": [1024, 1024],
    }, sort_keys=True) + "\n").encode()
    root.write_bytes(sheet_rel, sheet)
    root.write_bytes(sidecar_rel, sidecar_bytes)
    store.save(GenerationRun(
        run_id="turntable-read", tool="blender", tool_version="5.2.0",
        invocation="turntable request", input_paths=[mesh_rel],
        output_paths=[sheet_rel, sidecar_rel],
        output_hashes={sheet_rel: sheet_hash,
                       sidecar_rel: hashlib.sha256(sidecar_bytes).hexdigest()},
        status="completed",
    ), expected_version=0)

    app = create_app(settings=Settings(project_root=base.path), token=TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as client:
        response = client.get(
            "/projects/p1/props/turntables/turntable-read",
            headers={"X-Loopback-Token": TOKEN},
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["turntable_run_id"] == "turntable-read"
    assert payload["mesh_run_id"] == "mesh-read"
    assert payload["sheet_sha256"] == sheet_hash
    assert len(payload["images"]) == 1
    image = payload["images"][0]
    assert image["mime_type"] == "image/png"
    assert base64.b64decode(image["data_base64"], validate=True) == sheet

