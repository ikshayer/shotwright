"""TRELLIS graph and GLB contract tests (PROP_GENERATION_CONTRACT.md, Amendment 1 wins)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import struct
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from orchestrator.platform.errors import JobError, JobErrorKind

OBJECT_INFO = Path(__file__).parents[2] / "fixtures" / "props_p" / "trellis_object_info.json"
TRELLIS_CLASSES = {
    "Trellis2LoadImageWithTransparency_GGUF",
    "Trellis2PreProcessImage_GGUF",
    "Trellis2LoadModel_GGUF",
    "Trellis2MeshWithVoxelGenerator_GGUF",
    "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF",
    "Trellis2ExportMesh_GGUF",
}
def _one_pixel_png() -> bytes:
    output = io.BytesIO()
    Image.new("RGBA", (1, 1), (255, 255, 255, 255)).save(output, format="PNG")
    return output.getvalue()


_PNG_1X1 = _one_pixel_png()


def object_info() -> dict[str, Any]:
    """The recorded input/output subset from the installed GGUF node source."""
    return json.loads(OBJECT_INFO.read_text(encoding="utf-8"))


def _expect_rejection(call, *args: Any, **kwargs: Any) -> None:
    """Catch a domain validation error, not a missing seam or a Python call error."""
    with pytest.raises(Exception) as caught:
        call(*args, **kwargs)
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))


def _workflow(detail: str = "standard", *, info: dict[str, Any] | None = None) -> dict[str, Any]:
    # The contract specifies the graph-builder seam but leaves its request model open.
    from orchestrator.adapters.comfyui.trellis_workflow import (
        TrellisWorkflowRequest, build_trellis_workflow,
    )

    request = TrellisWorkflowRequest(detail=detail, seed=9137)
    return build_trellis_workflow(
        request, object_info() if info is None else info,
        input_name="prop-reference.png", output_prefix="props/mesh-1/mesh",
    )


def _node(graph: dict[str, Any], class_type: str) -> dict[str, Any]:
    found = [node for node in graph.values() if node.get("class_type") == class_type]
    assert len(found) == 1, f"expected one {class_type}, found {len(found)}"
    return found[0]["inputs"]


def _bare_trellis_adapter(tmp_path: Path):
    """Construct the adapter's pure validation seams without creating a worker."""
    from orchestrator.adapters.comfyui.trellis_runner import TrellisAdapter

    adapter = object.__new__(TrellisAdapter)
    adapter._cancel = None
    adapter._queue = None
    adapter._token = None
    adapter._active_prompt = None
    adapter.node_source_root = tmp_path / "node-source"
    adapter.lock_path = tmp_path / "trellis_nodes.lock.json"
    adapter.root = None
    adapter.profile = None
    adapter.settings = None
    adapter._runtime_rel = "runtime/trellis-test"
    return adapter


def _node_fixture(adapter: Any) -> tuple[tuple[str, ...], dict[str, str]]:
    from orchestrator.adapters.comfyui.profiles import TRELLIS_CUSTOM_NODE_NAMES

    names = tuple(TRELLIS_CUSTOM_NODE_NAMES)
    lock_nodes: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for index, name in enumerate(names):
        content = f"approved node source {index}".encode()
        target = adapter.node_source_root / name / "nodes.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        hashes[name] = digest
        lock_nodes[name] = {"files": [{"path": "nodes.py", "sha256": digest, "bytes": len(content)}]}
    adapter.lock_path.parent.mkdir(parents=True, exist_ok=True)
    adapter.lock_path.write_text(json.dumps({"nodes": lock_nodes}), encoding="utf-8")
    return names, hashes


def _create_directory_junction(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        result = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise OSError(f"could not create fixture junction: {result.stderr or result.stdout}")
    else:
        link.symlink_to(target, target_is_directory=True)


def _job():
    from orchestrator.domain.entities import Job

    return Job(job_id="job-1", type="prop_mesh", run_id="run-1", target_id="run-1")


@pytest.mark.parametrize(
    ("detail", "pipeline", "target_faces", "texture_size", "dual_resolution"),
    [
        ("clutter", "512", 10_000, 512, "512"),
        ("standard", "1024_cascade", 25_000, 1024, "1024"),
        ("hero", "1024_cascade", 100_000, 2048, "1024"),
    ],
)
def test_graph_matches_each_measured_detail_level(
    detail: str, pipeline: str, target_faces: int, texture_size: int, dual_resolution: str,
) -> None:
    info = object_info()
    untouched = copy.deepcopy(info)
    graph = _workflow(detail, info=info)
    assert {node["class_type"] for node in graph.values()} == TRELLIS_CLASSES
    assert info == untouched, "the pure graph builder mutated the recorded /object_info schema"

    load = _node(graph, "Trellis2LoadImageWithTransparency_GGUF")
    preprocess = _node(graph, "Trellis2PreProcessImage_GGUF")
    model = _node(graph, "Trellis2LoadModel_GGUF")
    generate = _node(graph, "Trellis2MeshWithVoxelGenerator_GGUF")
    post = _node(graph, "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF")
    export = _node(graph, "Trellis2ExportMesh_GGUF")

    assert load["image"] == "prop-reference.png"
    assert preprocess["remove_background"] is True and preprocess["padding"] == 0
    assert model["modelname"] == "TRELLIS.2-4B"
    assert model["model_format"] == "GGUF Q8_0"
    assert model["backend"] == "flash_attn"
    assert model["low_vram"] is True and model["keep_models_loaded"] is False
    assert (generate["seed"], generate["pipeline_type"]) == (9137, pipeline)
    assert (generate["sparse_structure_steps"], generate["shape_steps"], generate["texture_steps"]) == (12, 12, 12)
    assert generate["max_num_tokens"] == 49_152
    assert generate["sparse_structure_resolution"] == 32 and generate["max_views"] == 4
    assert generate["use_tiled_decoder"] is True
    assert post["target_face_num"] == target_faces
    assert post["texture_size"] == texture_size
    assert post["dual_contouring_resolution"] == dual_resolution
    assert post["remesh"] is True and post["simplify_method"] == "Cumesh"
    assert post["uv_unwrap_method"] == "Xatlas"
    assert post["remove_floaters"] is True and post["remove_inner_faces"] is True
    assert export["file_format"] == "glb"
    assert export["filename_prefix"] == "props/mesh-1/mesh"


@pytest.mark.parametrize("drift", ["node", "input"])
def test_graph_rejects_unknown_node_or_input_schema(drift: str) -> None:
    info = object_info()
    if drift == "node":
        del info["Trellis2LoadModel_GGUF"]
    else:
        del info["Trellis2MeshWithVoxelGenerator_GGUF"]["input"]["required"]["max_views"]
    with pytest.raises(JobError) as caught:
        _workflow(info=info)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


def _pack_glb(document: dict[str, Any], binary: bytes = b"\0\0\0\0") -> bytes:
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 4)
    binary += b"\0" * ((-len(binary)) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(encoded), b"JSON"), encoded,
        struct.pack("<I4s", len(binary), b"BIN\0"), binary,
    ))


def _synthetic_glb(*, faces: int = 10, include_mesh: bool = True, include_texture: bool = True) -> bytes:
    vertex_count = max(3, faces * 3)
    positions = b"\0" * (vertex_count * 12)
    uvs = b"\0" * (vertex_count * 8)
    indices = b"".join(struct.pack("<I", i % vertex_count) for i in range(faces * 3))
    texture = _PNG_1X1 if include_texture else b""
    binary = positions + uvs + indices + texture
    document: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(uvs)},
            {"buffer": 0, "byteOffset": len(positions) + len(uvs), "byteLength": len(indices)},
            {"buffer": 0, "byteOffset": len(positions) + len(uvs) + len(indices),
             "byteLength": len(texture)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": vertex_count, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": vertex_count, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": faces * 3, "type": "SCALAR"},
        ],
        "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0,
        }]}]
        if include_mesh else [],
        "images": [{"bufferView": 3, "mimeType": "image/png"}] if include_texture else [],
        "textures": [{"source": 0}, {"source": 0}] if include_texture else [],
        "materials": [{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1},
        }}]
        if include_texture else [{}],
    }
    return _pack_glb(document, binary)


def _rewrite_json(blob: bytes, edit) -> bytes:
    json_len = struct.unpack("<I", blob[12:16])[0]
    document = json.loads(blob[20:20 + json_len].decode("utf-8").rstrip(" \0\r\n\t"))
    edit(document)
    binary_header = 20 + json_len
    binary_len = struct.unpack("<I", blob[binary_header:binary_header + 4])[0]
    binary = blob[binary_header + 8:binary_header + 8 + binary_len]
    return _pack_glb(document, binary)


def test_trellis_glb_reader_accepts_a_small_textured_glb_with_target_faces(tmp_path: Path) -> None:
    # The reader is shared from the glTF module; the contract does not name its symbol.
    from orchestrator.adapters.assets.gltf import inspect_glb

    path = tmp_path / "mesh.glb"
    path.write_bytes(_synthetic_glb(faces=10))
    facts = inspect_glb(path, require_mesh_texture=True, target_face_num=10)
    assert facts.face_count == 10
    assert facts.mesh_count >= 1 and facts.image_count >= 1


@pytest.mark.parametrize(
    ("blob", "target", "message"),
    [
        (struct.pack("<4sII", b"nope", 2, 20) + b"\0" * 8, 10, "magic"),
        (_synthetic_glb(include_mesh=False), 10, "mesh"),
        (_synthetic_glb(include_texture=False), 10, "texture"),
        (_synthetic_glb(faces=8), 10, "face"),
        (_synthetic_glb(faces=12), 10, "face"),
    ],
)
def test_trellis_glb_reader_rejects_bad_magic_missing_resources_and_face_drift(
    tmp_path: Path, blob: bytes, target: int, message: str,
) -> None:
    from orchestrator.adapters.assets.gltf import inspect_glb

    path = tmp_path / "invalid.glb"
    path.write_bytes(blob)
    with pytest.raises(Exception, match=message) as caught:
        inspect_glb(path, require_mesh_texture=True, target_face_num=target)
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))


@pytest.mark.parametrize(
    "mutation",
    ["declared_size", "external_image", "external_buffer", "too_many_images", "too_many_buffers"],
)
def test_shared_glb_validator_enforces_structural_bounds_and_self_containment(
    tmp_path: Path, mutation: str,
) -> None:
    # The shared validator is exposed as inspect_glb(Path); its module path is open.
    from orchestrator.adapters.assets.gltf import inspect_glb

    blob = _synthetic_glb()
    if mutation == "declared_size":
        blob = blob[:8] + struct.pack("<I", len(blob) + 4) + blob[12:]
    elif mutation == "external_image":
        blob = _rewrite_json(blob, lambda doc: doc["images"].__setitem__(0, {"uri": "file:///outside.png"}))
    elif mutation == "external_buffer":
        blob = _rewrite_json(blob, lambda doc: doc["buffers"][0].update(uri="../../outside.bin"))
    elif mutation == "too_many_images":
        blob = _rewrite_json(blob, lambda doc: doc["images"].extend(doc["images"] * 64))
    else:
        blob = _rewrite_json(blob, lambda doc: doc["buffers"].extend(doc["buffers"] * 64))
    path = tmp_path / "bad.glb"
    path.write_bytes(blob)
    _expect_rejection(inspect_glb, path, require_mesh_texture=False)


def test_glb_size_cap_is_checked_without_allocating_a_256_mib_fixture(tmp_path: Path) -> None:
    from orchestrator.adapters.assets.gltf import inspect_glb

    path = tmp_path / "oversized.glb"
    with path.open("wb") as stream:
        stream.truncate(256 * 1024 * 1024 + 1)
    _expect_rejection(inspect_glb, path, require_mesh_texture=False)


@pytest.mark.parametrize("fault", ["changed", "missing", "extra_file", "extra_directory"])
def test_custom_node_copy_must_match_the_exact_per_file_manifest(tmp_path: Path, fault: str) -> None:
    # A1.2: a per-file content lock replaces Git HEAD as the integrity check.
    adapter = _bare_trellis_adapter(tmp_path)
    node_names, _hashes = _node_fixture(adapter)
    job = _job()

    if fault == "changed":
        (adapter.node_source_root / "ComfyUI-Trellis2-GGUF" / "nodes.py").write_bytes(b"modified")
    elif fault == "missing":
        (adapter.node_source_root / "ComfyUI-GGUF" / "nodes.py").unlink()
    elif fault == "extra_file":
        (adapter.node_source_root / "ComfyUI-GGUF" / "unlocked.py").write_bytes(b"extra file")
    else:
        extra = adapter.node_source_root / "ComfyUI-Unapproved"
        extra.mkdir()
        (extra / "nodes.py").write_bytes(b"unapproved node")
        files, _size, _heads = adapter._verify_custom_nodes(job)
        # Source installs may contain other custom nodes; only the locked three are
        # returned for the per-run custom_nodes copy, so the extra node cannot launch.
        assert set(files) == set(node_names)
        return
    with pytest.raises(JobError) as caught:
        adapter._verify_custom_nodes(job)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


def test_non_runtime_node_files_are_neither_locked_nor_staged(tmp_path: Path) -> None:
    # A2.7: version-control data, bytecode caches and install-time wheels are never loaded
    # by ComfyUI, so they are outside the lock; an unlocked runtime file still refuses.
    adapter = _bare_trellis_adapter(tmp_path)
    node_names, _hashes = _node_fixture(adapter)
    node = adapter.node_source_root / "ComfyUI-Trellis2"
    for relative in (".git/objects/pack/pack-1.pack", "wheels/Windows/natten.whl",
                     "example_workflows/Gen Mesh Only with Trellis2 DCx.json",
                     "__pycache__/nodes.cpython-311.pyc", "sub/__pycache__/x.cpython-311.pyc",
                     "stray.pyc"):
        (node / relative).parent.mkdir(parents=True, exist_ok=True)
        (node / relative).write_bytes(b"not runtime")

    files, size, _heads = adapter._verify_custom_nodes(_job())

    assert set(files) == set(node_names)
    assert [pinned.relative for pinned in files["ComfyUI-Trellis2"]] == ["nodes.py"]
    assert size == sum(pinned.bytes for staged in files.values() for pinned in staged)

    (node / "sub" / "loader.py").write_bytes(b"unlocked runtime code")
    with pytest.raises(JobError) as caught:
        adapter._verify_custom_nodes(_job())
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


def test_exact_custom_node_copy_is_accepted_and_runtime_cleanup_preserves_install_files(tmp_path: Path) -> None:
    # A1.2/A1.3: verified nodes are copied into the run; BRIA staging and cleanup are local.
    from orchestrator.platform.containment import ProjectRoot

    adapter = _bare_trellis_adapter(tmp_path)
    node_names, _hashes = _node_fixture(adapter)
    files, _size, _heads = adapter._verify_custom_nodes(_job())
    assert set(files) == set(node_names)
    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)
    adapter._runtime_rel = "runtime/trellis-test"
    adapter.root.make_dir(adapter._runtime_rel)
    runtime = adapter.root.resolve(adapter._runtime_rel)
    adapter.root.write_bytes(f"{adapter._runtime_rel}/staged.txt", b"runtime copy")
    install_bria = tmp_path / "trellis-install" / "cache" / "onnx" / "bria-rmbg.onnx"
    install_bria.parent.mkdir(parents=True)
    install_bria.write_bytes(b"install-owned bytes")
    adapter._remove_runtime()
    assert not runtime.exists()
    assert install_bria.read_bytes() == b"install-owned bytes"


def test_each_trellis_model_pin_rejects_a_mismatched_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pin verification runs before runtime preparation and before the owned worker launches.
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner

    adapter = _bare_trellis_adapter(tmp_path)
    install_root = tmp_path / "trellis-install"
    model_root = install_root / "ComfyUI" / "models" / "Trellis2"
    model_root.mkdir(parents=True)
    adapter.profile = SimpleNamespace(root=install_root)
    bria_path = tmp_path / "bria-rmbg.onnx"
    adapter.settings = SimpleNamespace(trellis=SimpleNamespace(rembg_model_path=bria_path))

    def pin(relative: str, content: bytes) -> SimpleNamespace:
        return SimpleNamespace(
            path=relative,
            bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            source="test fixture",
        )

    weight_relative, config_relative = "shape/test.gguf", "pipeline.json"
    dino_relative = "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"
    weight_bytes, config_bytes = b"weight-pin", b"pipeline-pin"
    dino_bytes, bria_bytes = b"dino-pin", b"bria-pin"
    monkeypatch.setattr(trellis_runner, "TRELLIS_WEIGHT_PINS", {weight_relative: pin(weight_relative, weight_bytes)})
    monkeypatch.setattr(trellis_runner, "TRELLIS_CONFIG_PINS", {config_relative: pin(config_relative, config_bytes)})
    monkeypatch.setattr(trellis_runner, "TRELLIS_DINO_PIN", pin(dino_relative, dino_bytes))
    monkeypatch.setattr(trellis_runner, "TRELLIS_BRIA_PIN", pin("bria-rmbg.onnx", bria_bytes))

    for mismatch in ("weight", "config", "dino", "bria"):
        weight_path = model_root / weight_relative
        config_path = model_root / config_relative
        dino_path = model_root / dino_relative
        weight_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        dino_path.parent.mkdir(parents=True, exist_ok=True)
        weight_path.write_bytes(weight_bytes)
        config_path.write_bytes(config_bytes)
        dino_path.write_bytes(dino_bytes)
        bria_path.write_bytes(bria_bytes)
        selected = {
            "weight": weight_path,
            "config": config_path,
            "dino": dino_path,
            "bria": bria_path,
        }[mismatch]
        selected.write_bytes(b"X" * selected.stat().st_size)
        with pytest.raises(JobError) as caught:
            adapter._verify_model_pins(_job())
        assert caught.value.kind is JobErrorKind.CORRUPT_ARTIFACT


def test_prepare_runtime_links_only_pinned_files_from_junctioned_model_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner
    from orchestrator.platform.containment import ProjectRoot

    adapter = _bare_trellis_adapter(tmp_path)
    install_root = tmp_path / "trellis-install"
    model_root = install_root / "ComfyUI" / "models" / "Trellis2"
    model_root.mkdir(parents=True)
    external_models = tmp_path / "trellis2-gguf" / "shape"
    external_models.mkdir(parents=True)
    junction = model_root / "shape"
    _create_directory_junction(junction, external_models)

    def pin(relative: str, content: bytes) -> SimpleNamespace:
        return SimpleNamespace(
            path=relative,
            bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            source="test fixture",
        )

    weight_relative, config_relative = "shape/test.gguf", "shape/test.json"
    dino_relative = "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"
    weight_bytes, config_bytes, dino_bytes, bria_bytes = (
        b"weight-pin", b"config-pin", b"dino-pin", b"bria-pin",
    )
    weight_path = external_models / "test.gguf"
    config_path = external_models / "test.json"
    unpinned_path = external_models / "unlisted.gguf"
    weight_path.write_bytes(weight_bytes)
    config_path.write_bytes(config_bytes)
    unpinned_path.write_bytes(b"must not appear in runtime")
    dino_path = model_root / dino_relative
    dino_path.parent.mkdir(parents=True)
    dino_path.write_bytes(dino_bytes)
    pipeline_path = model_root / "pipeline.json"
    pipeline_path.write_bytes(b"pipeline-config")
    bria_path = tmp_path / "bria-rmbg.onnx"
    bria_path.write_bytes(bria_bytes)

    monkeypatch.setattr(trellis_runner, "TRELLIS_WEIGHT_PINS", {weight_relative: pin(weight_relative, weight_bytes)})
    monkeypatch.setattr(trellis_runner, "TRELLIS_CONFIG_PINS", {
        config_relative: pin(config_relative, config_bytes),
        "pipeline.json": pin("pipeline.json", b"pipeline-config"),
    })
    monkeypatch.setattr(trellis_runner, "TRELLIS_DINO_PIN", pin(dino_relative, dino_bytes))
    monkeypatch.setattr(trellis_runner, "TRELLIS_BRIA_PIN", pin("bria-rmbg.onnx", bria_bytes))
    adapter.profile = SimpleNamespace(root=install_root)
    adapter.settings = SimpleNamespace(trellis=SimpleNamespace(rembg_model_path=bria_path))
    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)

    verified_pins, _manifest = adapter._verify_model_pins(_job())
    adapter._prepare_runtime({}, verified_pins, "props/meshes/run-1", _job())

    runtime_models = project_path / adapter._runtime_rel / "models" / "Trellis2"
    assert runtime_models.is_dir()
    assert not runtime_models.is_symlink()
    for relative, expected_target in (
        (weight_relative, weight_path),
        (config_relative, config_path),
        (dino_relative, dino_path),
        ("pipeline.json", pipeline_path),
    ):
        linked = runtime_models / relative
        assert linked.is_file()
        assert os.path.samefile(linked, expected_target.resolve(strict=True))
    assert not (runtime_models / "shape" / unpinned_path.name).exists()


def test_trellis_tampered_pinned_target_refuses_before_owned_worker_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner
    from orchestrator.platform.containment import ProjectRoot

    adapter = _bare_trellis_adapter(tmp_path)
    adapter._run_lock = threading.Lock()
    adapter._epoch = 0
    install_root = tmp_path / "trellis-install"
    model_root = install_root / "ComfyUI" / "models" / "Trellis2"
    model_root.mkdir(parents=True)
    weight_relative, dino_relative = (
        "shape/test.gguf",
        "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors",
    )
    weight_bytes, dino_bytes, bria_bytes = b"expected-weight", b"expected-dino", b"expected-bria"

    def pin(relative: str, content: bytes) -> SimpleNamespace:
        return SimpleNamespace(
            path=relative,
            bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            source="test fixture",
        )

    weight_path = model_root / weight_relative
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"tampered-weight")
    dino_path = model_root / dino_relative
    dino_path.parent.mkdir(parents=True)
    dino_path.write_bytes(dino_bytes)
    bria_path = tmp_path / "bria-rmbg.onnx"
    bria_path.write_bytes(bria_bytes)
    monkeypatch.setattr(trellis_runner, "TRELLIS_WEIGHT_PINS", {weight_relative: pin(weight_relative, weight_bytes)})
    monkeypatch.setattr(trellis_runner, "TRELLIS_CONFIG_PINS", {})
    monkeypatch.setattr(trellis_runner, "TRELLIS_DINO_PIN", pin(dino_relative, dino_bytes))
    monkeypatch.setattr(trellis_runner, "TRELLIS_BRIA_PIN", pin("bria-rmbg.onnx", bria_bytes))

    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)
    adapter.profile = SimpleNamespace(root=install_root)
    adapter.settings = SimpleNamespace(
        trellis=SimpleNamespace(execution_timeout_seconds=60, rembg_model_path=bria_path),
    )

    class LaunchProbe:
        child_pid = None

        def __init__(self) -> None:
            self.launch_attempts: list[str] = []

        def activate(self, *_args, **_kwargs) -> None:
            self.launch_attempts.append("activate")

        def deactivate(self, _epoch: int) -> bool:
            return True

    control = LaunchProbe()
    adapter._control = control
    queue = SimpleNamespace(root=adapter.root, lease=SimpleNamespace(worker=control))
    request = trellis_runner.TrellisMeshRequest(
        run_id="run-1",
        reference_asset_id="reference-1",
        reference_path="props/references/reference-1/image.png",
        reference_sha256="0" * 64,
        detail="standard",
        seed=7,
    )

    with pytest.raises(JobError) as caught:
        adapter.invoke(request, _job(), queue=queue)
    assert caught.value.kind is JobErrorKind.CORRUPT_ARTIFACT
    assert control.launch_attempts == []


def test_reference_is_staged_before_object_info_lists_image_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Found live: ComfyUI lists an image input's choices from its input directory when it
    # serves /object_info, so fetching the schema before copying the reference made the
    # graph validator refuse the reference's own file name.
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner
    from orchestrator.platform.containment import ProjectRoot

    adapter = _bare_trellis_adapter(tmp_path)
    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)
    adapter.settings = SimpleNamespace(trellis=SimpleNamespace(execution_timeout_seconds=60))
    adapter._run_lock = threading.Lock()
    adapter._epoch = 0
    events: list[str] = []

    class Control:
        child_pid = None

        def activate(self, *_args, **_kwargs) -> None:
            pass

        def begin_callback(self, *_args) -> None:
            pass

        def ensure_ready(self, *_args, **_kwargs) -> dict:
            return {"system": {"comfyui_version": trellis_runner.COMFYUI_VERSION}}

        def deactivate(self, _epoch: int) -> bool:
            return True

    class Stop(Exception):
        pass

    class Transport:
        def request(self, method: str, path: str, **_kwargs: Any) -> dict:
            events.append(f"{method} {path}")
            raise Stop

    control = Control()
    adapter._control = control
    adapter.transport = Transport()
    monkeypatch.setattr(adapter, "_verify_model_pins", lambda job: ({}, {}))
    monkeypatch.setattr(adapter, "_verify_custom_nodes", lambda job: ({}, 0, {}))
    monkeypatch.setattr(adapter, "_prepare_runtime", lambda *args: None)
    monkeypatch.setattr(adapter, "_remove_runtime", lambda: None)
    monkeypatch.setattr(adapter, "_copy_reference_input",
                        lambda request, job: events.append("copy reference") or "reference.png")
    queue = SimpleNamespace(root=adapter.root, lease=SimpleNamespace(worker=control, _owned=True,
                                                                    _record={"token": "t"}))
    request = trellis_runner.TrellisMeshRequest(
        run_id="run-1", reference_asset_id="reference-1",
        reference_path="props/references/reference-1/image.png",
        reference_sha256="0" * 64, detail="standard", seed=7,
    )

    with pytest.raises(Stop):
        adapter.invoke(request, _job(), queue=queue)
    assert events == ["copy reference", "GET /object_info"]


def test_exited_parent_with_live_descendant_retains_runtime_and_gpu_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import orchestrator.adapters.comfyui.runtime as runtime_module
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner
    from orchestrator.adapters.comfyui.runtime import OwnedComfyWorker
    from orchestrator.platform.containment import ProjectRoot

    class ExitedChild:
        pid = 12345

        def poll(self) -> int:
            return 17

    child = ExitedChild()
    descendant = object()
    control = object.__new__(OwnedComfyWorker)
    control._lock = threading.RLock()
    control._child = child
    control._known_descendants = [descendant]
    control._identity = None
    control._closed = False
    control._attempt_thread = None
    control._attempt_stop = None
    control._callback_thread = None
    control._callback_epoch = None
    control._callback_token = None
    control._epoch = None
    control._accepting = False
    control._lease_provider = None
    control._blocked_tokens = set()
    control._interrupt_active = None
    control._log_stream = None
    control._unsafe_stop = False
    control._endpoint_verified = False
    control.runtime_process_state = None
    assert control.child_pid is None
    assert control.has_unconfirmed_process_tree is True

    adapter = _bare_trellis_adapter(tmp_path)
    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)
    adapter.settings = SimpleNamespace(trellis=SimpleNamespace(execution_timeout_seconds=60))
    adapter._run_lock = threading.Lock()
    adapter._epoch = 0
    runtime = adapter.root.resolve(adapter._runtime_rel)
    removed: list[str] = []
    kill_calls: list[tuple[object, list[object]]] = []
    monkeypatch.setattr(
        runtime_module,
        "kill_process_tree",
        lambda target, *, known_descendants: kill_calls.append((target, list(known_descendants))) or False,
    )
    monkeypatch.setattr(adapter, "_verify_model_pins", lambda _job: ({}, {}))
    monkeypatch.setattr(adapter, "_verify_custom_nodes", lambda _job: ({}, 0, {}))

    def prepare(*_args) -> None:
        adapter.root.make_dir(adapter._runtime_rel)

    monkeypatch.setattr(adapter, "_prepare_runtime", prepare)
    monkeypatch.setattr(adapter, "_remove_runtime", lambda: removed.append("removed"))
    monkeypatch.setattr(adapter, "_copy_reference_input", lambda *_args: "reference.png")
    control.ensure_ready = lambda *_args, **_kwargs: {
        "system": {"comfyui_version": trellis_runner.COMFYUI_VERSION},
    }
    adapter._control = control

    class Stop(Exception):
        pass

    class Transport:
        def request(self, *_args, **_kwargs):
            raise Stop

    adapter.transport = Transport()
    queue = SimpleNamespace(
        root=adapter.root,
        lease=SimpleNamespace(worker=control, _owned=True, _record={"token": "t"}),
    )
    request = trellis_runner.TrellisMeshRequest(
        run_id="run-1", reference_asset_id="reference-1",
        reference_path="props/references/reference-1/image.png",
        reference_sha256="0" * 64, detail="standard", seed=7,
    )

    with pytest.raises(JobError, match="shutdown was not confirmed; GPU lease retained"):
        adapter.invoke(request, _job(), queue=queue)
    assert kill_calls == [(child, [descendant])]
    assert removed == []
    assert runtime.is_dir()


def test_runtime_removal_failure_releases_trellis_run_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner
    from orchestrator.platform.containment import ProjectRoot

    adapter = _bare_trellis_adapter(tmp_path)
    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)
    adapter.settings = SimpleNamespace(trellis=SimpleNamespace(execution_timeout_seconds=60))
    adapter._run_lock = threading.Lock()
    adapter._epoch = 0
    removals = 0

    class Control:
        child_pid = None
        has_unconfirmed_process_tree = False

        def activate(self, *_args, **_kwargs) -> None:
            pass

        def begin_callback(self, *_args, **_kwargs) -> None:
            pass

        def ensure_ready(self, *_args, **_kwargs) -> dict:
            return {"system": {"comfyui_version": trellis_runner.COMFYUI_VERSION}}

        def deactivate(self, _epoch: int) -> bool:
            return True

    class Stop(Exception):
        pass

    class Transport:
        def request(self, *_args, **_kwargs):
            raise Stop

    control = Control()
    adapter._control = control
    adapter.transport = Transport()
    monkeypatch.setattr(adapter, "_verify_model_pins", lambda _job: ({}, {}))
    monkeypatch.setattr(adapter, "_verify_custom_nodes", lambda _job: ({}, 0, {}))
    monkeypatch.setattr(adapter, "_prepare_runtime", lambda *_args: None)
    monkeypatch.setattr(adapter, "_copy_reference_input", lambda *_args: "reference.png")

    def remove_runtime() -> None:
        nonlocal removals
        removals += 1
        if removals == 1:
            raise PermissionError(5, "runtime still locked")

    monkeypatch.setattr(adapter, "_remove_runtime", remove_runtime)
    queue = SimpleNamespace(
        root=adapter.root,
        lease=SimpleNamespace(worker=control, _owned=True, _record={"token": "t"}),
    )
    request = trellis_runner.TrellisMeshRequest(
        run_id="run-1", reference_asset_id="reference-1",
        reference_path="props/references/reference-1/image.png",
        reference_sha256="0" * 64, detail="standard", seed=7,
    )

    with pytest.raises(JobError, match="runtime removal failed"):
        adapter.invoke(request, _job(), queue=queue)
    assert adapter._run_lock.locked() is False
    with pytest.raises(Stop):
        adapter.invoke(request, _job(), queue=queue)
    assert removals == 2


@pytest.mark.parametrize(("locked_for", "removed"), [(2, True), (None, False)])
def test_runtime_removal_waits_out_a_brief_windows_file_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked_for: int | None, removed: bool,
) -> None:
    # Found live: the exited worker's Triton .pyd was still locked when cleanup ran, and the
    # PermissionError failed a mesh that had already been generated and validated.
    import orchestrator.adapters.comfyui.trellis_runner as trellis_runner
    from orchestrator.platform.containment import ProjectRoot

    adapter = _bare_trellis_adapter(tmp_path)
    project_path = tmp_path / "project"
    project_path.mkdir()
    adapter.root = ProjectRoot(project_path)
    runtime = project_path / adapter._runtime_rel
    (runtime / "cache" / "triton").mkdir(parents=True)
    (runtime / "cache" / "triton" / "launcher.pyd").write_bytes(b"pyd")
    calls: list[int] = []
    real_remove = trellis_runner.remove_contained_tree

    def remove(root, relative: str) -> None:
        calls.append(1)
        if locked_for is None or len(calls) <= locked_for:
            raise PermissionError(5, "Access is denied")
        real_remove(root, relative)

    clock = [0.0]
    monkeypatch.setattr(trellis_runner, "remove_contained_tree", remove)
    monkeypatch.setattr(trellis_runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(trellis_runner.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    if removed:
        adapter._remove_runtime()
        assert not runtime.exists()
        assert len(calls) == locked_for + 1
    else:
        with pytest.raises(PermissionError):
            adapter._remove_runtime()
        assert runtime.exists()
        assert clock[0] >= trellis_runner.RUNTIME_REMOVAL_RETRY_SECONDS


@pytest.mark.parametrize(
    "outputs",
    [[], ["outside.glb"], ["mesh.glb", "other.glb"], ["notes.txt"]],
)
def test_trellis_requires_exactly_one_contained_glb_output(
    tmp_path: Path, outputs: list[str],
) -> None:
    # ASSUMPTION: resolve_single_glb_output(output_dir, candidate_paths) enforces containment.
    from orchestrator.adapters.comfyui.trellis_runner import resolve_single_glb_output

    output_dir = tmp_path / "runtime" / "output"
    output_dir.mkdir(parents=True)
    (tmp_path / "outside.glb").write_bytes(b"outside candidate")
    for relative in ("mesh.glb", "other.glb", "notes.txt"):
        (output_dir / relative).write_bytes(b"candidate")
    candidates = [
        (tmp_path / relative) if relative == "outside.glb" else output_dir / relative
        for relative in outputs
    ]
    _expect_rejection(resolve_single_glb_output, output_dir, candidates)


def test_trellis_accepts_one_glb_inside_its_owned_output_directory(tmp_path: Path) -> None:
    # ASSUMPTION: resolve_single_glb_output(output_dir, candidate_paths) returns a Path.
    from orchestrator.adapters.comfyui.trellis_runner import resolve_single_glb_output

    output_dir = tmp_path / "runtime" / "output"
    output_dir.mkdir(parents=True)
    mesh = output_dir / "mesh.glb"
    mesh.write_bytes(_synthetic_glb())
    assert resolve_single_glb_output(output_dir, [mesh]) == mesh


def test_shared_glb_validator_enforces_trellis_mesh_texture_and_face_checks(tmp_path: Path) -> None:
    from orchestrator.adapters.assets.gltf import inspect_glb

    bad_cases = (
        (_synthetic_glb(include_mesh=False), 10),
        (_synthetic_glb(include_texture=False), 10),
        (_synthetic_glb(faces=8), 10),
        (_synthetic_glb(faces=12), 10),
    )
    for index, (blob, target_faces) in enumerate(bad_cases):
        path = tmp_path / f"bad-trellis-{index}.glb"
        path.write_bytes(blob)
        _expect_rejection(
            inspect_glb, path, require_mesh_texture=True, target_face_num=target_faces,
        )


def test_project_prop_kinds_use_gpu_queue_and_one_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A1.1/A1.10: a fake JobQueue observes the limit set by JobRunner for project jobs.
    from orchestrator.domain.entities import Job
    from orchestrator.platform.containment import ProjectRoot
    from orchestrator.platform.settings import Settings
    from orchestrator.service.runner import (
        AdapterKind, AdapterRegistry, AdapterRequest, AdapterResult, JobRunner, _GPU_KINDS,
    )
    from orchestrator.store.json_store import ProjectStore

    kind_names = ("PROP_REFERENCE", "PROP_MESH", "PROP_TURNTABLE", "SURFACE_MAPS")
    kinds = [getattr(AdapterKind, name) for name in kind_names]
    assert set(kinds) <= _GPU_KINDS
    shot_request = AdapterRequest(
        kind=AdapterKind.RENDER, payload={}, record_id="shot-1", record_version=1,
        episode_id="episode-1",
    )
    assert shot_request.binding == "shot"

    class CapturingQueue:
        def __init__(self) -> None:
            self.attempt_limit = 7
            self.observed_limits: list[int | None] = []

        def run(self, job, invoke, *, cancel_check=None, on_success=None,
                on_started=None, yield_if_priority=None, on_priority_yield=None,
                journal_terminal=True):
            self.observed_limits.append(self.attempt_limit)
            return invoke(job)

    class Adapter:
        def invoke(self, request, job, *, queue):
            return AdapterResult("unused-project-artifact", value={"ok": True})

        def close(self) -> None:
            pass

    project_path = tmp_path / "project"
    project_path.mkdir()
    root = ProjectRoot(project_path)
    store = ProjectStore(root)
    settings = Settings.model_validate({"project_root": root.path})
    queue = CapturingQueue()
    for index, kind in enumerate(kinds):
        adapter = Adapter()
        runner = JobRunner(
            lambda _project_id: store, settings,
            queue_for=lambda _project_id: queue,
            adapters=AdapterRegistry({kind: adapter}),
        )
        request = AdapterRequest(
            kind=kind, payload={}, record_id=f"target-{index}", record_version=0,
            binding="project",
        )
        job = Job(
            job_id=f"job-{index}", type=kind.value, state="queued", run_id=f"run-{index}",
            target_id=request.record_id,
        )
        # Avoid persistence: this test isolates only the queue configuration and binding path.
        monkeypatch.setattr(JobRunner, "_record_result", lambda *_args: None)
        try:
            runner._execute_job("p1", request, job, ("p1", job.job_id))
        finally:
            runner.close()
        assert queue.observed_limits[-1] == 1
        assert queue.attempt_limit == 7, "the previous queue policy must be restored after the run"
        assert job.shot_id is None and job.episode_id is None and job.target_id == request.record_id
