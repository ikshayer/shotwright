"""Pinned, object_info-validated graph construction for TRELLIS.2 props."""

from __future__ import annotations

import ntpath
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from orchestrator.platform.errors import JobError, JobErrorKind


class TrellisWorkflowRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    detail: Literal["clutter", "standard", "hero"] = "standard"
    seed: StrictInt = Field(default=70707, ge=0, le=2**31 - 1)


_DETAILS: dict[str, tuple[str, int, int, str]] = {
    "clutter": ("512", 10_000, 512, "512"),
    "standard": ("1024_cascade", 25_000, 1024, "1024"),
    "hero": ("1024_cascade", 100_000, 2048, "1024"),
}

_NODE_IDS = {
    "image": "6",
    "preprocess": "44",
    "model": "39",
    "generator": "41",
    "postprocess": "43",
    "export": "19",
}

_CLASS_TYPES = {
    "image": "Trellis2LoadImageWithTransparency_GGUF",
    "preprocess": "Trellis2PreProcessImage_GGUF",
    "model": "Trellis2LoadModel_GGUF",
    "generator": "Trellis2MeshWithVoxelGenerator_GGUF",
    "postprocess": "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF",
    "export": "Trellis2ExportMesh_GGUF",
}

_EXPECTED_REQUIRED = {
    "image": {"image"},
    "preprocess": {"image", "padding", "remove_background"},
    "model": {"modelname", "model_format", "backend", "device", "low_vram", "keep_models_loaded"},
    "generator": {
        "pipeline", "image", "seed", "pipeline_type", "sparse_structure_steps", "shape_steps",
        "texture_steps", "max_num_tokens", "sparse_structure_resolution", "max_views",
        "generate_texture_slat", "use_tiled_decoder",
    },
    "postprocess": {
        "mesh", "mesh_cluster_threshold_cone_half_angle_rad", "mesh_cluster_refine_iterations",
        "mesh_cluster_global_iterations", "mesh_cluster_smooth_strength", "texture_size", "remesh",
        "remesh_band", "remesh_project", "target_face_num", "simplify_method", "fill_holes",
        "texture_alpha_mode", "dual_contouring_resolution", "double_side_material", "remove_floaters",
        "bake_on_vertices", "use_custom_normals", "uv_unwrap_method", "bvh", "remove_inner_faces",
    },
    "export": {"trimesh", "filename_prefix", "file_format"},
}


def build_trellis_workflow(
    request: TrellisWorkflowRequest,
    object_info: dict,
    *,
    input_name: str,
    output_prefix: str,
) -> dict[str, dict]:
    """Build the measured single-view pipeline and reject schema drift before submit."""
    request = TrellisWorkflowRequest.model_validate(request.model_dump(mode="python"))
    _safe_basename(input_name, "input_name")
    _safe_relative(output_prefix, "output_prefix")
    pipeline_type, target_faces, texture_size, dual_resolution = _DETAILS[request.detail]
    graph: dict[str, dict] = {
        _NODE_IDS["image"]: {
            "class_type": _CLASS_TYPES["image"], "inputs": {"image": input_name},
        },
        _NODE_IDS["preprocess"]: {
            "class_type": _CLASS_TYPES["preprocess"],
            "inputs": {"image": [_NODE_IDS["image"], 2], "padding": 0,
                       "remove_background": True},
        },
        _NODE_IDS["model"]: {
            "class_type": _CLASS_TYPES["model"],
            "inputs": {"modelname": "TRELLIS.2-4B", "model_format": "GGUF Q8_0",
                       "backend": "flash_attn", "device": "cuda", "low_vram": True,
                       "keep_models_loaded": False},
        },
        _NODE_IDS["generator"]: {
            "class_type": _CLASS_TYPES["generator"],
            "inputs": {
                "pipeline": [_NODE_IDS["model"], 0],
                "image": [_NODE_IDS["preprocess"], 0],
                "seed": request.seed,
                "pipeline_type": pipeline_type,
                "sparse_structure_steps": 12,
                "shape_steps": 12,
                "texture_steps": 12,
                "max_num_tokens": 49_152,
                "sparse_structure_resolution": 32,
                "max_views": 4,
                "generate_texture_slat": True,
                "use_tiled_decoder": True,
            },
        },
        _NODE_IDS["postprocess"]: {
            "class_type": _CLASS_TYPES["postprocess"],
            "inputs": {
                "mesh": [_NODE_IDS["generator"], 0],
                "bvh": [_NODE_IDS["generator"], 1],
                "mesh_cluster_threshold_cone_half_angle_rad": 60.0,
                "mesh_cluster_refine_iterations": 0,
                "mesh_cluster_global_iterations": 1,
                "mesh_cluster_smooth_strength": 1,
                "texture_size": texture_size,
                "remesh": True,
                "remesh_band": 1.0,
                "remesh_project": 0.0,
                "target_face_num": target_faces,
                "simplify_method": "Cumesh",
                "fill_holes": True,
                "texture_alpha_mode": "OPAQUE",
                "dual_contouring_resolution": dual_resolution,
                "double_side_material": False,
                "remove_floaters": True,
                "bake_on_vertices": False,
                "use_custom_normals": False,
                "uv_unwrap_method": "Xatlas",
                "remove_inner_faces": True,
            },
        },
        _NODE_IDS["export"]: {
            "class_type": _CLASS_TYPES["export"],
            "inputs": {
                "trimesh": [_NODE_IDS["postprocess"], 0],
                "filename_prefix": output_prefix,
                "file_format": "glb",
            },
        },
    }
    _validate_graph(graph, object_info)
    return graph


def _validate_graph(graph: dict[str, dict], object_info: dict) -> None:
    if not isinstance(object_info, dict):
        raise _invalid("/object_info must be an object")
    for stage, node_id in _NODE_IDS.items():
        node = graph[node_id]
        class_type = _CLASS_TYPES[stage]
        if node.get("class_type") != class_type:
            raise _invalid(f"graph node {stage} has an unexpected class")
        signature = object_info.get(class_type)
        if not isinstance(signature, dict):
            raise _invalid(f"missing node signature {class_type}")
        schema_inputs = signature.get("input")
        if not isinstance(schema_inputs, dict):
            raise _invalid(f"malformed signature for {class_type}")
        required = schema_inputs.get("required")
        optional = schema_inputs.get("optional", {})
        if not isinstance(required, dict) or not isinstance(optional, dict):
            raise _invalid(f"malformed input signature for {class_type}")
        if set(required) != _EXPECTED_REQUIRED[stage]:
            raise _invalid(
                f"required input schema changed for {class_type}: "
                f"expected {sorted(_EXPECTED_REQUIRED[stage])}, found {sorted(required)}"
            )
        supplied = node["inputs"]
        if set(supplied) != set(required):
            raise _invalid(f"graph inputs do not match required schema for {class_type}")
        for name, value in supplied.items():
            descriptor = required.get(name, optional.get(name))
            _validate_input(class_type, name, value, descriptor)

    for node in graph.values():
        class_type = node["class_type"]
        signature = object_info[class_type]
        declared = {**signature["input"].get("required", {}),
                    **signature["input"].get("optional", {})}
        for name, value in node["inputs"].items():
            if not isinstance(value, list):
                continue
            if (len(value) != 2 or not isinstance(value[0], str) or type(value[1]) is not int):
                raise _invalid(f"malformed link for {class_type}.{name}")
            upstream = graph.get(value[0])
            descriptor = declared.get(name)
            input_type = descriptor[0] if isinstance(descriptor, list) and descriptor else None
            upstream_schema = object_info.get(upstream["class_type"]) if upstream else None
            output_types = upstream_schema.get("output") if isinstance(upstream_schema, dict) else None
            output_index = value[1]
            if (not isinstance(input_type, str) or not isinstance(output_types, list)
                    or output_index < 0 or output_index >= len(output_types)
                    or output_types[output_index] != input_type):
                raise _invalid(f"link type mismatch for {class_type}.{name}")


def _validate_input(class_type: str, name: str, value: object, descriptor: object) -> None:
    if not isinstance(descriptor, list) or not descriptor:
        raise _invalid(f"malformed input descriptor {class_type}.{name}")
    kind = descriptor[0]
    options = descriptor[1] if len(descriptor) > 1 and isinstance(descriptor[1], dict) else {}
    if isinstance(kind, list) or kind == "COMBO":
        choices = kind if isinstance(kind, list) else options.get("options")
        if not isinstance(choices, list) or value not in choices:
            raise _invalid(f"invalid choice for {class_type}.{name}: {value!r}")
        return
    if isinstance(value, bool):
        if kind != "BOOLEAN":
            raise _invalid(f"input {class_type}.{name} must not be boolean")
        return
    if kind == "INT":
        if type(value) is not int:
            raise _invalid(f"input {class_type}.{name} must be an integer")
    elif kind == "FLOAT":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _invalid(f"input {class_type}.{name} must be numeric")
    elif kind == "STRING" and not isinstance(value, str):
        raise _invalid(f"input {class_type}.{name} must be a string")
    if isinstance(value, (int, float)):
        minimum, maximum = options.get("min"), options.get("max")
        if (isinstance(minimum, (int, float)) and value < minimum
                or isinstance(maximum, (int, float)) and value > maximum):
            raise _invalid(f"out-of-range input {class_type}.{name}")


def _safe_basename(value: str, name: str) -> None:
    if (not isinstance(value, str) or not value or value in {".", ".."}
            or "/" in value or "\\" in value or ntpath.basename(value) != value
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", value)):
        raise _invalid(f"{name} must be a safe basename")


def _safe_relative(value: str, name: str) -> None:
    parts = value.split("/") if isinstance(value, str) else []
    if (not value or value.startswith(("/", "\\")) or "\\" in value or ":" in value
            or any(part in {"", ".", ".."} for part in parts)
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts)):
        raise _invalid(f"{name} must be a safe relative POSIX path")


def _invalid(message: str) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message)
