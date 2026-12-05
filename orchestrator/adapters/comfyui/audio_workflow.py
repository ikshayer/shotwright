"""Stable Audio request contract and schema-checked ComfyUI graph builder."""

from __future__ import annotations

import math
import ntpath
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from orchestrator.platform.errors import JobError, JobErrorKind

_OUTPUT_TYPE_FALLBACKS = {
    "CLIPLoader": ["CLIP"],
    "CLIPTextEncode": ["CONDITIONING"],
    "EmptyLatentAudio": ["LATENT"],
    "KSampler": ["LATENT"],
    "VAEDecodeAudio": ["AUDIO"],
}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class StableAudioRequest(_Frozen):
    shot_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    shot_version: StrictInt = Field(ge=1)
    run_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    prompt: str = Field(min_length=1, max_length=1000)
    negative_prompt: str = Field("", max_length=1000)
    seconds: float = Field(gt=0)
    seed: StrictInt = Field(ge=0, le=2**31 - 1)
    steps: StrictInt = Field(8, ge=1, le=50)
    cfg: float = Field(1.0, ge=0, le=10)
    sampler: Literal["lcm"] = "lcm"

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value.strip()

    @field_validator("negative_prompt")
    @classmethod
    def _negative_prompt_trimmed(cls, value: str) -> str:
        return value.strip()

    @field_validator("seconds", "cfg", mode="before")
    @classmethod
    def _finite_numeric(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Stable Audio numeric inputs must be finite numbers")
        return value

    @property
    def asset_id(self) -> str:
        return f"stable-audio-{self.run_id}"


def build_audio_workflow(
    request: StableAudioRequest,
    object_info: dict,
    *,
    output_prefix: str,
    checkpoint_name: str = "stable_audio_3_medium.safetensors",
    text_encoder_name: str = "t5gemma_b_b_ul2.safetensors",
) -> dict[str, dict]:
    request = StableAudioRequest.model_validate(request.model_dump(mode="python"))
    if not isinstance(object_info, dict):
        raise _invalid("/object_info must be an object")
    _safe_prefix(output_prefix)
    _safe_model_name(checkpoint_name)
    _safe_model_name(text_encoder_name)
    graph: dict[str, dict] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {
            "ckpt_name": checkpoint_name,
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": text_encoder_name,
            "type": "stable_audio",
        }},
        "3": {"class_type": "CLIPTextEncode", "inputs": {
            "text": request.prompt,
            "clip": ["2", 0],
        }},
        "4": {"class_type": "CLIPTextEncode", "inputs": {
            "text": request.negative_prompt,
            "clip": ["2", 0],
        }},
        "5": {"class_type": "EmptyLatentAudio", "inputs": {
            "seconds": request.seconds,
            "batch_size": 1,
        }},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0],
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["5", 0],
            "seed": request.seed,
            "steps": request.steps,
            "cfg": request.cfg,
            "sampler_name": request.sampler,
            "scheduler": "simple",
            "denoise": 1.0,
        }},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {
            "samples": ["6", 0],
            "vae": ["1", 2],
        }},
        "8": {"class_type": "SaveAudio", "inputs": {
            "audio": ["7", 0],
            "filename_prefix": output_prefix,
        }},
    }
    maximum = _maximum_seconds(object_info)
    if maximum is not None and request.seconds > maximum:
        raise _invalid(f"seconds exceeds EmptyLatentAudio.seconds maximum {maximum:g}")
    for node in graph.values():
        _validate_node(node["class_type"], node["inputs"], object_info)
    _validate_links(graph, object_info)
    return graph


def maximum_audio_seconds(object_info: dict) -> float:
    """Return the runtime schema's maximum duration or fail closed on changed schema."""
    maximum = _maximum_seconds(object_info)
    if maximum is None:
        raise _invalid("EmptyLatentAudio.seconds does not declare a finite maximum")
    return maximum


def _maximum_seconds(object_info: dict) -> float | None:
    schema = object_info.get("EmptyLatentAudio") if isinstance(object_info, dict) else None
    inputs = schema.get("input") if isinstance(schema, dict) else None
    required = inputs.get("required") if isinstance(inputs, dict) else None
    descriptor = required.get("seconds") if isinstance(required, dict) else None
    options = descriptor[1] if isinstance(descriptor, list) and len(descriptor) > 1 else None
    maximum = options.get("max") if isinstance(options, dict) else None
    if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not math.isfinite(maximum):
        return None
    return float(maximum)


def _validate_node(class_type: str, supplied: dict, object_info: dict) -> None:
    schema = object_info.get(class_type)
    if not isinstance(schema, dict):
        raise _invalid(f"missing node signature {class_type}")
    inputs = schema.get("input")
    if not isinstance(inputs, dict):
        raise _invalid(f"malformed signature for {class_type}")
    required = inputs.get("required", {})
    optional = inputs.get("optional", {})
    if not isinstance(required, dict) or not isinstance(optional, dict):
        raise _invalid(f"malformed input signature for {class_type}")
    unknown = set(supplied) - (set(required) | set(optional))
    if unknown:
        raise _invalid(f"unknown inputs for {class_type}: {sorted(unknown)}")
    for name, descriptor in required.items():
        if name not in supplied:
            if (not isinstance(descriptor, list) or len(descriptor) < 2
                    or not isinstance(descriptor[1], dict) or "default" not in descriptor[1]):
                raise _invalid(f"required input {class_type}.{name} has no explicit default")
            supplied[name] = descriptor[1]["default"]
        _validate_input(class_type, name, supplied[name], descriptor)
    for name, value in supplied.items():
        if name in optional:
            _validate_input(class_type, name, value, optional[name])


def _validate_input(class_type: str, name: str, value: object, descriptor: object) -> None:
    if not isinstance(descriptor, list) or not descriptor:
        raise _invalid(f"malformed input descriptor {class_type}.{name}")
    kind = descriptor[0]
    options = descriptor[1] if len(descriptor) > 1 and isinstance(descriptor[1], dict) else {}
    if isinstance(kind, list) or kind == "COMBO":
        choices = kind if isinstance(kind, list) else options.get("options")
        if (not isinstance(choices, list)
                or not all(isinstance(item, (str, int)) and not isinstance(item, bool) for item in choices)):
            raise _invalid(f"malformed combo options for {class_type}.{name}")
        if not choices:
            if name in {"ckpt_name", "clip_name"}:
                raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT, f"ComfyUI has no model choices for {class_type}.{name}")
            raise _invalid(f"combo {class_type}.{name} declares no options")
        if value not in choices:
            if name in {"ckpt_name", "clip_name"}:
                raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT, f"ComfyUI does not expose pinned model {value}")
            raise _invalid(f"invalid choice for {class_type}.{name}: {value!r}")
        return
    if isinstance(value, bool):
        raise _invalid(f"invalid boolean input {class_type}.{name}")
    if isinstance(value, (int, float)):
        if (isinstance(options.get("min"), (int, float)) and value < options["min"]
                or isinstance(options.get("max"), (int, float)) and value > options["max"]):
            raise _invalid(f"out-of-range input {class_type}.{name}")
    if isinstance(kind, str) and kind in {"INT", "FLOAT"} and not isinstance(value, (int, float)):
        raise _invalid(f"input {class_type}.{name} must be numeric")


def _validate_links(graph: dict[str, dict], object_info: dict) -> None:
    for node_id, node in graph.items():
        class_type = node["class_type"]
        schema = object_info[class_type]
        declared_inputs = {
            **schema["input"].get("required", {}),
            **schema["input"].get("optional", {}),
        }
        for name, value in node["inputs"].items():
            if not isinstance(value, list):
                continue
            if (len(value) != 2 or not isinstance(value[0], str)
                    or type(value[1]) is not int):
                raise _invalid(f"malformed link for {class_type}.{name}")
            upstream_id, output_index = value
            upstream = graph.get(upstream_id)
            descriptor = declared_inputs.get(name)
            input_type = descriptor[0] if isinstance(descriptor, list) and descriptor else None
            upstream_schema = object_info.get(upstream["class_type"]) if upstream else None
            output_types = (
                upstream_schema.get("output", _OUTPUT_TYPE_FALLBACKS.get(upstream["class_type"]))
                if isinstance(upstream_schema, dict) and upstream is not None else None
            )
            if (not isinstance(input_type, str) or not isinstance(output_types, list)
                    or output_index < 0 or output_index >= len(output_types)
                    or output_types[output_index] != input_type):
                raise _invalid(f"link type mismatch for {class_type}.{name}")


def _safe_model_name(value: str) -> None:
    if (not isinstance(value, str) or not value or "/" in value or "\\" in value
            or value in {".", ".."}):
        raise _invalid("pinned model name must be a basename")


def _safe_prefix(value: str) -> None:
    parts = value.split("/") if isinstance(value, str) else []
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if (not isinstance(value, str) or not value or value.startswith(("/", "\\")) or "\\" in value
            or ":" in value or "%" in value or any(part in {"", ".", ".."} for part in parts)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", part) or ntpath.basename(part).upper() in reserved
                   for part in parts)):
        raise _invalid("output_prefix must be a safe relative POSIX path")


def _invalid(message: str) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message)
