"""Shared A4 fixtures: Z-Image pins, requests and /object_info."""

from __future__ import annotations

import copy
from pathlib import Path

from orchestrator.adapters.comfyui.workflow import ImageRequest, ModelPin
from tests.adapters.comfyui.test_workflow_contract import object_info as z_object_info

Z_DIFFUSION = "z_image_int8_convrot.safetensors"
Z_TEXT_ENCODER = "qwen_3_4b.safetensors"
Z_VAE = "ae.safetensors"
Z_LORA = "realgen_v2.safetensors"


def pin(role: str, name: str, *, sha: str = "a" * 64) -> ModelPin:
    return ModelPin(role=role, path=Path("C:/weights") / name, sha256=sha,
                    source="https://models.example.invalid/" + name, license_id="Apache-2.0")


def z_pins(*, lora: bool = False) -> tuple[ModelPin, ...]:
    pins = [pin("diffusion", Z_DIFFUSION), pin("text_encoder", Z_TEXT_ENCODER), pin("vae", Z_VAE)]
    if lora:
        pins.append(pin("lora", Z_LORA))
    return tuple(pins)


def z_request(*, lora: bool = False, **changes: object) -> ImageRequest:
    values: dict[str, object] = {
        "shot_id": "shot-1", "shot_version": 2, "run_id": "run-1", "prompt": "A quiet corridor",
        "degrade_seed": 41, "family": "z_image", "models": z_pins(lora=lora),
    }
    if lora:
        values["lora_strength"] = 0.6
    values.update(changes)
    return ImageRequest(**values)


def combined_object_info() -> dict[str, object]:
    return copy.deepcopy(z_object_info())
