"""Pure request and plan types for prop turntable renders."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from orchestrator.domain.entities import GenerationRun

TURN_TABLE_YAW_ORDER = (0, 90, 180, 270)
TURN_TABLE_VIEW_SIZE = (512, 512)
TURN_TABLE_SHEET_SIZE = (1024, 1024)
TURN_TABLE_ENGINE: Literal["eevee"] = "eevee"
DEFAULT_GPU_DEVICE = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"


TURN_TABLE_ELEVATION_DEG = 25.0
_TURN_TABLE_CAMERA_DISTANCE_M = 3.0


def turntable_camera_settings() -> dict[str, object]:
    """Return the fixed orthographic camera convention recorded in each run.

    The camera looks down 25 degrees so tops read as their own colour; a near-horizontal
    camera sees tops edge-on and they reflect the lights like mirrors.
    """
    elevation = math.radians(TURN_TABLE_ELEVATION_DEG)
    return {
        "projection": "orthographic",
        "position_axis": "-Y",
        "look_direction": "+Y",
        "elevation": f"{TURN_TABLE_ELEVATION_DEG:g}_degrees_above_horizontal",
        "position_offset_m": [
            0.0,
            round(-_TURN_TABLE_CAMERA_DISTANCE_M * math.cos(elevation), 4),
            round(_TURN_TABLE_CAMERA_DISTANCE_M * math.sin(elevation), 4),
        ],
        "ortho_scale_m": 1.4,
    }


def legacy_turntable_camera_settings() -> dict[str, object]:
    """Camera of turntables rendered before the 25 degree rig; their sheets stay valid."""
    return {
        "projection": "orthographic",
        "position_axis": "-Y",
        "look_direction": "+Y",
        "elevation": "slightly_above_object_center",
        "position_offset_m": [0.0, -3.0, 0.18],
        "ortho_scale_m": 1.2,
    }


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class TurntableRequest(_FrozenModel):
    """One immutable turntable render bound to a mesh run and its checksum."""

    mesh_run_id: str
    turntable_run_id: str
    mesh_path: str
    mesh_sha256: str
    gpu_device: str = DEFAULT_GPU_DEVICE

    @field_validator("mesh_run_id", "turntable_run_id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("turntable identifiers must match [A-Za-z0-9_-]{1,64}")
        return value

    @field_validator("mesh_path")
    @classmethod
    def _project_relative_mesh_path(cls, value: str) -> str:
        if (not value or "\\" in value or value.startswith("/") or ":" in value
                or any(part in {"", ".", ".."} for part in value.split("/"))):
            raise ValueError("mesh_path must be a safe project-relative POSIX path")
        return value

    @field_validator("mesh_sha256")
    @classmethod
    def _sha256(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("mesh_sha256 must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("gpu_device")
    @classmethod
    def _gpu_device(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("gpu_device must not be empty")
        return value


@dataclass(frozen=True)
class TurntableResult:
    """Verified artifacts and receipt from one Blender turntable run."""

    image_path: str
    image_sha256: str
    sidecar_path: str
    sidecar_sha256: str
    log_path: str
    generation_run: GenerationRun


def build_turntable_plan(
    request: TurntableRequest,
    *,
    mesh_path: Path,
    view_paths: tuple[Path, Path, Path, Path],
    sheet_path: Path,
    sidecar_path: Path,
    metadata_path: Path,
    temp_dir: Path,
    engine: Literal["eevee"] = TURN_TABLE_ENGINE,
) -> dict[str, object]:
    """Build the contained Blender worker payload without importing Blender."""
    request = TurntableRequest.model_validate(request.model_dump(mode="python"))
    if len(view_paths) != len(TURN_TABLE_YAW_ORDER):
        raise ValueError("turntable needs exactly four view paths")
    paths = (mesh_path, *view_paths, sheet_path, sidecar_path, metadata_path, temp_dir)
    if any(not path.is_absolute() for path in paths):
        raise ValueError("turntable worker paths must be absolute")
    if engine != TURN_TABLE_ENGINE:
        raise ValueError("unsupported turntable engine")
    return {
        "schema_version": 1,
        "operation": "prop_turntable",
        "mesh_run_id": request.mesh_run_id,
        "turntable_run_id": request.turntable_run_id,
        "mesh_path": str(mesh_path),
        "mesh_sha256": request.mesh_sha256,
        "gpu_device": request.gpu_device,
        "engine": engine,
        "view_resolution": list(TURN_TABLE_VIEW_SIZE),
        "sheet_resolution": list(TURN_TABLE_SHEET_SIZE),
        "yaw_order": list(TURN_TABLE_YAW_ORDER),
        "camera": turntable_camera_settings(),
        "outputs": {
            "views": [str(path) for path in view_paths],
            "sheet": str(sheet_path),
            "sidecar": str(sidecar_path),
            "metadata": str(metadata_path),
        },
        "runtime": {"temp_dir": str(temp_dir)},
    }
