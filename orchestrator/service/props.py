"""Project-level prop generation and registration services."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, Mapping

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from orchestrator.adapters.assets.gltf import GltfError, inspect_glb
from orchestrator.adapters.blender.turntable import (
    TURN_TABLE_ENGINE,
    TURN_TABLE_SHEET_SIZE,
    TURN_TABLE_YAW_ORDER,
    TurntableRequest,
    TurntableResult,
    legacy_turntable_camera_settings,
    turntable_camera_settings,
)
from orchestrator.adapters.comfyui.profiles import PROFILES
from orchestrator.adapters.comfyui.runner import ImageResult
from orchestrator.adapters.comfyui.trellis_runner import TrellisMeshRequest, TrellisResult
from orchestrator.adapters.comfyui.workflow import ModelPin, PropImageRequest
from orchestrator.adapters.matfuse.runner import MatFuseRequest, MatFuseResult
from orchestrator.domain.entities import (
    Asset, GenerationRun, Job, ModelFrame, Project, SurfaceDetail, TextureIntent, TextureMetadata,
)
from orchestrator.platform.containment import ContainmentError
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.service.assets import register_asset_record
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict

if TYPE_CHECKING:
    from orchestrator.service.runner import AdapterRequest, JobRunner

_SAFE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MATERIAL_ROLES = ("diffuse", "normal", "roughness", "specular")
_REFERENCE_PROMPT = (
    "Documentary product photograph of {subject}; one real, aged object on a plain "
    "light-grey studio backdrop, with even diffuse light, no hard shadows, and the "
    "whole object in frame."
)
_MESH_DETAIL: dict[str, tuple[int, int]] = {
    "clutter": (10_000, 512),
    "standard": (25_000, 1024),
    "hero": (100_000, 2048),
}
_MESH_LICENSE = "unverified-generated-output"
_MESH_MODEL_LICENSE = (
    "TRELLIS.2 GGUF and supporting files (Aero-Ex, MIT); "
    "DINOv3 (Meta DINOv3 License, custom; upstream "
    "facebook/dinov3-vitl16-pretrain-lvd1689m is gated despite the MIT-tagged mirror); "
    "BRIA RMBG-2.0 (CC BY-NC 4.0; commercial use requires an agreement with BRIA)"
)
_MATFUSE_MODEL_LICENSE = (
    "MatFuse (gvecchio, MIT); CLIP ViT-B/16 (licence not stated by the source)"
)


class PropRequestError(ValueError):
    """A prop request is invalid or cannot be bound to its project inputs."""


class PropSetupError(RuntimeError):
    """A prop adapter is disabled or lacks its operator admission settings."""


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PropReferenceBody(_FrozenModel):
    asset_id: str
    subject: str = Field(
        min_length=1,
        max_length=300,
        description=(
            "Reference subject, up to 300 characters. Measurements in text tend to produce "
            "diagrams instead of photographs; use visual descriptions when a photograph is intended."
        ),
    )
    prompt: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional image prompt, up to 1000 characters.",
    )
    seed: StrictInt = Field(ge=0, le=2**31 - 1)
    profile: Literal["z_image_realgen", "z_image"] = "z_image_realgen"
    width: int = Field(default=768, ge=512, le=1024, multiple_of=64)
    height: int = Field(default=768, ge=512, le=1024, multiple_of=64)
    expected_version: StrictInt = Field(default=0, ge=0, le=0)

    @field_validator("asset_id")
    @classmethod
    def _asset_id(cls, value: str) -> str:
        if not _SAFE_ID.fullmatch(value):
            raise ValueError("asset_id must match [a-z0-9][a-z0-9_-]{0,63}")
        return value

    @field_validator("subject")
    @classmethod
    def _subject(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("subject must not be blank")
        return value

    @field_validator("prompt")
    @classmethod
    def _prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank when supplied")
        return value


class PropMeshBody(_FrozenModel):
    reference_asset_id: str
    detail: Literal["clutter", "standard", "hero"] = "standard"
    seed: StrictInt = Field(default=70707, ge=0, le=2**31 - 1)
    label: str | None = Field(default=None, max_length=80)

    @field_validator("reference_asset_id")
    @classmethod
    def _reference_id(cls, value: str) -> str:
        if not _SAFE_ID.fullmatch(value):
            raise ValueError("reference_asset_id must be a safe project asset id")
        return value

    @field_validator("label")
    @classmethod
    def _label(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class CreateTextureFromReferenceBody(TextureIntent):
    reference_asset_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    asset_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    expected_version: StrictInt = Field(default=0, ge=0, le=0)


class PropTurntableBody(_FrozenModel):
    """Turntable rendering takes its mesh run from the route and no body fields."""


class SurfaceMapsBody(_FrozenModel):
    material_id: str
    prompt: str = Field(
        min_length=1,
        max_length=300,
        description="Text prompt for the material maps, up to 300 characters.",
    )
    seed: StrictInt = Field(default=70707, ge=0, le=2**31 - 1)
    expected_version: StrictInt = Field(default=0, ge=0, le=0)

    @field_validator("material_id")
    @classmethod
    def _material_id(cls, value: str) -> str:
        if not _SAFE_ID.fullmatch(value):
            raise ValueError("material_id must match [a-z0-9][a-z0-9_-]{0,63}")
        return value

    @field_validator("prompt")
    @classmethod
    def _prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value


class RegisterPropBody(_FrozenModel):
    asset_id: str
    turntable_run_id: str
    front_yaw_deg: Literal[0, 90, 180, 270]
    nominal_dimensions_m: tuple[float, float, float]
    expected_version: StrictInt = Field(default=0, ge=0, le=0)

    @field_validator("asset_id")
    @classmethod
    def _asset_id(cls, value: str) -> str:
        if not _SAFE_ID.fullmatch(value):
            raise ValueError("asset_id must match [a-z0-9][a-z0-9_-]{0,63}")
        return value

    @field_validator("turntable_run_id")
    @classmethod
    def _turntable_id(cls, value: str) -> str:
        if not _RUN_ID.fullmatch(value):
            raise ValueError("turntable_run_id must be a safe run id")
        return value

    @field_validator("nominal_dimensions_m", mode="before")
    @classmethod
    def _dimensions(cls, value: object) -> object:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("nominal_dimensions_m must contain width, depth, and height")
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float))
            or not math.isfinite(item) or item <= 0 or item > 20
            for item in value
        ):
            raise ValueError("nominal_dimensions_m values must be finite and in (0, 20]")
        return tuple(float(item) for item in value)


@dataclass(frozen=True, slots=True)
class PropReferenceRequest:
    """Service payload that binds a shot-independent image request to prop context."""

    image_request: PropImageRequest
    subject: str
    profile: Literal["z_image_realgen", "z_image"]
    expected_version: int = 0


class MaterialMapReference(_FrozenModel):
    path: str
    sha256: str

    @field_validator("path")
    @classmethod
    def _safe_relative_path(cls, value: str) -> str:
        _validate_relative_path(value, "material map path")
        return value

    @field_validator("sha256")
    @classmethod
    def _digest(cls, value: str) -> str:
        if not _SHA256.fullmatch(value):
            raise ValueError("material map sha256 must be a lowercase SHA-256 digest")
        return value


class MaterialManifest(_FrozenModel):
    schema_version: Literal[1]
    maps: dict[Literal["diffuse", "normal", "roughness", "specular", "metallic"], MaterialMapReference]
    size: Literal[256]
    prompt: str = Field(
        min_length=1,
        max_length=300,
        description="Text prompt for the material maps, up to 300 characters.",
    )
    seed: StrictInt = Field(ge=0, le=2**31 - 1)
    run_id: str

    @field_validator("maps")
    @classmethod
    def _all_roles(cls, value: dict[str, MaterialMapReference]) -> dict[str, MaterialMapReference]:
        if not set(_MATERIAL_ROLES).issubset(value):
            raise ValueError("material manifest must contain diffuse, normal, roughness, and specular maps")
        return value

    @field_validator("prompt")
    @classmethod
    def _nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("material manifest prompt must not be blank")
        return value

    @field_validator("run_id")
    @classmethod
    def _run_id(cls, value: str) -> str:
        if not _RUN_ID.fullmatch(value):
            raise ValueError("material manifest run_id must be a safe run id")
        return value


@dataclass(frozen=True, slots=True)
class _ImageFacts:
    format: str
    mode: str
    width: int
    height: int

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


def compose_prop_reference_request(
    store: ProjectStore,
    settings: Settings,
    *,
    body: PropReferenceBody,
    run_id: str,
) -> PropReferenceRequest:
    body = _body(PropReferenceBody, body)
    _require_safe_id(run_id, "run_id")
    store.load(Project)
    _require_new_asset(store, body.asset_id)
    _require_new_run(store, run_id)
    profile = PROFILES[body.profile]
    prompt = body.prompt or _REFERENCE_PROMPT.format(subject=body.subject)
    models = tuple(
        ModelPin(
            role=pin.role,
            path=settings.image_models.weights_dir / pin.category / pin.file_name,
            sha256=pin.sha256,
            source=pin.source,
            license_id=pin.license_id,
        )
        for pin in profile.pins
    )
    try:
        image_request = PropImageRequest.model_validate({
            "asset_id": body.asset_id,
            "run_id": run_id,
            "prompt": prompt,
            "seed": body.seed,
            "models": models,
            "family": profile.family,
            "steps": profile.steps,
            "lora_strength": profile.lora_strength,
            "width": body.width,
            "height": body.height,
        })
    except ValidationError as exc:
        raise PropRequestError(f"invalid prop reference request: {exc}") from exc
    return PropReferenceRequest(
        image_request=image_request,
        subject=body.subject,
        profile=body.profile,
        expected_version=body.expected_version,
    )


def compose_prop_mesh_request(
    store: ProjectStore,
    *,
    body: PropMeshBody,
    run_id: str,
) -> TrellisMeshRequest:
    body = _body(PropMeshBody, body)
    _require_safe_id(run_id, "run_id")
    store.load(Project)
    _require_new_run(store, run_id)
    asset, _generation, image_path, image_hash = _load_generated_prop_reference(
        store, body.reference_asset_id,
    )
    if asset.type not in {"reference", "image"}:
        raise _invalid(f"Asset {asset.asset_id!r} must be a generated prop reference image")
    try:
        return TrellisMeshRequest(
            run_id=run_id,
            reference_asset_id=asset.asset_id,
            reference_path=image_path,
            reference_sha256=image_hash,
            detail=body.detail,
            seed=body.seed,
            label=body.label,
        )
    except (TypeError, ValueError) as exc:
        raise PropRequestError(f"invalid TRELLIS request: {exc}") from exc


def compose_prop_turntable_request(
    store: ProjectStore,
    *,
    mesh_run_id: str,
    turntable_run_id: str,
    gpu_device: str | None = None,
) -> TurntableRequest:
    _require_safe_id(mesh_run_id, "mesh_run_id")
    _require_safe_id(turntable_run_id, "turntable_run_id")
    store.load(Project)
    _require_new_run(store, turntable_run_id)
    mesh_run, mesh_path, mesh_hash, _metadata = _load_completed_mesh_run(store, mesh_run_id)
    if mesh_run.status != "completed":
        raise _invalid(f"mesh run {mesh_run_id!r} is not completed")
    try:
        values: dict[str, Any] = {
            "mesh_run_id": mesh_run_id,
            "turntable_run_id": turntable_run_id,
            "mesh_path": mesh_path,
            "mesh_sha256": mesh_hash,
        }
        if gpu_device is not None:
            values["gpu_device"] = gpu_device
        return TurntableRequest.model_validate(values)
    except ValidationError as exc:
        raise PropRequestError(f"invalid turntable request: {exc}") from exc


def compose_surface_maps_request(*, body: SurfaceMapsBody, run_id: str) -> MatFuseRequest:
    body = _body(SurfaceMapsBody, body)
    _require_safe_id(run_id, "run_id")
    try:
        return MatFuseRequest(
            material_id=body.material_id,
            run_id=run_id,
            prompt=body.prompt,
            seed=body.seed,
        )
    except (TypeError, ValueError) as exc:
        raise PropRequestError(f"invalid MatFuse request: {exc}") from exc


def compose_prop_reference_adapter_request(
    store: ProjectStore,
    settings: Settings,
    *,
    body: PropReferenceBody,
    run_id: str,
    required_ram_gb: float | None = None,
    required_disk_gb: float = 0.0,
) -> AdapterRequest:
    from orchestrator.service.runner import AdapterKind, AdapterRequest

    body = _body(PropReferenceBody, body)
    payload = compose_prop_reference_request(store, settings, body=body, run_id=run_id)
    ram_reservation = (
        float(PROFILES[body.profile].required_ram_gb)
        if required_ram_gb is None else required_ram_gb
    )
    _validate_resource(ram_reservation, "required_ram_gb")
    _validate_resource(required_disk_gb, "required_disk_gb")
    return AdapterRequest(
        kind=AdapterKind.PROP_REFERENCE,
        payload={"request": payload, "expected_version": body.expected_version},
        record_id=body.asset_id,
        record_version=body.expected_version,
        required_vram_gb=float(PROFILES[body.profile].required_vram_gb),
        required_ram_gb=float(ram_reservation),
        required_disk_gb=float(required_disk_gb),
        binding="project",
    )


def compose_prop_mesh_adapter_request(
    store: ProjectStore,
    settings: Settings,
    *,
    body: PropMeshBody,
    run_id: str,
) -> AdapterRequest:
    from orchestrator.service.runner import AdapterKind, AdapterRequest

    body = _body(PropMeshBody, body)
    policy = _effective_trellis(settings, body.detail)
    payload = compose_prop_mesh_request(store, body=body, run_id=run_id)
    return AdapterRequest(
        kind=AdapterKind.PROP_MESH,
        payload={"request": payload},
        record_id=run_id,
        record_version=0,
        required_vram_gb=policy[0],
        required_ram_gb=policy[1],
        required_disk_gb=policy[2],
        binding="project",
    )


def compose_prop_turntable_adapter_request(
    store: ProjectStore,
    settings: Settings,
    *,
    mesh_run_id: str,
    turntable_run_id: str,
) -> AdapterRequest:
    from orchestrator.service.runner import AdapterKind, AdapterRequest

    _validate_turntable_settings(settings)
    payload = compose_prop_turntable_request(
        store, mesh_run_id=mesh_run_id, turntable_run_id=turntable_run_id,
    )
    return AdapterRequest(
        kind=AdapterKind.PROP_TURNTABLE,
        payload={"request": payload},
        record_id=turntable_run_id,
        record_version=0,
        required_vram_gb=1.0,
        required_ram_gb=2.0,
        required_disk_gb=0.1,
        binding="project",
    )


def compose_surface_maps_adapter_request(
    store: ProjectStore,
    settings: Settings,
    *,
    body: SurfaceMapsBody,
    run_id: str,
) -> AdapterRequest:
    from orchestrator.service.runner import AdapterKind, AdapterRequest

    body = _body(SurfaceMapsBody, body)
    policy = _effective_matfuse(settings)
    store.load(Project)
    _require_new_asset(store, body.material_id)
    payload = compose_surface_maps_request(body=body, run_id=run_id)
    _require_new_run(store, run_id)
    return AdapterRequest(
        kind=AdapterKind.SURFACE_MAPS,
        payload={"request": payload, "expected_version": body.expected_version},
        record_id=body.material_id,
        record_version=body.expected_version,
        required_vram_gb=policy[0],
        required_ram_gb=policy[1],
        required_disk_gb=policy[2],
        binding="project",
    )


def submit_prop_reference(
    job_runner: JobRunner,
    project_id: str,
    store: ProjectStore,
    settings: Settings,
    *,
    body: PropReferenceBody,
    run_id: str,
    required_ram_gb: float | None = None,
    required_disk_gb: float = 0.0,
) -> tuple[Job, PropReferenceRequest]:
    request = compose_prop_reference_adapter_request(
        store, settings, body=body, run_id=run_id,
        required_ram_gb=required_ram_gb, required_disk_gb=required_disk_gb,
    )
    _ensure_project_binding(store, project_id)
    job = job_runner.submit(project_id, request)
    return job, request.payload["request"]


def submit_prop_mesh(
    job_runner: JobRunner,
    project_id: str,
    store: ProjectStore,
    settings: Settings,
    *,
    body: PropMeshBody,
    run_id: str,
) -> tuple[Job, TrellisMeshRequest]:
    request = compose_prop_mesh_adapter_request(store, settings, body=body, run_id=run_id)
    _ensure_project_binding(store, project_id)
    job = job_runner.submit(project_id, request)
    return job, request.payload["request"]


def submit_prop_turntable(
    job_runner: JobRunner,
    project_id: str,
    store: ProjectStore,
    settings: Settings,
    *,
    mesh_run_id: str,
    turntable_run_id: str,
) -> tuple[Job, TurntableRequest]:
    request = compose_prop_turntable_adapter_request(
        store, settings, mesh_run_id=mesh_run_id, turntable_run_id=turntable_run_id,
    )
    _ensure_project_binding(store, project_id)
    job = job_runner.submit(project_id, request)
    return job, request.payload["request"]


def submit_surface_maps(
    job_runner: JobRunner,
    project_id: str,
    store: ProjectStore,
    settings: Settings,
    *,
    body: SurfaceMapsBody,
    run_id: str,
) -> tuple[Job, MatFuseRequest]:
    request = compose_surface_maps_adapter_request(store, settings, body=body, run_id=run_id)
    _ensure_project_binding(store, project_id)
    job = job_runner.submit(project_id, request)
    return job, request.payload["request"]


def register_prop(
    store: ProjectStore,
    *,
    mesh_run_id: str,
    body: RegisterPropBody,
) -> Asset:
    body = _body(RegisterPropBody, body)
    _require_safe_id(mesh_run_id, "mesh_run_id")
    store.load(Project)
    _mesh_run, mesh_path, mesh_hash, mesh_metadata = _load_completed_mesh_run(store, mesh_run_id)
    reference_asset_id = mesh_metadata.get("reference_asset_id")
    if not isinstance(reference_asset_id, str) or not _SAFE_ID.fullmatch(reference_asset_id):
        raise _invalid("mesh run metadata has no valid source reference asset id")
    _reference_asset, _reference_run, _reference_path, reference_hash = _load_generated_prop_reference(
        store, reference_asset_id,
    )
    if reference_hash != mesh_metadata.get("reference_sha256"):
        raise _invalid("mesh run source reference no longer matches its recorded checksum")
    _turntable_run, _sidecar, sheet_hash = _load_completed_turntable(
        store, mesh_run_id=mesh_run_id, turntable_run_id=body.turntable_run_id,
        expected_mesh_hash=mesh_hash,
    )
    frame = ModelFrame(
        front_yaw_deg=body.front_yaw_deg,
        nominal_dimensions_m=body.nominal_dimensions_m,
        turntable_run_id=body.turntable_run_id,
        sheet_sha256=sheet_hash,
        source_run_id=mesh_run_id,
        source_reference_asset_id=reference_asset_id,
    )
    root = store._root
    asset_path = f"assets/models/{body.asset_id}/mesh.glb"
    mesh_bytes = root.read_bytes(mesh_path)
    if hashlib.sha256(mesh_bytes).hexdigest() != mesh_hash:
        raise _invalid(f"mesh run {mesh_run_id!r} changed while preparing registration")
    try:
        target_face_num = _positive_int(_mesh_run.settings.get("target_face_num"))
        inspect_glb(mesh_bytes, require_mesh_texture=True, target_face_num=target_face_num)
    except (GltfError, TypeError, ValueError) as exc:
        raise _invalid(f"mesh run {mesh_run_id!r} failed the shared GLB validator: {exc}", cause=exc) from exc

    with store.command():
        _require_new_asset(store, body.asset_id)
        if root.resolve(asset_path).exists():
            raise _invalid(f"model registration destination already exists: {asset_path}")
        root.write_bytes(asset_path, mesh_bytes)
        asset = register_asset_record(
            store,
            file_path=asset_path,
            asset_id=body.asset_id,
            asset_type="model",
            generated=True,
            provider="comfyui-trellis2",
            license=_MESH_LICENSE,
            model_or_voice_license=_MESH_MODEL_LICENSE,
            reuse_scope="project",
            expected_version=body.expected_version,
            expected_checksum=mesh_hash,
            model_frame=frame,
        )
    return asset


def get_prop_reference(store: ProjectStore, asset_id: str) -> dict[str, Any]:
    _require_safe_id(asset_id, "asset_id")
    try:
        asset, generation, image_path, image_data, mime_type = _load_prop_reference_for_read(store, asset_id)
    except RecordNotFound:
        _raise_for_pending_prop_output(
            store, kind="prop_reference", target_id=asset_id,
            output_label=f"prop reference {asset_id!r}",
        )
        raise
    try:
        image = _inspect_still(image_data, max_side=4096, allowed_modes={"RGB", "RGBA"})
    except ValueError as exc:
        raise _invalid(f"prop reference image {asset_id!r} is invalid: {exc}", cause=exc) from exc
    if asset.checksum != hashlib.sha256(image_data).hexdigest():
        raise _invalid(f"prop reference Asset {asset_id!r} checksum changed")
    return {
        "asset_id": asset.asset_id,
        "type": asset.type,
        "file_path": image_path,
        "checksum": asset.checksum,
        "run_id": generation.run_id,
        "subject": generation.settings.get("prop_subject"),
        "prompt": generation.settings.get("prop_prompt"),
        "profile": generation.settings.get("prop_profile"),
        "width": image.width,
        "height": image.height,
        "images": [{
            "label": f"Generated prop reference: {asset.asset_id}",
            "mime_type": mime_type,
            "data_base64": base64.b64encode(image_data).decode("ascii"),
        }],
    }


def create_texture_from_reference(
    store: ProjectStore, *, body: CreateTextureFromReferenceBody,
) -> Asset:
    """Register a verified generated prop reference (or a crop) as a texture asset."""
    body = _body(CreateTextureFromReferenceBody, body)
    asset_id = body.asset_id or uuid.uuid4().hex
    root = store._root
    with store.command():
        _require_new_asset(store, asset_id)
        try:
            source, generation, _path, data, mime_type = _load_prop_reference_for_read(
                store, body.reference_asset_id,
            )
        except ContainmentError:
            raise
        except JobError as exc:
            if exc.kind is not JobErrorKind.INVALID_MANIFEST:
                raise
            raise PropRequestError(exc.message) from exc
        except (OSError, ValueError) as exc:
            raise PropRequestError(f"invalid prop reference image: {exc}") from exc
        if not source.license.strip() or not source.reuse_scope.strip():
            raise PropRequestError("prop reference requires recorded licence and reuse scope")
        metadata = TextureMetadata(
            physical_size_m=body.physical_size_m,
            crop_rect=body.crop_rect,
            tiling_intent=body.tiling_intent,
            source_reference_asset_id=source.asset_id,
            source_reference_sha256=hashlib.sha256(data).hexdigest(),
            source_generation_run_id=generation.run_id,
        )
        extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[mime_type]
        if body.crop_rect is not None:
            with Image.open(BytesIO(data)) as image:
                left, top, right, bottom = body.crop_rect
                box = (
                    round(left * image.width), round(top * image.height),
                    round(right * image.width), round(bottom * image.height),
                )
                if box[0] >= box[2] or box[1] >= box[3]:
                    raise PropRequestError("crop_rect contains no pixels at the reference image's resolution")
                with BytesIO() as buffer:
                    image.crop(box).save(buffer, format="PNG")
                    data = buffer.getvalue()
            extension = "png"
        relative = f"assets/textures/{asset_id}/texture.{extension}"
        destination = root.resolve(relative)
        if destination != root.path / relative:
            raise PropRequestError("texture registration destination must not be a symlink or junction")
        if destination.exists():
            raise PropRequestError(f"texture registration destination already exists: {relative}")
        root.write_bytes(relative, data)
        try:
            return register_asset_record(
                store,
                file_path=relative,
                asset_id=asset_id,
                asset_type="texture",
                generated=source.generated,
                source_url=source.source_url,
                provider=source.provider,
                license=source.license,
                model_or_voice_license=source.model_or_voice_license,
                attribution=source.attribution,
                attribution_surface_required=source.attribution_surface_required,
                reuse_scope=source.reuse_scope,
                expected_version=body.expected_version,
                expected_checksum=hashlib.sha256(data).hexdigest(),
                texture_metadata=metadata,
            )
        except BaseException:
            # A failed registration must not leave an unregistered file that blocks this asset_id.
            try:
                store.load(Asset, asset_id)
            except RecordNotFound:
                root.resolve(relative).unlink(missing_ok=True)
            raise


def get_surface_map_preview(store: ProjectStore, material_asset_id: str) -> dict[str, Any]:
    """Return verified maps and a Pillow side-light approximation in one sheet."""
    manifest = load_verified_material_manifest(store, material_asset_id)
    map_images: dict[str, Image.Image] = {}
    for role, map_ref in manifest.maps.items():
        try:
            image_data = store._root.read_bytes(map_ref.path)
        except OSError as exc:
            raise _invalid(
                f"surface-map {role} preview for Material Asset {material_asset_id!r} could not be read: {exc}",
                cause=exc,
            ) from exc
        if hashlib.sha256(image_data).hexdigest() != map_ref.sha256:
            raise _invalid(
                f"surface-map {role} preview for Material Asset {material_asset_id!r} changed"
            )
        try:
            image = _inspect_still(image_data, max_side=256, allowed_modes={"RGB"})
        except ValueError as exc:
            raise _invalid(
                f"surface-map {role} preview for Material Asset {material_asset_id!r} is invalid: {exc}",
                cause=exc,
            ) from exc
        if image.format != "PNG" or image.size != (256, 256):
            raise _invalid(
                f"surface-map {role} preview for Material Asset {material_asset_id!r} "
                "is not a 256 by 256 PNG"
            )
        map_images[role] = Image.open(BytesIO(image_data)).convert("RGB")
    sheet = _material_map_contact_sheet(map_images)
    output = BytesIO()
    sheet.save(output, format="PNG", optimize=True)
    sheet_data = output.getvalue()
    map_labels = [role for role in ("diffuse", "normal", "roughness", "metallic", "specular") if role in map_images]
    map_paths = {
        role: {"file_path": manifest.maps[role].path, "sha256": manifest.maps[role].sha256}
        for role in map_labels
    }
    return {
        "material_asset_id": material_asset_id,
        "preview_kind": "material_map_contact_sheet",
        "preview_note": (
            "One labelled sheet of the verified maps plus a low side-light approximation "
            "computed from diffuse, normal and roughness with Pillow and the standard library. "
            "It is not a Blender render."
        ),
        "maps_included": map_labels,
        "map_files": map_paths,
        "width": sheet.width,
        "height": sheet.height,
        "images": [{
            "label": f"MatFuse material maps and approximate side-lit swatch: {material_asset_id}",
            "mime_type": "image/png",
            "data_base64": base64.b64encode(sheet_data).decode("ascii"),
        }],
    }


def _material_map_contact_sheet(maps: Mapping[str, Image.Image]) -> Image.Image:
    """Compose small, labelled material maps and an approximate low side-lit swatch."""
    size = 192
    diffuse = maps["diffuse"].resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
    normal_image = maps.get("normal")
    normal = (normal_image.resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
              if normal_image is not None else None)
    roughness_image = maps.get("roughness")
    roughness = (roughness_image.resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
                 if roughness_image is not None else None)
    diffuse_pixels = diffuse.load()
    normal_pixels = normal.load() if normal is not None else None
    rough_pixels = roughness.load() if roughness is not None else None
    lit_image = Image.new("RGB", (size, size))
    lit_pixels = lit_image.load()
    # Low light from upper-left, with a visible broad-to-tight Blinn highlight.
    lx, ly, lz = -0.82, -0.31, 0.48
    length = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / length, ly / length, lz / length
    hx, hy, hz = lx, ly, lz + 1.0
    length = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / length, hy / length, hz / length
    for y in range(size):
        for x in range(size):
            if normal_pixels is None:
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                red, green, blue = normal_pixels[x, y]
                nx, ny, nz = red / 127.5 - 1.0, green / 127.5 - 1.0, blue / 127.5 - 1.0
                length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
                nx, ny, nz = nx / length, ny / length, nz / length
            rough = (sum(rough_pixels[x, y]) / (3 * 255)
                     if rough_pixels is not None else 0.7)
            lambert = max(nx * lx + ny * ly + nz * lz, 0.0)
            halfway = max(nx * hx + ny * hy + nz * hz, 0.0)
            highlight = halfway ** (2.0 + (1.0 - rough) * 58.0) * (1.0 - rough) * 0.28
            base = 0.22 + 0.74 * lambert
            lit_pixels[x, y] = tuple(
                min(255, int(channel * base + highlight * 255))
                for channel in diffuse_pixels[x, y]
            )

    labels = {
        "diffuse": "Diffuse",
        "normal": "Normal (OpenGL)",
        "roughness": "Roughness",
        "metallic": "Metallic",
        "specular": "Specular",
    }
    entries = [
        (labels[role], maps[role].convert("RGB"))
        for role in ("diffuse", "normal", "roughness", "metallic", "specular")
        if role in maps
    ]
    entries.append(("Approx. low side light", lit_image))
    tile_width, tile_height, title_height, gutter = 256, 256, 24, 10
    columns = 3
    rows = math.ceil(len(entries) / columns)
    sheet = Image.new(
        "RGB",
        (columns * tile_width + (columns + 1) * gutter,
         rows * (tile_height + title_height) + (rows + 1) * gutter),
        (22, 24, 29),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (label, image) in enumerate(entries):
        column, row = index % columns, index // columns
        left = gutter + column * (tile_width + gutter)
        top = gutter + row * (tile_height + title_height + gutter)
        draw.text((left, top + 4), label, fill=(244, 244, 244), font=font)
        sheet.paste(image.resize((tile_width, tile_height)), (left, top + title_height))
    return sheet


def get_prop_turntable(store: ProjectStore, turntable_run_id: str) -> dict[str, Any]:
    _require_safe_id(turntable_run_id, "turntable_run_id")
    try:
        generation = store.load(GenerationRun, turntable_run_id)
    except RecordNotFound:
        _raise_for_pending_prop_output(
            store, kind="prop_turntable", target_id=turntable_run_id,
            run_id=turntable_run_id,
            output_label=f"prop turntable {turntable_run_id!r}",
        )
        raise
    if generation.status != "completed":
        _raise_for_pending_prop_output(
            store, kind="prop_turntable", target_id=turntable_run_id,
            run_id=turntable_run_id,
            output_label=f"prop turntable {turntable_run_id!r}",
        )
    if generation.tool != "blender" or generation.status != "completed":
        raise _invalid(f"turntable run {turntable_run_id!r} is not a completed Blender turntable")
    sidecar_path = next((path for path in generation.output_paths if path.endswith("/turntable.json")), None)
    sheet_path = next((path for path in generation.output_paths if path.endswith("/turntable.png")), None)
    if sidecar_path is None or sheet_path is None:
        raise _invalid(f"turntable run {turntable_run_id!r} has incomplete output paths")
    try:
        sidecar = _json_object(store._root.read_bytes(sidecar_path), "turntable sidecar")
    except (OSError, ValueError) as exc:
        raise _invalid(f"turntable run {turntable_run_id!r} sidecar is invalid: {exc}", cause=exc) from exc
    mesh_run_id = sidecar.get("mesh_run_id")
    if not isinstance(mesh_run_id, str) or not _RUN_ID.fullmatch(mesh_run_id):
        raise _invalid(f"turntable run {turntable_run_id!r} sidecar has no mesh run id")
    _mesh_run, _mesh_path, mesh_hash, _metadata = _load_completed_mesh_run(store, mesh_run_id)
    _run, sidecar, sheet_hash = _load_completed_turntable(
        store, mesh_run_id=mesh_run_id, turntable_run_id=turntable_run_id,
        expected_mesh_hash=mesh_hash,
    )
    try:
        image_data = store._root.read_bytes(sheet_path)
        image = _inspect_still(image_data, max_side=1024, allowed_modes={"RGB", "RGBA"})
    except (OSError, ValueError) as exc:
        raise _invalid(f"turntable image is missing or invalid: {exc}", cause=exc) from exc
    if image.size != TURN_TABLE_SHEET_SIZE or hashlib.sha256(image_data).hexdigest() != sheet_hash:
        raise _invalid("turntable sheet dimensions or checksum changed")
    return {
        "turntable_run_id": turntable_run_id,
        "mesh_run_id": mesh_run_id,
        "image_path": sheet_path,
        "sheet_sha256": sheet_hash,
        "yaw_order": sidecar["yaw_order"],
        "camera": sidecar["camera"],
        "engine": sidecar["engine"],
        "resolution": sidecar["resolution"],
        "images": [{
            "label": f"Prop turntable for mesh run {mesh_run_id}",
            "mime_type": "image/png",
            "data_base64": base64.b64encode(image_data).decode("ascii"),
        }],
    }


def _raise_for_pending_prop_output(
    store: ProjectStore,
    *,
    kind: str,
    target_id: str,
    output_label: str,
    run_id: str | None = None,
) -> None:
    """Name the job that will produce a prop output that is not available yet."""
    from orchestrator.jobs.journal import discover_job_ids, read_job_records
    from orchestrator.service.runner import AdapterKind, ResultNotFinished

    adapter_kind = AdapterKind(kind)
    records = [
        record for record in read_job_records(store._root, discover_job_ids(store._root))
        if record.get("type") == adapter_kind.value
        and record.get("target_id") == target_id
        and (run_id is None or record.get("run_id") == run_id)
    ]
    if not records:
        return
    record = max(records, key=lambda item: str(item.get("created_at", "")))
    state = record.get("state")
    job_id = record.get("job_id")
    record_run_id = record.get("run_id")
    if state in {"queued", "running"}:
        raise ResultNotFinished(
            f"{output_label} is still being produced by job {job_id!r} ({state}); "
            "call wait_for_job and try again when it has finished",
            job_id=job_id,
            run_id=record_run_id,
            state=state,
            remediation="Call wait_for_job and retry this read after the job finishes.",
        )
    if state == "failed":
        error_kind = record.get("error_kind")
        try:
            kind_value = JobErrorKind(error_kind) if isinstance(error_kind, str) else JobErrorKind.INTERNAL
        except ValueError:
            kind_value = JobErrorKind.INTERNAL
        error_message = record.get("error_message")
        detail = f": {error_message}" if isinstance(error_message, str) and error_message else ""
        raise JobError(
            kind_value,
            f"{output_label} was not created because job {job_id!r} failed{detail}",
            job_id=job_id,
            run_id=record_run_id,
        )
    if state in {"cancelled", "stale"}:
        raise JobError(
            JobErrorKind.CANCELLED,
            f"{output_label} was not created because job {job_id!r} is {state}",
            job_id=job_id,
            run_id=record_run_id,
        )


def load_verified_material_manifest(store: ProjectStore, material_asset_id: str) -> MaterialManifest:
    """Load a registered material and verify the manifest and all four PNG maps."""
    _require_safe_id(material_asset_id, "material_asset_id")
    try:
        asset = store.load(Asset, material_asset_id)
    except RecordNotFound as exc:
        raise _invalid(f"surface-detail material Asset {material_asset_id!r} is missing", cause=exc) from exc
    if asset.type != "material":
        raise _invalid(
            f"surface-detail Asset {material_asset_id!r} has type {asset.type!r}; expected 'material'",
        )
    expected_manifest = f"assets/materials/{material_asset_id}/material.json"
    if asset.file_path != expected_manifest or not asset.checksum:
        raise _invalid(f"material Asset {material_asset_id!r} has an invalid manifest path or checksum")
    root = store._root
    _reject_symlink(root, expected_manifest)
    try:
        manifest_bytes = root.read_bytes(expected_manifest)
        if hashlib.sha256(manifest_bytes).hexdigest() != asset.checksum:
            raise ValueError("manifest bytes do not match the registered Asset checksum")
        manifest = MaterialManifest.model_validate(_json_object(manifest_bytes, "material manifest"))
    except (OSError, ValueError, ValidationError) as exc:
        raise _invalid(f"material Asset {material_asset_id!r} manifest is invalid: {exc}", cause=exc) from exc
    run_dir_parts = PurePosixPath(
        f"props/surface-maps/{material_asset_id}/{manifest.run_id}"
    ).parts
    for role, item in manifest.maps.items():
        item_parts = PurePosixPath(item.path).parts
        if item_parts[:len(run_dir_parts)] != run_dir_parts or len(item_parts) <= len(run_dir_parts):
            raise _invalid(
                f"material Asset {material_asset_id!r} {role} path must lie under its MatFuse run directory",
            )
        _reject_symlink(root, item.path)
        try:
            data = root.read_bytes(item.path)
        except OSError as exc:
            raise _invalid(f"material Asset {material_asset_id!r} {role} map is missing: {exc}", cause=exc) from exc
        if hashlib.sha256(data).hexdigest() != item.sha256:
            raise _invalid(f"material Asset {material_asset_id!r} {role} map checksum changed")
        try:
            image = _inspect_still(data, max_side=256, allowed_modes={"RGB"})
        except ValueError as exc:
            raise _invalid(f"material Asset {material_asset_id!r} {role} map is invalid: {exc}", cause=exc) from exc
        if image.format != "PNG" or image.size != (256, 256):
            raise _invalid(f"material Asset {material_asset_id!r} {role} map must be a 256 by 256 RGB PNG")
    return manifest


def validate_surface_detail(
    store: ProjectStore,
    surface_detail: SurfaceDetail | Mapping[str, Any],
) -> MaterialManifest:
    """Validate one placement binding and return its hash-verified material manifest."""
    try:
        detail = (
            surface_detail if isinstance(surface_detail, SurfaceDetail)
            else SurfaceDetail.model_validate(surface_detail)
        )
    except (TypeError, ValidationError) as exc:
        raise _invalid(f"surface_detail is invalid: {exc}", cause=exc) from exc
    return load_verified_material_manifest(store, detail.material_asset_id)


def persist_prop_success(
    store: ProjectStore,
    job: Job,
    adapter_request: Any,
    result: Any,
) -> Asset | GenerationRun:
    """Validate and atomically persist one completed prop operation."""
    from orchestrator.service.runner import AdapterKind

    kind = AdapterKind(adapter_request.kind)
    request = _payload_request(adapter_request.payload)
    _validate_adapter_binding(adapter_request, kind, request)
    if kind is AdapterKind.PROP_REFERENCE:
        return _persist_prop_reference_success(store, job, request, result)
    if kind is AdapterKind.PROP_MESH:
        return _persist_prop_mesh_success(store, job, request, result)
    if kind is AdapterKind.PROP_TURNTABLE:
        return _persist_prop_turntable_success(store, job, request, result)
    if kind is AdapterKind.SURFACE_MAPS:
        return _persist_surface_maps_success(store, job, request, result)
    raise ValueError(f"unsupported prop adapter kind {kind!r}")


def persist_prop_reference_success(
    store: ProjectStore, job: Job, request: PropReferenceRequest, result: ImageResult,
) -> Asset:
    return _persist_prop_reference_success(store, job, request, result)


def persist_prop_mesh_success(
    store: ProjectStore, job: Job, request: TrellisMeshRequest, result: TrellisResult,
) -> GenerationRun:
    return _persist_prop_mesh_success(store, job, request, result)


def persist_prop_turntable_success(
    store: ProjectStore, job: Job, request: TurntableRequest, result: TurntableResult,
) -> GenerationRun:
    return _persist_prop_turntable_success(store, job, request, result)


def persist_surface_maps_success(
    store: ProjectStore, job: Job, request: MatFuseRequest, result: MatFuseResult,
) -> Asset:
    return _persist_surface_maps_success(store, job, request, result)


def persist_prop_terminal(
    store: ProjectStore,
    job: Job,
    adapter_request: Any,
    error: BaseException,
    *,
    status: str,
) -> GenerationRun | None:
    """Persist one failed/cancelled receipt and apply the asset-or-discard recovery rule."""
    from orchestrator.service.runner import AdapterKind

    if status not in {"failed", "cancelled"}:
        raise ValueError("terminal prop status must be failed or cancelled")
    kind = AdapterKind(adapter_request.kind)
    request = _payload_request(adapter_request.payload)
    _validate_adapter_binding(adapter_request, kind, request)
    run_id = _request_run_id(kind, request)
    if job.attempts < 1:
        return None
    root = store._root
    with store.command():
        try:
            existing, token = store.load_with_version(GenerationRun, run_id)
        except RecordNotFound:
            existing = None
            token = None
        asset = _asset_for_prop_request(store, kind, request)
        if existing is not None and not _run_matches_request(existing, kind, request):
            # The run identifier is already owned by another immutable receipt. Its
            # output directory may share this request's deterministic path, so leave it
            # untouched; the adapter's create-exclusive step prevents new files there.
            return None
        if existing is not None and existing.status == "completed":
            if kind in {AdapterKind.PROP_MESH, AdapterKind.PROP_TURNTABLE} or _asset_matches_request(asset, kind, request):
                return existing
            # A completed receipt without its registered Asset is inconsistent. Repair it
            # below after removing the staged deliverable.
        elif existing is not None:
            return existing
        elif _asset_matches_request(asset, kind, request):
            recovered = _recover_completed_asset_run(store, job, kind, request, asset)
            if recovered is not None:
                store.save(recovered, expected_version=0)
                return recovered

        staged_asset_paths = [
            *_asset_output_paths(root, kind, request),
            *(_asset_directory_files(root, kind, request) if asset is None else []),
        ]
        if status == "cancelled":
            _quarantine_files(root, run_id, staged_asset_paths)
        else:
            _discard_files(root, staged_asset_paths)
        run = _terminal_generation_run(store, job, kind, request, status, existing)
        if existing is None:
            store.save(run, expected_version=0)
        else:
            store.save(run, expected_version=token or 0)
        return run


def _persist_prop_reference_success(
    store: ProjectStore, job: Job, request: PropReferenceRequest, result: ImageResult,
) -> Asset:
    if not isinstance(request, PropReferenceRequest) or not isinstance(result, ImageResult):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "prop reference result type does not match its request", job)
    image_request = PropImageRequest.model_validate(request.image_request.model_dump(mode="python"))
    run_id, asset_id = image_request.run_id, image_request.asset_id
    expected_dir = f"props/references/{asset_id}/{run_id}/"
    if (
        (job.run_id, job.target_id, job.shot_id, job.episode_id) != (run_id, asset_id, None, None)
        or result.generation_run.run_id != run_id
        or result.generation_run.status != "completed"
        or result.generation_run.tool != "comfyui"
        or len(result.image_paths) != 1
        or not result.image_paths[0].startswith(expected_dir)
    ):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "prop reference result does not match its project job", job)
    root = store._root
    image_path = result.image_paths[0]
    _validate_relative_path(image_path, "prop reference output path")
    _reject_symlink(root, image_path)
    try:
        image_data = root.read_bytes(image_path)
        image = _inspect_still(image_data, max_side=4096, allowed_modes={"RGB", "RGBA"})
    except (OSError, ValueError) as exc:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"prop reference output is invalid: {exc}", job, exc) from exc
    if image.width != image_request.width or image.height != image_request.height:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "prop reference dimensions differ from the request", job)
    image_hash = hashlib.sha256(image_data).hexdigest()
    generation = _copy_generation_run(result.generation_run)
    output_paths = list(dict.fromkeys([*generation.output_paths, *result.image_paths]))
    generation = generation.model_copy(update={
        "output_paths": output_paths,
        "output_hashes": _hash_output_paths(root, output_paths),
        "settings": {
            **generation.settings,
            "prop_subject": request.subject,
            "prop_profile": request.profile,
            "prop_prompt": image_request.prompt,
        },
    })
    recovery_receipt = (PurePosixPath(image_path).parent / "generation-run.json").as_posix()
    _validate_relative_path(recovery_receipt, "prop reference recovery receipt path")
    _reject_symlink(root, recovery_receipt)
    recovery_data = (generation.model_dump_json(indent=2) + "\n").encode("utf-8")
    recovery_sha256 = hashlib.sha256(recovery_data).hexdigest()
    root.write_bytes(recovery_receipt, recovery_data)
    if hashlib.sha256(root.read_bytes(recovery_receipt)).hexdigest() != recovery_sha256:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "prop reference recovery receipt changed while staging", job)
    model_licenses = _reference_model_license(image_request)
    with store.command():
        _require_new_asset(store, asset_id)
        asset = register_asset_record(
            store,
            file_path=image_path,
            asset_id=asset_id,
            asset_type="reference",
            generated=True,
            provider="comfyui-z-image",
            license="Apache-2.0",
            model_or_voice_license=model_licenses,
            reuse_scope="project",
            expected_version=request.expected_version,
            expected_checksum=image_hash,
        )
        if (
            hashlib.sha256(root.read_bytes(image_path)).hexdigest() != asset.checksum
            or _hash_output_paths(root, output_paths) != generation.output_hashes
        ):
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "prop reference outputs changed during Asset publication", job)
        store.save(generation, expected_version=0)
    return asset


def _persist_prop_mesh_success(
    store: ProjectStore, job: Job, request: TrellisMeshRequest, result: TrellisResult,
) -> GenerationRun:
    if not isinstance(request, TrellisMeshRequest) or not isinstance(result, TrellisResult):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS result type does not match its request", job)
    if (result.run_id, job.run_id, job.target_id) != (request.run_id, request.run_id, request.run_id):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS result run id does not match its project job", job)
    _require_job_target(job, request.run_id, request.run_id)
    _reference, _reference_run, reference_path, reference_hash = _load_generated_prop_reference(
        store, request.reference_asset_id,
    )
    if reference_path != request.reference_path or reference_hash != request.reference_sha256:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS source reference changed before persistence", job)
    run_dir = f"props/meshes/{request.run_id}"
    mesh_path = f"{run_dir}/mesh.glb"
    if result.mesh_path != mesh_path or result.mesh_sha256 not in result.output_hashes.values():
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS mesh receipt path or hash is invalid", job)
    root = store._root
    _verify_result_outputs(root, result.output_paths, result.output_hashes, job)
    target_faces = _MESH_DETAIL[request.detail][0]
    try:
        info = inspect_glb(root.resolve(mesh_path), require_mesh_texture=True, target_face_num=target_faces)
    except (GltfError, OSError, ValueError) as exc:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"TRELLIS GLB failed the shared validator: {exc}", job, exc) from exc
    if info.face_count < 1:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS mesh has no faces", job)
    try:
        metadata = _json_object(root.read_bytes(result.metadata_path), "TRELLIS metadata")
    except (OSError, ValueError) as exc:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"TRELLIS metadata is invalid: {exc}", job, exc) from exc
    if (
        metadata.get("reference_asset_id") != request.reference_asset_id
        or metadata.get("reference_sha256") != request.reference_sha256
        or metadata.get("detail") != request.detail
        or metadata.get("seed") != request.seed
    ):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS metadata does not match its request", job)
    generation = GenerationRun(
        run_id=request.run_id,
        tool="comfyui-trellis2",
        tool_version=result.tool_version,
        invocation=result.invocation,
        seed=request.seed,
        settings={**result.settings, "reference_asset_id": request.reference_asset_id},
        input_paths=list(result.input_paths),
        output_paths=list(result.output_paths),
        output_hashes=dict(result.output_hashes),
        log_path=result.log_path,
        status="completed",
        resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
    )
    with store.command():
        _require_new_run(store, request.run_id)
        _require_job_target(job, request.run_id, request.run_id)
        store.save(generation, expected_version=0)
    return generation


def _persist_prop_turntable_success(
    store: ProjectStore, job: Job, request: TurntableRequest, result: TurntableResult,
) -> GenerationRun:
    if not isinstance(request, TurntableRequest) or not isinstance(result, TurntableResult):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "turntable result type does not match its request", job)
    if (job.run_id, job.target_id, job.shot_id, job.episode_id) != (
        request.turntable_run_id, request.turntable_run_id, None, None,
    ):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "turntable job id does not match the immutable run", job)
    mesh_run, _mesh_path, mesh_hash, _metadata = _load_completed_mesh_run(store, request.mesh_run_id)
    if request.mesh_sha256 != mesh_hash:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "turntable mesh hash differs from its mesh run", job)
    _run, _sidecar, sheet_hash = _load_completed_turntable(
        store,
        mesh_run_id=request.mesh_run_id,
        turntable_run_id=request.turntable_run_id,
        expected_mesh_hash=mesh_hash,
        result=result,
    )
    if result.generation_run.run_id != request.turntable_run_id or result.image_sha256 != sheet_hash:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "turntable output does not match its immutable sidecar", job)
    generation = _copy_generation_run(result.generation_run)
    root = store._root
    _verify_result_outputs(root, generation.output_paths, generation.output_hashes, job)
    with store.command():
        _require_new_run(store, request.turntable_run_id)
        _require_job_target(job, request.turntable_run_id, request.turntable_run_id)
        store.save(generation, expected_version=0)
    return generation


def _persist_surface_maps_success(
    store: ProjectStore, job: Job, request: MatFuseRequest, result: MatFuseResult,
) -> Asset:
    if not isinstance(request, MatFuseRequest) or not isinstance(result, MatFuseResult):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "MatFuse result type does not match its request", job)
    if (
        (result.material_id, result.run_id, job.target_id, job.run_id)
        != (request.material_id, request.run_id, request.material_id, request.run_id)
        or job.shot_id is not None or job.episode_id is not None
        or result.prompt != request.prompt or result.seed != request.seed
        or set(result.map_paths) != set(_MATERIAL_ROLES)
        or set(result.map_hashes) != set(_MATERIAL_ROLES)
    ):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "MatFuse result does not match its project job", job)
    root = store._root
    run_dir = f"props/surface-maps/{request.material_id}/{request.run_id}"
    expected_paths = {role: f"{run_dir}/{role}.png" for role in _MATERIAL_ROLES}
    if result.map_paths != expected_paths:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "MatFuse output paths do not match their run", job)
    source_maps: dict[str, bytes] = {}
    for role in _MATERIAL_ROLES:
        path = result.map_paths[role]
        _reject_symlink(root, path)
        try:
            data = root.read_bytes(path)
            image = _inspect_still(data, max_side=256, allowed_modes={"RGB"})
        except (OSError, ValueError) as exc:
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse {role} map is invalid: {exc}", job, exc) from exc
        if image.format != "PNG" or image.size != (256, 256):
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse {role} map must be a 256 by 256 RGB PNG", job)
        if hashlib.sha256(data).hexdigest() != result.map_hashes[role]:
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse {role} map checksum changed", job)
        source_maps[role] = data
    _verify_matfuse_receipts(root, result, job)
    asset_dir = f"assets/materials/{request.material_id}"
    manifest_path = f"{asset_dir}/material.json"
    manifest_data: dict[str, Any] = {
        "schema_version": 1,
        "maps": {
            role: {
                "path": result.map_paths[role],
                "sha256": hashlib.sha256(source_maps[role]).hexdigest(),
            }
            for role in _MATERIAL_ROLES
        },
        "size": 256,
        "prompt": request.prompt,
        "seed": request.seed,
        "run_id": request.run_id,
    }
    manifest_bytes = (json.dumps(manifest_data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    try:
        manifest = MaterialManifest.model_validate(manifest_data)
    except ValidationError as exc:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse manifest is invalid: {exc}", job, exc) from exc
    map_asset_paths = [manifest.maps[role].path for role in _MATERIAL_ROLES]
    generation_paths = list(dict.fromkeys([
        *result.map_paths.values(), result.request_path, result.result_path,
        f"{run_dir}/pin-manifest.json", result.log_path,
        manifest_path, *map_asset_paths,
    ]))
    with store.command():
        _require_new_asset(store, request.material_id)
        _require_new_run(store, request.run_id)
        asset_target = root.resolve(manifest_path)
        if asset_target.exists():
            raise _invalid(f"material registration destination already exists: {manifest_path}")
        root.make_dir(asset_dir)
        root.write_bytes(manifest_path, manifest_bytes)
        asset = register_asset_record(
            store,
            file_path=manifest_path,
            asset_id=request.material_id,
            asset_type="material",
            generated=True,
            provider="matfuse",
            license="unverified-generated-output",
            model_or_voice_license=_MATFUSE_MODEL_LICENSE,
            reuse_scope="project",
            expected_version=0,
            expected_checksum=hashlib.sha256(manifest_bytes).hexdigest(),
        )
        generation = GenerationRun(
            run_id=request.run_id,
            tool="matfuse",
            tool_version="pinned-local-worker",
            invocation=request.prompt,
            seed=request.seed,
            settings={
                "prompt": request.prompt,
                "steps": 50,
                "guidance": 4.0,
                "size": 256,
                "material_id": request.material_id,
                **{f"timing_{name}": float(value) for name, value in result.timings.items()},
                "vram_peak_mib": float(result.vram_peak_mib),
            },
            input_paths=[],
            output_paths=generation_paths,
            output_hashes=_hash_output_paths(root, generation_paths),
            log_path=result.log_path,
            status="completed",
            resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
        )
        store.save(generation, expected_version=0)
    return asset


def _effective_trellis(settings: Settings, detail: str) -> tuple[float, float, float]:
    policy = settings.trellis
    if not policy.enabled:
        raise PropSetupError("trellis is disabled; set [trellis] enabled = true")
    reservations = (policy.required_vram_gb, policy.required_ram_gb, policy.required_disk_gb)
    if any(item is None or detail not in item for item in reservations):
        raise PropSetupError("TRELLIS requires explicit VRAM/RAM/disk reservations for the requested detail level")
    values = tuple(float(item[detail]) for item in reservations if item is not None)
    if len(values) != 3 or any(not math.isfinite(value) or value <= 0 for value in values):
        raise PropSetupError("TRELLIS reservations must be finite positive numbers")
    if policy.comfyui_root is None or policy.python_exe is None or policy.rembg_model_path is None:
        raise PropSetupError("TRELLIS requires comfyui_root, python_exe, and rembg_model_path")
    return values[0], values[1], values[2]


def _effective_matfuse(settings: Settings) -> tuple[float, float, float]:
    policy = settings.matfuse
    if not policy.enabled:
        raise PropSetupError("matfuse is disabled; set [matfuse] enabled = true")
    values = (policy.required_vram_gb, policy.required_ram_gb, policy.required_disk_gb)
    if any(value is None for value in values):
        raise PropSetupError("MatFuse requires explicit VRAM/RAM/disk reservations")
    result = tuple(float(value) for value in values if value is not None)
    if len(result) != 3 or any(not math.isfinite(value) or value <= 0 for value in result):
        raise PropSetupError("MatFuse reservations must be finite positive numbers")
    if policy.python_exe is None or policy.model_dir is None or policy.clip_dir is None:
        raise PropSetupError("MatFuse requires python_exe, model_dir, and clip_dir")
    return result[0], result[1], result[2]


def _validate_turntable_settings(settings: Settings) -> None:
    if not settings.binaries.blender_exe.is_absolute():
        raise PropSetupError("Blender executable path must be absolute")


def _reference_model_license(request: PropImageRequest) -> str:
    components: list[str] = []
    for pin in request.models:
        if pin.role == "diffusion":
            continue
        label = {
            "text_encoder": "Z-Image text encoder",
            "vae": "Z-Image VAE",
            "lora": "RealGen LoRA",
        }.get(pin.role, f"Z-Image {pin.role}")
        components.append(f"{label} ({pin.license_id})")
    return "; ".join(components)


def _load_generated_prop_reference(
    store: ProjectStore,
    asset_id: str,
) -> tuple[Asset, GenerationRun, str, str]:
    try:
        asset = store.load(Asset, asset_id)
    except RecordNotFound:
        raise
    if (
        not asset.generated or asset.provider != "comfyui-z-image"
        or asset.type not in {"reference", "image"}
        or not asset.file_path or not asset.checksum or not _SHA256.fullmatch(asset.checksum)
    ):
        raise _invalid(f"Asset {asset_id!r} was not generated by generate_prop_reference")
    parts = PurePosixPath(asset.file_path).parts
    if len(parts) < 5 or parts[:3] != ("props", "references", asset_id) or not _RUN_ID.fullmatch(parts[3]):
        raise _invalid(f"Asset {asset_id!r} does not use the generated prop reference path")
    run_id = parts[3]
    try:
        generation = store.load(GenerationRun, run_id)
    except RecordNotFound as exc:
        raise _invalid(f"prop reference Asset {asset_id!r} has no GenerationRun", cause=exc) from exc
    if generation.status != "completed":
        _raise_for_pending_prop_output(
            store, kind="prop_reference", target_id=asset_id,
            run_id=run_id,
            output_label=f"prop reference {asset_id!r}",
        )
    if (
        generation.status != "completed" or generation.tool != "comfyui"
        or asset.file_path not in generation.output_paths
        or generation.output_hashes.get(asset.file_path) != asset.checksum
    ):
        raise _invalid(f"prop reference Asset {asset_id!r} does not match a completed GenerationRun")
    root = store._root
    _reject_symlink(root, asset.file_path)
    try:
        image_data = root.read_bytes(asset.file_path)
        _inspect_still(image_data, max_side=4096, allowed_modes={"RGB", "RGBA"})
    except (OSError, ValueError) as exc:
        raise _invalid(f"prop reference Asset {asset_id!r} is not a valid RGB/RGBA still: {exc}", cause=exc) from exc
    digest = hashlib.sha256(image_data).hexdigest()
    if digest != asset.checksum:
        raise _invalid(f"prop reference Asset {asset_id!r} checksum changed")
    return asset, generation, asset.file_path, digest


def _load_prop_reference_for_read(
    store: ProjectStore,
    asset_id: str,
) -> tuple[Asset, GenerationRun, str, bytes, str]:
    asset, generation, path, digest = _load_generated_prop_reference(store, asset_id)
    data = store._root.read_bytes(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise _invalid(f"prop reference Asset {asset_id!r} checksum changed")
    image = _inspect_still(data, max_side=4096, allowed_modes={"RGB", "RGBA"})
    mime_type = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(image.format)
    if mime_type is None:
        raise _invalid(f"prop reference Asset {asset_id!r} has unsupported image format {image.format!r}")
    return asset, generation, path, data, mime_type


def _load_completed_mesh_run(
    store: ProjectStore,
    run_id: str,
) -> tuple[GenerationRun, str, str, dict[str, Any]]:
    try:
        generation = store.load(GenerationRun, run_id)
    except RecordNotFound:
        raise
    if generation.tool != "comfyui-trellis2" or generation.status != "completed":
        raise _invalid(f"mesh run {run_id!r} is not a completed TRELLIS run")
    expected_path = f"props/meshes/{run_id}/mesh.glb"
    if expected_path not in generation.output_paths:
        raise _invalid(f"mesh run {run_id!r} does not declare mesh.glb")
    digest = generation.output_hashes.get(expected_path)
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise _invalid(f"mesh run {run_id!r} has no valid mesh hash")
    root = store._root
    _reject_symlink(root, expected_path)
    try:
        mesh_bytes = root.read_bytes(expected_path)
        if hashlib.sha256(mesh_bytes).hexdigest() != digest:
            raise ValueError("mesh hash differs from the completed run receipt")
        target = generation.settings.get("target_face_num")
        if type(target) is not int or target <= 0:
            detail = generation.settings.get("detail")
            target = _MESH_DETAIL.get(detail, (0, 0))[0]
        if target <= 0:
            raise ValueError("mesh run has no valid target_face_num")
        inspect_glb(mesh_bytes, require_mesh_texture=True, target_face_num=target)
        metadata_path = f"props/meshes/{run_id}/metadata.json"
        metadata_bytes = root.read_bytes(metadata_path)
        metadata = _json_object(metadata_bytes, "TRELLIS metadata")
    except (OSError, GltfError, ValueError) as exc:
        raise _invalid(f"mesh run {run_id!r} is invalid or changed: {exc}", cause=exc) from exc
    if (
        metadata.get("run_id") != run_id
        or metadata.get("status") != "completed"
        or generation.output_hashes.get(metadata_path) != hashlib.sha256(metadata_bytes).hexdigest()
        or metadata.get("reference_asset_id") != generation.settings.get("reference_asset_id")
        or metadata.get("detail") != generation.settings.get("detail")
        or metadata.get("seed") != generation.seed
    ):
        raise _invalid(f"mesh run {run_id!r} metadata does not match its GenerationRun")
    return generation, expected_path, digest, metadata


def _load_completed_turntable(
    store: ProjectStore,
    *,
    mesh_run_id: str,
    turntable_run_id: str,
    expected_mesh_hash: str,
    result: TurntableResult | None = None,
) -> tuple[GenerationRun, dict[str, Any], str]:
    try:
        generation = (
            result.generation_run if result is not None
            else store.load(GenerationRun, turntable_run_id)
        )
    except RecordNotFound:
        raise
    sheet_path = f"props/meshes/{mesh_run_id}/turntables/{turntable_run_id}/turntable.png"
    sidecar_path = f"props/meshes/{mesh_run_id}/turntables/{turntable_run_id}/turntable.json"
    if (
        generation.run_id != turntable_run_id or generation.tool != "blender"
        or generation.status != "completed" or sheet_path not in generation.output_paths
        or sidecar_path not in generation.output_paths
    ):
        raise _invalid(f"turntable run {turntable_run_id!r} has no matching completed receipt")
    root = store._root
    _reject_symlink(root, sheet_path)
    _reject_symlink(root, sidecar_path)
    try:
        sidecar_bytes = root.read_bytes(sidecar_path)
        sidecar = _json_object(sidecar_bytes, "turntable sidecar")
        sheet = root.read_bytes(sheet_path)
        image = _inspect_still(sheet, max_side=1024, allowed_modes={"RGB", "RGBA"})
    except (OSError, ValueError) as exc:
        raise _invalid(f"turntable run {turntable_run_id!r} artifacts are invalid: {exc}", cause=exc) from exc
    sheet_hash = hashlib.sha256(sheet).hexdigest()
    sidecar_hash = hashlib.sha256(sidecar_bytes).hexdigest()
    if (
        image.format != "PNG" or image.size != TURN_TABLE_SHEET_SIZE
        or generation.output_hashes.get(sheet_path) != sheet_hash
        or generation.output_hashes.get(sidecar_path) != sidecar_hash
        or (result is not None and (result.image_sha256 != sheet_hash or result.sidecar_sha256 != sidecar_hash))
        or sidecar.get("mesh_run_id") != mesh_run_id
        or sidecar.get("mesh_sha256") != expected_mesh_hash
        or sidecar.get("sheet_sha256") != sheet_hash
        or sidecar.get("yaw_order") != list(TURN_TABLE_YAW_ORDER)
        or sidecar.get("camera") not in (turntable_camera_settings(), legacy_turntable_camera_settings())
        or sidecar.get("engine") != "BLENDER_EEVEE"
        or sidecar.get("resolution") != list(TURN_TABLE_SHEET_SIZE)
    ):
        raise _invalid(f"turntable run {turntable_run_id!r} sidecar or hashes do not match the mesh")
    return generation, sidecar, sheet_hash


def _verify_result_outputs(
    root: Any,
    paths: tuple[str, ...] | list[str],
    hashes: Mapping[str, str],
    job: Job,
) -> None:
    if set(hashes) - set(paths):
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, "result hashes name undeclared output paths", job)
    for relative in paths:
        _validate_relative_path(relative, "adapter output path")
        _reject_symlink(root, relative)
        try:
            data = root.read_bytes(relative)
        except OSError as exc:
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"adapter output is missing: {relative}", job, exc) from exc
        expected = hashes.get(relative)
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"adapter output hash changed: {relative}", job)


def _verify_matfuse_receipts(root: Any, result: MatFuseResult, job: Job) -> None:
    for relative in (result.request_path, result.result_path, result.log_path,
                     f"props/surface-maps/{result.material_id}/{result.run_id}/pin-manifest.json"):
        _validate_relative_path(relative, "MatFuse receipt path")
        if not root.resolve(relative).is_file():
            raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse receipt is missing: {relative}", job)
    try:
        raw_result = _json_object(root.read_bytes(result.result_path), "MatFuse result")
        maps = raw_result.get("maps")
        if not isinstance(maps, dict) or set(maps) != set(_MATERIAL_ROLES):
            raise ValueError("result map roles are incomplete")
        for role in _MATERIAL_ROLES:
            path = maps[role]
            if not isinstance(path, str) or path != result.map_paths[role]:
                raise ValueError(f"{role} result differs from the adapter result")
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise _job_error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse result receipt is invalid: {exc}", job, exc) from exc


def _asset_for_prop_request(store: ProjectStore, kind: Any, request: Any) -> Asset | None:
    from orchestrator.service.runner import AdapterKind

    if kind is AdapterKind.PROP_REFERENCE:
        asset_id = request.image_request.asset_id
    elif kind is AdapterKind.SURFACE_MAPS:
        asset_id = request.material_id
    else:
        return None
    try:
        return store.load(Asset, asset_id)
    except RecordNotFound:
        return None


def _asset_matches_request(asset: Asset | None, kind: Any, request: Any) -> bool:
    from orchestrator.service.runner import AdapterKind

    if asset is None or not asset.generated:
        return False
    if kind is AdapterKind.PROP_REFERENCE:
        image_request = request.image_request
        return (
            asset.asset_id == image_request.asset_id and asset.type == "reference"
            and asset.provider == "comfyui-z-image" and asset.file_path is not None
            and asset.file_path.startswith(f"props/references/{image_request.asset_id}/{image_request.run_id}/")
        )
    if kind is AdapterKind.SURFACE_MAPS:
        return (
            asset.asset_id == request.material_id and asset.type == "material"
            and asset.provider == "matfuse"
            and asset.file_path == f"assets/materials/{request.material_id}/material.json"
        )
    return False


def _recover_completed_asset_run(
    store: ProjectStore,
    job: Job,
    kind: Any,
    request: Any,
    asset: Asset | None,
) -> GenerationRun | None:
    from orchestrator.service.runner import AdapterKind

    if not _asset_matches_request(asset, kind, request) or asset is None:
        return None
    root = store._root
    if kind is AdapterKind.PROP_REFERENCE:
        image_request = request.image_request
        image_path = asset.file_path
        run_prefix = f"props/references/{image_request.asset_id}/{image_request.run_id}/"
        if not image_path or not image_path.startswith(run_prefix):
            return None
        receipt_path = (PurePosixPath(image_path).parent / "generation-run.json").as_posix()
        try:
            _validate_relative_path(receipt_path, "prop reference recovery receipt path")
            _reject_symlink(root, receipt_path)
            if not root.resolve(receipt_path).is_file():
                return None
            generation = GenerationRun.model_validate_json(root.read_text(receipt_path, encoding="utf-8"))
            image_data = root.read_bytes(image_path)
            image = _inspect_still(image_data, max_side=4096, allowed_modes={"RGB", "RGBA"})
            if (
                generation.run_id != image_request.run_id
                or generation.tool != "comfyui"
                or generation.status != "completed"
                or image.size != (image_request.width, image_request.height)
                or hashlib.sha256(image_data).hexdigest() != asset.checksum
                or generation.output_hashes.get(image_path) != asset.checksum
            ):
                return None
        except (OSError, ValidationError, ValueError):
            return None
        try:
            paths = list(dict.fromkeys([*generation.output_paths, image_path]))
            for path in paths:
                _validate_relative_path(path, "prop reference recovery output path")
                _reject_symlink(root, path)
            paths = [path for path in paths if root.resolve(path).is_file()]
        except (JobError, OSError, ValueError):
            return None
        generation = generation.model_copy(update={
            "output_paths": paths,
            "output_hashes": _hash_output_paths(root, paths),
            "settings": {
                **generation.settings,
                "prop_subject": request.subject,
                "prop_profile": request.profile,
                "prop_prompt": image_request.prompt,
            },
            "status": "completed",
        })
        return generation
    if kind is AdapterKind.SURFACE_MAPS:
        try:
            manifest = load_verified_material_manifest(store, request.material_id)
        except JobError:
            return None
        run_dir = f"props/surface-maps/{request.material_id}/{request.run_id}"
        if (
            manifest.run_id != request.run_id
            or manifest.prompt != request.prompt
            or manifest.seed != request.seed
        ):
            return None
        try:
            resolved_run_dir = root.resolve(run_dir).resolve()
            for role in _MATERIAL_ROLES:
                resolved_map_path = root.resolve(manifest.maps[role].path).resolve()
                if (
                    resolved_map_path == resolved_run_dir
                    or not resolved_map_path.is_relative_to(resolved_run_dir)
                ):
                    return None
        except (OSError, ValueError):
            return None
        paths = [
            *[manifest.maps[role].path for role in _MATERIAL_ROLES],
            asset.file_path or "",
            f"{run_dir}/request.json", f"{run_dir}/result.json",
            f"{run_dir}/pin-manifest.json", f"{run_dir}/logs/worker.log",
        ]
        paths = [path for path in paths if path and root.resolve(path).is_file()]
        return GenerationRun(
            run_id=request.run_id,
            tool="matfuse",
            tool_version="pinned-local-worker",
            invocation=request.prompt,
            seed=request.seed,
            settings={"prompt": request.prompt, "steps": 50, "guidance": 4.0, "size": 256,
                      "material_id": request.material_id},
            output_paths=paths,
            output_hashes=_hash_output_paths(root, paths),
            log_path=f"{run_dir}/logs/worker.log" if root.resolve(f"{run_dir}/logs/worker.log").is_file() else None,
            status="completed",
            resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
        )
    return None


def _terminal_generation_run(
    store: ProjectStore,
    job: Job,
    kind: Any,
    request: Any,
    status: str,
    existing: GenerationRun | None,
) -> GenerationRun:
    from orchestrator.service.runner import AdapterKind

    root = store._root
    if existing is not None:
        outputs = [path for path in existing.output_paths if root.resolve(path).is_file()]
        return existing.model_copy(update={
            "status": status,
            "output_paths": outputs,
            "output_hashes": {path: _sha256(root.resolve(path)) for path in outputs
                              if path in existing.output_hashes},
        })
    if kind is AdapterKind.PROP_REFERENCE:
        image_request = request.image_request
        run_id = image_request.run_id
        tool, version, invocation, seed = "comfyui", "unknown", image_request.prompt, image_request.seed
        directory = f"props/references/{image_request.asset_id}/{run_id}"
        settings: dict[str, str | bool | int | float] = {
            "family": image_request.family, "steps": image_request.steps or 0,
            "prop_subject": request.subject, "prop_profile": request.profile,
            "prop_prompt": image_request.prompt,
        }
        log_name = "job.jsonl"
    elif kind is AdapterKind.PROP_MESH:
        run_id = request.run_id
        tool, version, invocation, seed = "comfyui-trellis2", "unknown", "", request.seed
        directory = f"props/meshes/{run_id}"
        settings = {"detail": request.detail, "target_face_num": _MESH_DETAIL[request.detail][0],
                    "reference_asset_id": request.reference_asset_id}
        log_name = "job.jsonl"
    elif kind is AdapterKind.PROP_TURNTABLE:
        run_id = request.turntable_run_id
        tool, version, invocation, seed = "blender", "unknown", "", None
        directory = f"props/meshes/{request.mesh_run_id}/turntables/{run_id}"
        settings = {"mesh_run_id": request.mesh_run_id, "mesh_sha256": request.mesh_sha256,
                    "engine": TURN_TABLE_ENGINE, "yaw_order": "0,90,180,270"}
        log_name = "blender.log"
    elif kind is AdapterKind.SURFACE_MAPS:
        run_id = request.run_id
        tool, version, invocation, seed = "matfuse", "pinned-local-worker", request.prompt, request.seed
        directory = f"props/surface-maps/{request.material_id}/{run_id}"
        settings = {"prompt": request.prompt, "steps": 50, "guidance": 4.0, "size": 256,
                    "material_id": request.material_id}
        log_name = "worker.log"
    else:
        raise ValueError(f"unsupported prop kind {kind!r}")
    outputs = _existing_run_files(root, directory)
    log_path = next((path for path in outputs if path.endswith(log_name)), None)
    return GenerationRun(
        run_id=run_id,
        tool=tool,
        tool_version=version,
        invocation=invocation,
        seed=seed,
        settings=settings,
        output_paths=outputs,
        output_hashes={path: _sha256(root.resolve(path)) for path in outputs},
        log_path=log_path,
        status=status,
        resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
    )


def _asset_output_paths(root: Any, kind: Any, request: Any) -> list[str]:
    from orchestrator.service.runner import AdapterKind

    if kind is AdapterKind.PROP_REFERENCE:
        prefix = f"props/references/{request.image_request.asset_id}/{request.image_request.run_id}"
        return [path for path in _existing_run_files(root, prefix) if Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    if kind is AdapterKind.PROP_MESH:
        path = f"props/meshes/{request.run_id}/mesh.glb"
        return [path] if root.resolve(path).is_file() else []
    if kind is AdapterKind.PROP_TURNTABLE:
        prefix = f"props/meshes/{request.mesh_run_id}/turntables/{request.turntable_run_id}"
        return [path for path in _existing_run_files(root, prefix) if path.endswith(("/turntable.png", "/turntable.json"))]
    if kind is AdapterKind.SURFACE_MAPS:
        prefix = f"props/surface-maps/{request.material_id}/{request.run_id}"
        return [path for path in _existing_run_files(root, prefix) if Path(path).suffix.lower() == ".png"]
    return []


def _asset_directory_files(root: Any, kind: Any, request: Any) -> list[str]:
    """Staged registration files this run wrote before its Asset was saved.

    A surface-maps run writes exactly one file into the asset folder: the material
    manifest, which records the run id. Only that file, and only when it names this run,
    belongs to the job; anything else in the folder is left alone.
    """
    from orchestrator.service.runner import AdapterKind

    if kind is not AdapterKind.SURFACE_MAPS:
        return []
    manifest_path = f"assets/materials/{request.material_id}/material.json"
    target = root.resolve(manifest_path)
    if not target.is_file() or target.is_symlink():
        return []
    try:
        manifest = json.loads(root.read_text(manifest_path, encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(manifest, dict) or manifest.get("run_id") != request.run_id:
        return []
    return [manifest_path]


def _discard_files(root: Any, paths: list[str]) -> None:
    for relative in paths:
        try:
            path = root.resolve(relative)
            if path.is_file() and not path.is_symlink():
                path.unlink()
        except OSError as exc:
            raise JobError(
                JobErrorKind.DISK_EXHAUSTED if getattr(exc, "errno", None) == 28 else JobErrorKind.INTERNAL,
                f"could not discard staged prop output {relative!r}: {exc}", cause=exc,
            ) from exc


def _quarantine_files(root: Any, run_id: str, paths: list[str]) -> None:
    for index, relative in enumerate(paths):
        source = root.resolve(relative)
        if not source.is_file() or source.is_symlink():
            continue
        target_rel = f"props/quarantine/{run_id}/{index:02d}-{source.name}"
        target = root.resolve(target_rel)
        if target.exists():
            raise _invalid(f"prop quarantine destination already exists: {target_rel}")
        root.make_dir(f"props/quarantine/{run_id}")
        try:
            os.replace(source, target)
        except OSError as exc:
            raise JobError(
                JobErrorKind.DISK_EXHAUSTED if getattr(exc, "errno", None) == 28 else JobErrorKind.INTERNAL,
                f"could not quarantine staged prop output {relative!r}: {exc}", cause=exc,
            ) from exc


def _existing_run_files(root: Any, directory: str) -> list[str]:
    base = root.resolve(directory)
    if not base.is_dir():
        return []
    files = []
    for path in base.rglob("*"):
        if path.is_file() and not path.is_symlink():
            relative = path.relative_to(root.path).as_posix()
            root.resolve(relative)
            files.append(relative)
    return sorted(files)


def _request_run_id(kind: Any, request: Any) -> str:
    from orchestrator.service.runner import AdapterKind

    if kind is AdapterKind.PROP_REFERENCE:
        return request.image_request.run_id
    if kind is AdapterKind.PROP_TURNTABLE:
        return request.turntable_run_id
    return request.run_id


def _run_matches_request(generation: GenerationRun, kind: Any, request: Any) -> bool:
    from orchestrator.service.runner import AdapterKind

    if generation.run_id != _request_run_id(kind, request):
        return False
    if kind is AdapterKind.PROP_REFERENCE:
        prefix = f"props/references/{request.image_request.asset_id}/{request.image_request.run_id}/"
        return generation.tool == "comfyui" and any(path.startswith(prefix) for path in generation.output_paths)
    if kind is AdapterKind.PROP_MESH:
        return (
            generation.tool == "comfyui-trellis2"
            and f"props/meshes/{request.run_id}/mesh.glb" in generation.output_paths
        )
    if kind is AdapterKind.PROP_TURNTABLE:
        prefix = f"props/meshes/{request.mesh_run_id}/turntables/{request.turntable_run_id}/"
        return (
            generation.tool == "blender"
            and generation.settings.get("mesh_run_id") in {None, request.mesh_run_id}
            and any(path.startswith(prefix) and path.endswith("/turntable.png") for path in generation.output_paths)
        )
    if kind is AdapterKind.SURFACE_MAPS:
        prefix = f"props/surface-maps/{request.material_id}/{request.run_id}/"
        return generation.tool == "matfuse" and any(path.startswith(prefix) for path in generation.output_paths)
    return False


def _payload_request(payload: Any) -> Any:
    if isinstance(payload, dict):
        try:
            return payload["request"]
        except KeyError as exc:
            raise ValueError("prop adapter payload must contain a request") from exc
    return getattr(payload, "request", payload)


def _validate_adapter_binding(adapter_request: Any, kind: Any, request: Any) -> None:
    from orchestrator.service.runner import AdapterKind

    if kind is AdapterKind.PROP_REFERENCE:
        target_id = request.image_request.asset_id
    elif kind is AdapterKind.PROP_MESH:
        target_id = request.run_id
    elif kind is AdapterKind.PROP_TURNTABLE:
        target_id = request.turntable_run_id
    elif kind is AdapterKind.SURFACE_MAPS:
        target_id = request.material_id
    else:
        raise _invalid(f"unsupported prop adapter kind {kind!r}")
    if (
        getattr(adapter_request, "binding", None) != "project"
        or getattr(adapter_request, "record_id", None) != target_id
        or getattr(adapter_request, "record_version", None) != 0
        or getattr(adapter_request, "episode_id", None) is not None
    ):
        raise _invalid("prop adapter request does not carry the expected project-level target binding")


def _job_target(job: Job, *, run_id: str, target_id: str) -> None:
    if (job.run_id, job.target_id, job.shot_id, job.episode_id) != (run_id, target_id, None, None):
        raise _job_error(JobErrorKind.INVALID_MANIFEST, "prop job project binding does not match its request", job)


def _require_job_target(job: Job, run_id: str, target_id: str) -> None:
    _job_target(job, run_id=run_id, target_id=target_id)


def _require_new_asset(store: ProjectStore, asset_id: str) -> None:
    try:
        current, token = store.load_with_version(Asset, asset_id)
    except RecordNotFound:
        return
    raise VersionConflict(f"assets/registry/{asset_id}", 0, token, current)


def _require_new_run(store: ProjectStore, run_id: str) -> None:
    try:
        current = store.load(GenerationRun, run_id)
    except RecordNotFound:
        return
    raise VersionConflict(f"generation_runs/{run_id}", 0, 1, current)


def _ensure_project_binding(store: ProjectStore, project_id: str) -> None:
    project = store.load(Project)
    if project.project_id != project_id:
        raise PropRequestError(
            f"job project_id {project_id!r} does not match stored Project {project.project_id!r}"
        )


def _load_mesh_request_run(store: ProjectStore, run_id: str) -> GenerationRun:
    run, _path, _digest, _metadata = _load_completed_mesh_run(store, run_id)
    return run


def _validate_relative_path(value: str, label: str) -> None:
    path = PurePosixPath(value) if isinstance(value, str) else None
    if (
        path is None or not value or "\\" in value or ":" in value
        or path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ValueError(f"{label} must be a safe project-relative POSIX path")


def _reject_symlink(root: Any, relative: str) -> None:
    _validate_relative_path(relative, "project path")
    lexical = root.path / relative
    if lexical.is_symlink():
        raise ValueError(f"project path must not be a symlink: {relative}")
    root.resolve(relative)


def _inspect_still(data: bytes, *, max_side: int, allowed_modes: set[str]) -> _ImageFacts:
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError(f"unsupported image format {image.format!r}")
            if image.mode not in allowed_modes:
                raise ValueError(f"unsupported image mode {image.mode!r}")
            if image.width <= 0 or image.height <= 0 or image.width > max_side or image.height > max_side:
                raise ValueError(f"image dimensions must be positive and at most {max_side} pixels per side")
            return _ImageFacts(
                format=image.format or "",
                mode=image.mode,
                width=image.width,
                height=image.height,
            )
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"image could not be decoded: {exc}") from exc


def _json_object(data: bytes, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate key {key!r}")
            value[key] = item
        return value

    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=reject_duplicates,
                           parse_constant=lambda _item: (_ for _ in ()).throw(ValueError("non-finite JSON number")))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _hash_output_paths(root: Any, paths: list[str]) -> dict[str, str]:
    return {path: _sha256(root.resolve(path)) for path in paths if root.resolve(path).is_file()}


def _copy_generation_run(run: GenerationRun) -> GenerationRun:
    return GenerationRun.model_validate(run.model_dump(mode="python"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive_int(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("value must be a positive integer")
    return value


def _validate_resource(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise PropRequestError(f"{name} must be a finite nonnegative number")


def _body(model: type[BaseModel], value: Any) -> Any:
    if isinstance(value, model):
        return value
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        raise PropRequestError(str(exc)) from exc


def _require_safe_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not _RUN_ID.fullmatch(value):
        raise PropRequestError(f"{label} must be a safe id of at most 64 characters")


def _invalid(message: str, *, cause: BaseException | None = None) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message, cause=cause)


def _job_error(
    kind: JobErrorKind,
    message: str,
    job: Job,
    cause: BaseException | None = None,
) -> JobError:
    return JobError(kind, message, job_id=job.job_id, run_id=job.run_id, cause=cause)

