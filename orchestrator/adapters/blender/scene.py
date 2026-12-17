"""Pure, serializable scene descriptions and Blender render planning."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from orchestrator.domain.anomaly import (
    AnomalySpec,
    AppearDisappear,
    DoorOrObjectMovement,
    LightFlicker,
    LinearWalkPath,
    ObjectAppearingDisappearing,
    PartialOcclusion,
    StaticSilhouette,
)
from orchestrator.domain.base import Invalidation
from orchestrator.domain.entities import (
    CAMERA_MOTION_MODEL_SEMVER,
    CameraProfile,
    EnvironmentBinding,
    PBRTextureSet,
)
from orchestrator.domain.seeds import INT32_MAX, derive_seed, jitter

Vec3 = tuple[float, float, float]
RGB = tuple[float, float, float]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class MaterialSpec(_FrozenModel):
    name: str
    color: tuple[float, float, float, float]
    roughness: float = Field(default=0.7, ge=0, le=1)
    surface: Literal["plain", "wood", "fabric", "plaster", "rug", "wood_panel"] = "plain"
    panel_width: float = Field(default=0.18, gt=0)
    seam_width: float = Field(default=0.003, gt=0)
    texture_scale: Vec3 = (1.0, 1.0, 1.0)
    variation: float = Field(default=0.0, ge=0, le=1)
    bump_strength: float = Field(default=0.0, ge=0, le=1)
    emission_strength: float = Field(default=0.0, ge=0)
    metallic: float = Field(default=0.0, ge=0, le=1)
    textures: PBRTextureSet | None = None

    @field_validator("texture_scale")
    @classmethod
    def valid_texture_scale(cls, value: Vec3) -> Vec3:
        if any(not math.isfinite(v) or v <= 0 for v in value):
            raise ValueError("texture_scale must be finite and positive")
        return value

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name must not be empty")
        return value

    @field_validator("color")
    @classmethod
    def valid_color(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        if any(not math.isfinite(c) or not 0 <= c <= 1 for c in value):
            raise ValueError("color channels must be finite and in [0, 1]")
        return value


class KeyframeSpec(_FrozenModel):
    frame: int = Field(ge=1)
    location: Vec3


class VisibilityKeyframeSpec(_FrozenModel):
    frame: int = Field(ge=1)
    visible: bool


class ObjectSpec(_FrozenModel):
    name: str
    kind: Literal["box", "cylinder", "sphere", "cone", "torus"]
    asset_id: str | None = None
    fit_mode: Literal["exact", "contain"] = "exact"
    location: Vec3
    dimensions: Vec3
    material: str | None = None
    rotation: Vec3 = (0.0, 0.0, 0.0)
    bevel: float = Field(default=0.0, ge=0)
    keyframes: tuple[KeyframeSpec, ...] = ()
    visibility_keyframes: tuple[VisibilityKeyframeSpec, ...] = ()

    @field_validator("name")
    @classmethod
    def nonempty_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name must not be empty")
        return value

    @field_validator("material")
    @classmethod
    def nonempty_material(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("material must not be empty")
        return value

    @field_validator("dimensions")
    @classmethod
    def positive_dimensions(cls, value: Vec3) -> Vec3:
        if any(not math.isfinite(v) or v <= 0 for v in value):
            raise ValueError("dimensions must be finite and strictly positive")
        return value

    @field_validator("asset_id")
    @classmethod
    def nonempty_asset_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("asset_id must not be empty")
        return value

    @model_validator(mode="after")
    def unique_keyframes(self) -> ObjectSpec:
        frames = [item.frame for item in self.keyframes]
        if len(frames) != len(set(frames)):
            raise ValueError("duplicate keyframe frame")
        visibility_frames = [item.frame for item in self.visibility_keyframes]
        if len(visibility_frames) != len(set(visibility_frames)):
            raise ValueError("duplicate visibility keyframe frame")
        return self


class LightEnergyKeyframeSpec(_FrozenModel):
    frame: int = Field(ge=1)
    energy: float = Field(ge=0)


class LightSpec(_FrozenModel):
    name: str
    location: Vec3
    energy: float = Field(ge=0)
    color: RGB
    size: float = Field(default=1.1, gt=0)
    energy_keyframes: tuple[LightEnergyKeyframeSpec, ...] = ()
    kind: Literal["area", "point"] = "area"
    target: Vec3 | None = None

    @field_validator("name")
    @classmethod
    def nonempty_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name must not be empty")
        return value

    @field_validator("color")
    @classmethod
    def valid_color(cls, value: RGB) -> RGB:
        if any(not math.isfinite(c) or not 0 <= c <= 1 for c in value):
            raise ValueError("color channels must be finite and in [0, 1]")
        return value

    @model_validator(mode="after")
    def unique_energy_frames(self) -> LightSpec:
        frames = [item.frame for item in self.energy_keyframes]
        if len(frames) != len(set(frames)):
            raise ValueError("duplicate light energy keyframe frame")
        if self.target is not None and math.dist(self.location, self.target) <= 1e-9:
            raise ValueError("light location and target must not coincide")
        return self


class CameraKeyframeSpec(_FrozenModel):
    frame: int = Field(ge=1)
    location: Vec3
    target: Vec3

    @model_validator(mode="after")
    def camera_looks_somewhere(self) -> CameraKeyframeSpec:
        if math.dist(self.location, self.target) <= 1e-9:
            raise ValueError("camera keyframe location and target must not coincide")
        return self


class SceneSpec(_FrozenModel):
    materials: tuple[MaterialSpec, ...]
    objects: tuple[ObjectSpec, ...]
    lights: tuple[LightSpec, ...]
    camera_location: Vec3 | None = None
    camera_target: Vec3
    camera_keyframes: tuple[CameraKeyframeSpec, ...] = ()
    world_strength: float | None = Field(default=None, ge=0)
    environment: EnvironmentBinding | None = None

    @model_validator(mode="after")
    def validate_scene(self) -> SceneSpec:
        material_names = [m.name for m in self.materials]
        if len(material_names) != len(set(material_names)):
            raise ValueError("material names must be unique")
        known = set(material_names)
        if self.environment is not None and self.environment.asset_id in {obj.asset_id for obj in self.objects if obj.asset_id is not None} | {asset_id for material in self.materials if material.textures is not None for asset_id in material.textures.maps.values()}:
            raise ValueError("environment asset id must not overlap geometry or material map assets")
        for obj in self.objects:
            if obj.material is None and obj.asset_id is not None:
                continue
            if obj.material not in known:
                raise ValueError(
                    f"object {obj.name!r} references unknown material {obj.material!r}"
                )
        names = [o.name for o in self.objects] + [light.name for light in self.lights]
        if len(names) != len(set(names)):
            raise ValueError("object and light names must be globally unique")
        if self.camera_location is not None and math.dist(self.camera_location, self.camera_target) <= 1e-9:
            raise ValueError("camera location and target must not coincide")
        camera_frames = [item.frame for item in self.camera_keyframes]
        if len(camera_frames) != len(set(camera_frames)):
            raise ValueError("duplicate camera keyframe frame")
        return self


class SurfaceDetailBinding(_FrozenModel):
    """Contained MatFuse maps that a placed model may overlay on its own UVs."""

    normal_path: str
    normal_sha256: str
    roughness_path: str
    roughness_sha256: str
    strength: float = Field(default=0.35, ge=0, le=1)
    #: The material Asset these maps came from, kept with the scene so its credits do
    #: not depend on the Location's current placement. None only in older scenes.
    material_asset_id: str | None = None

    @field_validator("normal_path", "roughness_path")
    @classmethod
    def _nonempty_map_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("surface-detail map paths must not be empty")
        return value

    @field_validator("normal_sha256", "roughness_sha256")
    @classmethod
    def _valid_map_sha256(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("surface-detail map checksums must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("material_asset_id")
    @classmethod
    def _nonempty_material_asset_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("surface-detail material_asset_id must not be empty")
        return value

    @field_validator("strength", mode="before")
    @classmethod
    def _strict_strength(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("surface-detail strength must be a number between 0 and 1")
        return value


class AssetBinding(_FrozenModel):
    """Project-local identity needed to bind a scene asset to its immutable bytes."""

    asset_id: str
    file_path: str
    checksum: str
    front_yaw_deg: Literal[0, 90, 180, 270] | None = None
    surface_detail: SurfaceDetailBinding | None = None

    @field_validator("asset_id", "file_path")
    @classmethod
    def nonempty_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("asset binding identity fields must not be empty")
        return value

    @field_validator("checksum")
    @classmethod
    def valid_checksum(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("asset binding checksum must be 64 lowercase hexadecimal characters")
        return value


def placement_binding_key(asset_id: str, object_name: str) -> str:
    """Key a placement-specific binding when one mesh has different surface maps."""
    if not asset_id or not object_name:
        raise ValueError("placement binding identity must be nonempty")
    return f"{asset_id}::placement::{object_name}"


class LocationStructureBinding(_FrozenModel):
    """Hash-verified structure output for one exact Location build version."""

    blend_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    location_id: str = Field(min_length=1)
    location_version: int = Field(ge=1)
    build_run_id: str = Field(min_length=1)


class RenderRequest(_FrozenModel):
    shot_id: str
    shot_version: int = Field(ge=1)
    run_id: str
    degrade_seed: int = Field(ge=0)
    motion_seed: int = Field(default=0, ge=0)
    motion_model_semver: str = CAMERA_MOTION_MODEL_SEMVER
    camera_motion: Literal["locked", "handheld"] | None = None
    duration_sec: float = Field(gt=0)
    master_resolution: tuple[StrictInt, StrictInt] = (1280, 960)
    camera_profile: CameraProfile
    scene: SceneSpec
    location_structure: LocationStructureBinding | None = None
    location_material_overrides: dict[str, PBRTextureSet] = Field(default_factory=dict)
    scene_blend_path: str | None = None
    scene_blend_sha256: str | None = None
    asset_bindings: dict[str, AssetBinding] = Field(default_factory=dict)
    event_sec: float | None = Field(default=None, ge=0)
    anomaly: AnomalySpec | None = None
    anomaly_precomposed: bool = False
    mode: Literal["master", "preview"] = "master"
    engine: Literal["eevee", "cycles"] = "eevee"
    samples: int = Field(default=32, ge=1)
    gpu_device: str = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"

    @field_validator("shot_id", "run_id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("IDs must match [A-Za-z0-9_-]+")
        return value

    @field_validator("duration_sec")
    @classmethod
    def finite_duration(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("duration_sec must be finite and positive")
        return value

    @field_validator("gpu_device")
    @classmethod
    def nonempty_gpu(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("gpu_device must not be empty")
        return value

    @field_validator("motion_model_semver")
    @classmethod
    def valid_motion_model_semver(cls, value: str) -> str:
        parts = value.split(".")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            raise ValueError("motion_model_semver must be MAJOR.MINOR.PATCH")
        return value

    @field_validator("master_resolution")
    @classmethod
    def valid_master_resolution(cls, value: tuple[int, int]) -> tuple[int, int]:
        width, height = value
        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or not isinstance(height, int)
            or isinstance(height, bool)
            or width < 1280
            or height < 960
            or width * 3 != height * 4
        ):
            raise ValueError("master_resolution must be positive 4:3 and at least 1280x960")
        return value

    @model_validator(mode="after")
    def event_matches_anomaly(self) -> RenderRequest:
        if self.event_sec is not None and (
            not math.isfinite(self.event_sec) or self.event_sec > self.duration_sec
        ):
            raise ValueError("event_sec must be finite and within duration_sec")
        if self.anomaly is not None and self.event_sec is None:
            raise ValueError("event_sec is required when anomaly is specified")
        if self.anomaly_precomposed and self.anomaly is None:
            raise ValueError("anomaly_precomposed requires an anomaly")
        return self


_CAMERA_SENSOR_WIDTH_MM = 36.0

# UNMEASURED PLACEHOLDERS: drift bounds and axial damping for a standing handheld operator.
_HANDHELD_MAX_POSITIONAL_DRIFT_M = 0.025
_HANDHELD_AXIAL_DRIFT_SCALE = 0.4
_HANDHELD_MAX_YAW_DEGREES = 0.35
_HANDHELD_MAX_PITCH_DEGREES = 0.25
_HANDHELD_KEYFRAME_INTERVAL_SECONDS = (2.0, 4.0)


def build_scene_plan(request: RenderRequest) -> dict[str, object]:
    """Build one deterministic worker payload; animation is expressed as keyframes."""
    profile = request.camera_profile
    if profile.camera_mode not in ("cctv", "non_cctv"):
        raise ValueError(f"unsupported camera_mode: {profile.camera_mode!r}")
    if request.camera_motion == "handheld" and profile.camera_mode == "cctv":
        raise ValueError(
            "camera_motion='handheld' requires a non_cctv CameraProfile; fixed-mount "
            "cctv cameras cannot be handheld"
        )
    if request.scene.camera_keyframes:
        if profile.camera_mode == "cctv":
            raise ValueError("fixed-mount ('cctv') camera profiles cannot receive camera motion keyframes")
        raise ValueError(
            "handheld camera keyframes are profile-derived; caller-supplied camera keyframes are unsupported"
        )
    if request.location_structure is None:
        raise ValueError("Location has no successful structure build for its current version; run build_location first")
    if (request.scene_blend_path is None) != (request.scene_blend_sha256 is None):
        raise ValueError("scene_blend_path and scene_blend_sha256 must be supplied together")
    if request.scene_blend_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", request.scene_blend_sha256):
        raise ValueError("scene_blend_sha256 must be a lowercase SHA-256 digest")
    width, height = (640, 480) if request.mode == "preview" else request.master_resolution
    camera = _rebuild_camera_fields(profile)
    resolved_position = _resolved_camera_position(request, camera)
    resolved_target = _resolved_camera_target(request)
    if (
        camera["camera_position"] is not None
        and math.dist(resolved_position, resolved_target) <= 1e-9
    ):
        raise ValueError("camera_position override must not coincide with scene camera target")
    if math.dist(resolved_position, resolved_target) <= 1e-9:
        raise ValueError("camera position and camera target must not coincide")
    validate_camera_placement(request)
    frame_end = 1 if request.mode == "preview" else max(1, math.ceil(request.duration_sec * 60))
    scene_data = _scene_payload(request, camera)
    if profile.camera_mode == "non_cctv" and request.camera_motion != "locked":
        scene_data["camera_keyframes"] = [
            keyframe.model_dump(mode="json")
            for keyframe in _handheld_camera_keyframes(request, camera, frame_end)
        ]
    plan: dict[str, object] = {
        "schema_version": 1,
        "shot_id": request.shot_id,
        "shot_version": request.shot_version,
        "run_id": request.run_id,
        "seed": derive_seed(request.shot_id, request.degrade_seed, "blender", INT32_MAX),
        "engine": "workbench" if request.mode == "preview" else request.engine,
        "mode": request.mode,
        "width": width,
        "height": height,
        "fps": 60,
        "frame_start": 1,
        "frame_end": frame_end,
        "samples": 1 if request.mode == "preview" else request.samples,
        "gpu_device": request.gpu_device,
        "scene": scene_data,
        "camera": camera,
        "location_structure": request.location_structure.model_dump(mode="json"),
    }
    # Keep legacy plans byte-identical when camera_motion is unset. Explicit choices
    # are plan inputs even when 'locked' produces the same static camera as a CCTV profile.
    if request.camera_motion is not None:
        plan["camera_motion"] = request.camera_motion
    location_overrides: dict[str, object] = {}
    for material_name, texture_set in sorted(request.location_material_overrides.items()):
        textures = texture_set.model_dump(mode="json")
        bindings = {}
        for role, asset_id in textures["maps"].items():
            binding = request.asset_bindings.get(asset_id)
            if binding is None or binding.asset_id != asset_id:
                raise ValueError(
                    f"Location material override {material_name!r} map {role!r} "
                    f"references unregistered asset {asset_id!r}"
                )
            bindings[role] = {
                "asset_id": asset_id,
                "asset_checksum": binding.checksum,
                "asset_file_path": binding.file_path,
            }
        textures["bindings"] = bindings
        location_overrides[material_name] = textures
    plan["location_material_overrides"] = location_overrides
    if request.scene_blend_path is not None:
        plan["scene_blend"] = {
            "path": request.scene_blend_path,
            "sha256": request.scene_blend_sha256,
        }
    if request.anomaly is not None:
        assert request.event_sec is not None
        if not request.anomaly_precomposed:
            _apply_anomaly(
                scene_data,
                request=request,
                camera=camera,
                width=request.master_resolution[0],
                height=request.master_resolution[1],
                frame_end=frame_end,
            )
        plan["event_sec"] = request.event_sec
        plan["anomaly"] = request.anomaly.model_dump(mode="json")

    referenced_bindings: set[str] = {
        asset_id
        for textures in location_overrides.values()
        for asset_id in textures["maps"].values()
    }
    for item in scene_data["objects"]:
        asset_id = item.get("asset_id")
        if asset_id is None:
            continue
        if not isinstance(asset_id, str):
            raise TypeError(f"object {item.get('name')!r} has an invalid asset id")
        binding_key = placement_binding_key(asset_id, item["name"])
        binding = request.asset_bindings.get(binding_key)
        if binding is None:
            binding_key = asset_id
            binding = request.asset_bindings.get(binding_key)
        if binding is None:
            raise ValueError(
                f"object {item['name']!r} references unregistered asset {asset_id!r}"
            )
        if binding.asset_id != asset_id:
            raise ValueError(
                f"asset binding key {asset_id!r} does not match its record id "
                f"{binding.asset_id!r}"
            )
        referenced_bindings.add(binding_key)
        item["asset_checksum"] = binding.checksum
        item["asset_file_path"] = binding.file_path
        if binding.front_yaw_deg is not None:
            item["front_yaw_deg"] = binding.front_yaw_deg
        if binding.surface_detail is not None:
            item["surface_detail"] = binding.surface_detail.model_dump(mode="json")
    for material in plan["scene"]["materials"]:
        textures = material.get("textures")
        if textures is None:
            continue
        maps = textures.get("maps")
        if not isinstance(maps, dict):
            raise TypeError(f"material {material.get('name')!r} has invalid texture maps")
        texture_bindings: dict[str, dict[str, str]] = {}
        for role, asset_id in maps.items():
            referenced_bindings.add(asset_id)
            binding = request.asset_bindings.get(asset_id)
            if binding is None or binding.asset_id != asset_id:
                raise ValueError(f"material {material.get('name')!r} map {role!r} references unregistered asset {asset_id!r}")
            texture_bindings[role] = {
                "asset_id": asset_id,
                "asset_checksum": binding.checksum,
                "asset_file_path": binding.file_path,
            }
        textures["bindings"] = texture_bindings
    environment = scene_data.get("environment")
    if environment is not None:
        asset_id = environment["asset_id"]
        referenced_bindings.add(asset_id)
        binding = request.asset_bindings.get(asset_id)
        if binding is None or binding.asset_id != asset_id:
            raise ValueError(f"environment references unregistered asset {asset_id!r}")
        environment["binding"] = {"asset_id": asset_id, "asset_checksum": binding.checksum,
                                  "asset_file_path": binding.file_path}
    unused_bindings = set(request.asset_bindings) - referenced_bindings
    if unused_bindings:
        raise ValueError(
            "render request carries unused asset binding(s): "
            + ", ".join(sorted(unused_bindings))
        )
    return plan


def _resolved_camera_position(
    request: RenderRequest,
    camera: dict[str, object],
) -> Vec3:
    position = camera["camera_position"]
    if position is not None:
        return tuple(position)  # type: ignore[return-value]
    if request.scene.camera_location is not None:
        return request.scene.camera_location
    raise ValueError(
        "Shot has no camera placement (CameraProfile.camera_position is unset and "
        "scene.camera_location is absent). Place the camera explicitly by setting "
        "CameraProfile.camera_position via create_camera_profile or revise_camera_profile "
        "before building or rendering the scene."
    )


def _resolved_camera_target(request: RenderRequest) -> Vec3:
    target = request.camera_profile.camera_target
    if target is not None:
        if any(not math.isfinite(v) for v in target):
            raise ValueError("camera_target must contain only finite coordinates")
        return tuple(target)  # type: ignore[return-value]
    return request.scene.camera_target


def validate_camera_placement(request: RenderRequest) -> None:
    """Check analytic envelopes for placed assets at every camera pose.

    Script-built structure clearance and visibility are checked against evaluated
    Blender geometry. ObjectSpec bounds cannot stand in for arbitrary structure meshes.
    """
    camera = _rebuild_camera_fields(request.camera_profile)
    position = _resolved_camera_position(request, camera)
    target = _resolved_camera_target(request)
    poses = [(position, target)]
    if (
        request.camera_profile.camera_mode == "non_cctv"
        and request.camera_motion != "locked"
    ):
        frame_end = 1 if request.mode == "preview" else max(1, math.ceil(request.duration_sec * 60))
        poses.extend(
            (keyframe.location, keyframe.target)
            for keyframe in _handheld_camera_keyframes(request, camera, frame_end)
        )
    width, height = (640, 480) if request.mode == "preview" else request.master_resolution
    for camera_position, target in poses:
        _validate_camera_pose(
            request.scene,
            camera_position=camera_position,
            camera_target=target,
            lens_mm=float(camera["field_of_view_mm"]),
            image_width=width,
            image_height=height,
        )


_PLACEMENT_EPSILON_M = 1e-6


def _validate_camera_pose(
    scene: SceneSpec,
    *,
    camera_position: Vec3,
    camera_target: Vec3,
    lens_mm: float,
    image_width: int,
    image_height: int,
) -> None:
    if math.dist(camera_position, camera_target) <= _PLACEMENT_EPSILON_M:
        raise ValueError("camera placement has a degenerate view vector")
    basis = _camera_basis(camera_position, camera_target)
    forward = basis[0]
    nearest_name: str | None = None
    nearest_distance: float | None = None

    for obj in scene.objects:
        if obj.asset_id is None:
            continue
        local_position = _world_to_object_local(camera_position, obj)
        if _point_inside_object(local_position, obj):
            interval = _ray_object_interval(
                local_position,
                _world_direction_to_object_local(forward, obj),
                obj,
            )
            surface_distance = (
                interval[1] if interval is not None and interval[1] > 0 else 0.0
            )
            raise ValueError(
                f"camera is inside object {obj.name!r}; nearest surface along the view "
                f"vector is {surface_distance:.3f} m away"
            )

        local_direction = _world_direction_to_object_local(forward, obj)
        interval = _ray_object_interval(local_position, local_direction, obj)
        if interval is not None:
            entry, exit_distance = interval
            surface_distance = entry if entry > _PLACEMENT_EPSILON_M else exit_distance
            if surface_distance >= 0 and (
                nearest_distance is None or surface_distance < nearest_distance
            ):
                nearest_name = obj.name
                nearest_distance = surface_distance

    if nearest_distance is not None and nearest_distance <= _PLACEMENT_EPSILON_M:
        raise ValueError(
            f"camera is touching object {nearest_name!r}; nearest surface along the "
            f"view vector is {nearest_distance:.6f} m away"
        )


def _world_to_object_local(point: Vec3, obj: ObjectSpec) -> Vec3:
    translated = tuple(value - origin for value, origin in zip(point, obj.location))
    return _inverse_rotate_xyz(translated, obj.rotation)


def _world_direction_to_object_local(direction: Vec3, obj: ObjectSpec) -> Vec3:
    return _inverse_rotate_xyz(direction, obj.rotation)


def _inverse_rotate_xyz(point: Vec3, rotation: Vec3) -> Vec3:
    x, y, z = point
    rx, ry, rz = rotation
    cos_z, sin_z = math.cos(rz), math.sin(rz)
    x, y = cos_z * x + sin_z * y, -sin_z * x + cos_z * y
    cos_y, sin_y = math.cos(ry), math.sin(ry)
    x, z = cos_y * x - sin_y * z, sin_y * x + cos_y * z
    cos_x, sin_x = math.cos(rx), math.sin(rx)
    y, z = cos_x * y + sin_x * z, -sin_x * y + cos_x * z
    return (x, y, z)


def _rotate_xyz(point: Vec3, rotation: Vec3) -> Vec3:
    x, y, z = point
    rx, ry, rz = rotation
    cos_x, sin_x = math.cos(rx), math.sin(rx)
    y, z = cos_x * y - sin_x * z, sin_x * y + cos_x * z
    cos_y, sin_y = math.cos(ry), math.sin(ry)
    x, z = cos_y * x + sin_y * z, -sin_y * x + cos_y * z
    cos_z, sin_z = math.cos(rz), math.sin(rz)
    x, y = cos_z * x - sin_z * y, sin_z * x + cos_z * y
    return (x, y, z)


def _point_inside_object(point: Vec3, obj: ObjectSpec) -> bool:
    half_x, half_y, half_z = (dimension / 2 for dimension in obj.dimensions)
    if obj.kind == "box":
        return abs(point[0]) <= half_x and abs(point[1]) <= half_y and abs(point[2]) <= half_z
    if obj.kind == "cylinder":
        radial = (point[0] / half_x) ** 2 + (point[1] / half_y) ** 2
        return radial <= 1 and abs(point[2]) <= half_z
    if obj.kind == "sphere":
        return sum((coordinate / half) ** 2 for coordinate, half in zip(
            point, (half_x, half_y, half_z)
        )) <= 1
    if obj.kind == "cone":
        if abs(point[2]) > half_z:
            return False
        height_fraction = (point[2] + half_z) / (2 * half_z)
        radius_scale = 1.0 - 0.76 * height_fraction
        radial = (point[0] / (half_x * radius_scale)) ** 2
        radial += (point[1] / (half_y * radius_scale)) ** 2
        return radial <= 1
    if obj.kind == "torus":
        radial = math.sqrt((point[0] / half_x) ** 2 + (point[1] / half_y) ** 2)
        tube = ((radial - 0.4) / 0.1) ** 2 + (point[2] / (half_z * 0.1)) ** 2
        return tube <= 1
    return False


def _ray_object_interval(
    origin: Vec3,
    direction: Vec3,
    obj: ObjectSpec,
) -> tuple[float, float] | None:
    """Return ray entry/exit distances through the primitive's local bounds."""
    half = tuple(dimension / 2 for dimension in obj.dimensions)
    if obj.kind == "sphere":
        scaled_origin = tuple(value / radius for value, radius in zip(origin, half))
        scaled_direction = tuple(value / radius for value, radius in zip(direction, half))
        a = _dot(scaled_direction, scaled_direction)
        b = 2 * _dot(scaled_origin, scaled_direction)
        c = _dot(scaled_origin, scaled_origin) - 1
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return None
        root = math.sqrt(discriminant)
        return ((-b - root) / (2 * a), (-b + root) / (2 * a))
    if obj.kind == "cylinder":
        candidates: list[float] = []
        a = (direction[0] / half[0]) ** 2 + (direction[1] / half[1]) ** 2
        b = 2 * (
            origin[0] * direction[0] / half[0] ** 2
            + origin[1] * direction[1] / half[1] ** 2
        )
        c = (origin[0] / half[0]) ** 2 + (origin[1] / half[1]) ** 2 - 1
        discriminant = b * b - 4 * a * c
        if a > _PLACEMENT_EPSILON_M and discriminant >= 0:
            root = math.sqrt(discriminant)
            for distance in ((-b - root) / (2 * a), (-b + root) / (2 * a)):
                z = origin[2] + distance * direction[2]
                if abs(z) <= half[2]:
                    candidates.append(distance)
        if abs(direction[2]) > _PLACEMENT_EPSILON_M:
            for cap in (-half[2], half[2]):
                distance = (cap - origin[2]) / direction[2]
                x = origin[0] + distance * direction[0]
                y = origin[1] + distance * direction[1]
                if (x / half[0]) ** 2 + (y / half[1]) ** 2 <= 1:
                    candidates.append(distance)
        positive = [distance for distance in candidates if distance >= 0]
        if positive:
            return (min(positive), max(positive))
        return None
    if obj.kind == "cone":
        height = half[2] * 2
        scale_at_origin = 1.0 - 0.76 * (origin[2] + half[2]) / height
        scale_per_meter = -0.76 * direction[2] / height
        x_origin, x_direction = origin[0] / half[0], direction[0] / half[0]
        y_origin, y_direction = origin[1] / half[1], direction[1] / half[1]
        a = x_direction**2 + y_direction**2 - scale_per_meter**2
        b = 2 * (
            x_origin * x_direction + y_origin * y_direction
            - scale_at_origin * scale_per_meter
        )
        c = x_origin**2 + y_origin**2 - scale_at_origin**2
        candidates = [
            distance
            for distance in _quadratic_roots(a, b, c)
            if abs(origin[2] + distance * direction[2]) <= half[2]
        ]
        if abs(direction[2]) > _PLACEMENT_EPSILON_M:
            for cap, cap_scale in ((-half[2], 1.0), (half[2], 0.24)):
                distance = (cap - origin[2]) / direction[2]
                x = (origin[0] + distance * direction[0]) / half[0]
                y = (origin[1] + distance * direction[1]) / half[1]
                if x * x + y * y <= cap_scale * cap_scale:
                    candidates.append(distance)
        positive = [distance for distance in candidates if distance >= 0]
        if positive:
            return (min(positive), max(positive))
        return None
    if obj.kind == "torus":
        return _ray_torus_interval(origin, direction, half)
    return _ray_box_interval(origin, direction, half)


def _quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    if abs(a) <= _PLACEMENT_EPSILON_M:
        return (-c / b,) if abs(b) > _PLACEMENT_EPSILON_M else ()
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return ()
    root = math.sqrt(discriminant)
    return ((-b - root) / (2 * a), (-b + root) / (2 * a))


def _ray_torus_interval(
    origin: Vec3,
    direction: Vec3,
    half: tuple[float, float, float],
) -> tuple[float, float] | None:
    bounds = _ray_box_interval(origin, direction, half)
    if bounds is None:
        return None
    start, end = max(0.0, bounds[0]), bounds[1]
    if end <= start:
        return None

    def signed_surface_distance(distance: float) -> float:
        x = (origin[0] + distance * direction[0]) / half[0]
        y = (origin[1] + distance * direction[1]) / half[1]
        z = (origin[2] + distance * direction[2]) / half[2]
        radial = math.sqrt(x * x + y * y)
        return (radial - 0.4) ** 2 + z * z - 0.1**2

    step_size = max(min(half) * 0.02, _PLACEMENT_EPSILON_M)
    samples = min(8192, max(64, math.ceil((end - start) / step_size)))
    distances = [start + (end - start) * index / samples for index in range(samples + 1)]
    roots: list[float] = []
    left = distances[0]
    left_value = signed_surface_distance(left)
    for right in distances[1:]:
        right_value = signed_surface_distance(right)
        if left_value == 0:
            roots.append(left)
        elif (left_value < 0) != (right_value < 0):
            low, high = left, right
            low_value = left_value
            for _ in range(40):
                middle = (low + high) / 2
                middle_value = signed_surface_distance(middle)
                if (low_value < 0) == (middle_value < 0):
                    low, low_value = middle, middle_value
                else:
                    high = middle
            roots.append((low + high) / 2)
        left, left_value = right, right_value
    if left_value == 0:
        roots.append(distances[-1])
    if not roots:
        return None
    return min(roots), max(roots)


def _ray_box_interval(
    origin: Vec3,
    direction: Vec3,
    half: tuple[float, float, float],
) -> tuple[float, float] | None:
    entry, exit_distance = -math.inf, math.inf
    for coordinate, component, extent in zip(origin, direction, half):
        if abs(component) <= _PLACEMENT_EPSILON_M:
            if coordinate < -extent or coordinate > extent:
                return None
            continue
        first = (-extent - coordinate) / component
        second = (extent - coordinate) / component
        entry = max(entry, min(first, second))
        exit_distance = min(exit_distance, max(first, second))
        if entry > exit_distance:
            return None
    if exit_distance < 0:
        return None
    return entry, exit_distance


def _object_world_surface_samples(obj: ObjectSpec) -> tuple[Vec3, ...]:
    """Return deterministic points on the primitive surface for view-volume checks."""
    half = tuple(dimension / 2 for dimension in obj.dimensions)
    local_points: list[Vec3] = []
    angular_steps = 48
    if obj.kind == "box":
        grid = tuple(-1 + 2 * index / 8 for index in range(9))
        for fixed_axis in range(3):
            other_axes = tuple(axis for axis in range(3) if axis != fixed_axis)
            for sign in (-1, 1):
                for first in grid:
                    for second in grid:
                        point = [0.0, 0.0, 0.0]
                        point[fixed_axis] = sign * half[fixed_axis]
                        point[other_axes[0]] = first * half[other_axes[0]]
                        point[other_axes[1]] = second * half[other_axes[1]]
                        local_points.append(tuple(point))
    elif obj.kind == "cylinder":
        for index in range(angular_steps):
            angle = 2 * math.pi * index / angular_steps
            x, y = half[0] * math.cos(angle), half[1] * math.sin(angle)
            for level in (-1, -0.5, 0, 0.5, 1):
                local_points.append((x, y, level * half[2]))
            local_points.extend(((x, y, -half[2]), (x, y, half[2])))
        local_points.extend(((0.0, 0.0, -half[2]), (0.0, 0.0, half[2])))
    elif obj.kind == "sphere":
        latitude_steps = 24
        for latitude_index in range(latitude_steps + 1):
            latitude = -math.pi / 2 + math.pi * latitude_index / latitude_steps
            for longitude_index in range(angular_steps):
                longitude = 2 * math.pi * longitude_index / angular_steps
                local_points.append((
                    half[0] * math.cos(latitude) * math.cos(longitude),
                    half[1] * math.cos(latitude) * math.sin(longitude),
                    half[2] * math.sin(latitude),
                ))
    elif obj.kind == "cone":
        for level_index in range(9):
            level = level_index / 8
            z = -half[2] + 2 * half[2] * level
            radius_scale = 1.0 - 0.76 * level
            for angular_index in range(angular_steps):
                angle = 2 * math.pi * angular_index / angular_steps
                local_points.append((
                    half[0] * radius_scale * math.cos(angle),
                    half[1] * radius_scale * math.sin(angle),
                    z,
                ))
        local_points.append((0.0, 0.0, -half[2]))
    else:
        major_steps, tube_steps = 48, 16
        for major_index in range(major_steps):
            major_angle = 2 * math.pi * major_index / major_steps
            for tube_index in range(tube_steps):
                tube_angle = 2 * math.pi * tube_index / tube_steps
                ring = 0.4 + 0.1 * math.cos(tube_angle)
                local_points.append((
                    half[0] * ring * math.cos(major_angle),
                    half[1] * ring * math.sin(major_angle),
                    half[2] * 0.1 * math.sin(tube_angle),
                ))

    world_points = []
    for point in local_points:
        rotated = _rotate_xyz(point, obj.rotation)
        world_points.append(tuple(
            position + offset for position, offset in zip(obj.location, rotated)
        ))
    return tuple(world_points)


def _project_camera_point(
    point: Vec3,
    *,
    camera_position: Vec3,
    basis: tuple[Vec3, Vec3, Vec3],
    lens_mm: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float] | None:
    forward, right, up = basis
    relative = tuple(value - origin for value, origin in zip(point, camera_position))
    depth = _dot(relative, forward)
    if depth <= _PLACEMENT_EPSILON_M:
        return None
    focal_px = lens_mm * image_width / _CAMERA_SENSOR_WIDTH_MM
    x = image_width / 2 + _dot(relative, right) * focal_px / depth
    y = image_height / 2 - _dot(relative, up) * focal_px / depth
    return x, y


def _handheld_camera_keyframes(
    request: RenderRequest,
    camera: dict[str, object],
    frame_end: int,
) -> tuple[CameraKeyframeSpec, ...]:
    """Create seeded, low-amplitude standing sway for the handheld profile."""
    base_position = _resolved_camera_position(request, camera)
    base_target = _resolved_camera_target(request)
    base_forward, base_right, base_up = _camera_basis(base_position, base_target)
    target_distance = math.dist(base_position, base_target)
    interval_low, interval_high = _HANDHELD_KEYFRAME_INTERVAL_SECONDS

    def seeded(low: float, high: float, key: str) -> float:
        stage = f"handheld_camera_{request.motion_model_semver}:{key}"
        return jitter(request.shot_id, request.motion_seed, stage, low, high)

    keyframes: list[CameraKeyframeSpec] = []
    frame = 1
    keyframe_index = 0
    while True:
        local_offset = (
            seeded(-1.0, 1.0, f"{keyframe_index}:drift_forward"),
            seeded(-1.0, 1.0, f"{keyframe_index}:drift_right"),
            seeded(-1.0, 1.0, f"{keyframe_index}:drift_up"),
        )
        offset_length = _length(local_offset)
        if offset_length > 1.0:
            local_offset = tuple(component / offset_length for component in local_offset)
        local_offset = (
            local_offset[0] * _HANDHELD_AXIAL_DRIFT_SCALE,
            local_offset[1],
            local_offset[2],
        )
        location = tuple(
            base_position[axis]
            + _HANDHELD_MAX_POSITIONAL_DRIFT_M
            * (
                base_forward[axis] * local_offset[0]
                + base_right[axis] * local_offset[1]
                + base_up[axis] * local_offset[2]
            )
            for axis in range(3)
        )
        yaw = math.radians(
            seeded(
                -_HANDHELD_MAX_YAW_DEGREES,
                _HANDHELD_MAX_YAW_DEGREES,
                f"{keyframe_index}:yaw_degrees",
            )
        )
        pitch = math.radians(
            seeded(
                -_HANDHELD_MAX_PITCH_DEGREES,
                _HANDHELD_MAX_PITCH_DEGREES,
                f"{keyframe_index}:pitch_degrees",
            )
        )
        direction = _unit(
            tuple(
                base_forward[axis]
                + math.tan(yaw) * base_right[axis]
                + math.tan(pitch) * base_up[axis]
                for axis in range(3)
            )
        )
        target = tuple(
            location[axis] + target_distance * direction[axis] for axis in range(3)
        )
        keyframes.append(
            CameraKeyframeSpec(frame=frame, location=location, target=target)
        )
        if frame >= frame_end:
            return tuple(keyframes)

        interval = seeded(
            interval_low,
            interval_high,
            f"{keyframe_index}:interval_seconds",
        )
        next_frame = frame + max(1, round(interval * 60))
        if next_frame > frame_end:
            last_keyframe = keyframes[-1]
            keyframes.append(
                CameraKeyframeSpec(
                    frame=frame_end,
                    location=last_keyframe.location,
                    target=last_keyframe.target,
                )
            )
            return tuple(keyframes)
        frame = next_frame
        keyframe_index += 1


def _scene_payload(request: RenderRequest, camera: dict[str, object]) -> dict[str, object]:
    """Serialize the scene while preserving the pre-animation static payload shape."""
    scene = request.scene
    payload = scene.model_dump(mode="json")
    resolved_target = _resolved_camera_target(request)
    payload["camera_target"] = list(resolved_target)
    if scene.camera_keyframes:
        frames = payload["camera_keyframes"]
        if not any(item["frame"] == 1 for item in frames):
            frames.insert(
                0,
                {
                    "frame": 1,
                    "location": list(_resolved_camera_position(request, camera)),
                    "target": list(resolved_target),
                },
            )
    else:
        payload.pop("camera_keyframes", None)
    for spec, item in zip(scene.objects, payload["objects"], strict=True):
        if spec.asset_id is None:
            item.pop("asset_id", None)
        if spec.fit_mode == "exact":
            item.pop("fit_mode", None)
        if spec.material is None:
            item.pop("material", None)
        if not spec.visibility_keyframes:
            item.pop("visibility_keyframes", None)
        for key, default in (("rotation", [0.0, 0.0, 0.0]), ("bevel", 0.0)):
            if item.get(key) == default:
                item.pop(key, None)
    for spec, item in zip(scene.lights, payload["lights"], strict=True):
        if not spec.energy_keyframes:
            item.pop("energy_keyframes", None)
        for key, default in (("kind", "area"), ("target", None)):
            if item.get(key) == default:
                item.pop(key, None)
    for spec, item in zip(scene.materials, payload["materials"], strict=True):
        if spec.textures is None:
            item.pop("textures", None)
        for key, default in {
            "surface": "plain",
            "texture_scale": [1.0, 1.0, 1.0],
            "variation": 0.0,
            "bump_strength": 0.0,
            "emission_strength": 0.0,
            "metallic": 0.0,
            "panel_width": 0.18,
            "seam_width": 0.003,
        }.items():
            if item.get(key) == default and not (item.get("surface") == "wood_panel" and key in {"panel_width", "seam_width"}):
                item.pop(key, None)
    if scene.world_strength is None:
        payload.pop("world_strength", None)
    if scene.environment is None:
        payload.pop("environment", None)
    return payload


def _apply_anomaly(
    scene_data: dict[str, object],
    *,
    request: RenderRequest,
    camera: dict[str, object],
    width: int,
    height: int,
    frame_end: int,
) -> None:
    anomaly = request.anomaly
    assert anomaly is not None and request.event_sec is not None
    event_frame = _frame_at(request.event_sec, frame_end)
    end_frame = _frame_at(request.event_sec + anomaly.timing.duration_sec, frame_end)

    if isinstance(anomaly, (StaticSilhouette, LinearWalkPath, AppearDisappear, PartialOcclusion)):
        if isinstance(anomaly, LinearWalkPath):
            if frame_end > 1:
                figure_keys = _path_keyframes(
                    anomaly.path,
                    event_frame,
                    end_frame,
                    z_offset=anomaly.height_m / 2,
                    label="linear_walk_path",
                )
                positions = _sample_keyframe_positions(
                    figure_keys,
                    event_frame,
                    end_frame,
                    z_offset=anomaly.height_m / 2,
                )
            else:
                figure_keys = []
                positions = (anomaly.path[0],)
        else:
            positions = (anomaly.position,)
            figure_keys = []
        _validate_figure_geometry(
            request,
            positions=positions,
            height_m=anomaly.height_m,
            width_m=anomaly.width_m,
            depth_m=anomaly.depth_m,
            minimum_distance_m=anomaly.minimum_distance_m,
            maximum_on_frame_height_px=anomaly.maximum_on_frame_height_px,
            camera=camera,
            width=width,
            height=height,
        )
        if isinstance(anomaly, LinearWalkPath):
            visibility = _visibility_window(event_frame, frame_end, hide_at_end=False)
        else:
            visibility = _visibility_window(event_frame, end_frame, hide_at_end=True)
        _append_figure(
            scene_data,
            position=(anomaly.path[0] if isinstance(anomaly, LinearWalkPath) else anomaly.position),
            height_m=anomaly.height_m,
            width_m=anomaly.width_m,
            depth_m=anomaly.depth_m,
            keyframes=figure_keys,
            visibility_keyframes=visibility,
            asset_id=anomaly.figure_asset_id,
        )
        return

    if isinstance(anomaly, LightFlicker):
        # A practical light may be authored inside the Blender structure, so its
        # name and energy are checked against the opened .blend in the worker.
        return

    if isinstance(anomaly, DoorOrObjectMovement):
        # Structure objects are not present in SceneSpec; the worker validates and
        # animates this target after loading the bound Location build.
        return

    if isinstance(anomaly, ObjectAppearingDisappearing):
        # The named target can be a structure object, so resolve it in Blender.
        return

    raise TypeError(f"unsupported anomaly type {type(anomaly).__name__}")


def _append_figure(
    scene: dict[str, object],
    *,
    position: Vec3,
    height_m: float,
    width_m: float,
    depth_m: float,
    keyframes: list[dict[str, object]],
    visibility_keyframes: list[dict[str, object]],
    asset_id: str | None = None,
) -> None:
    # UNMEASURED PLACEHOLDER: these normalized body proportions are chosen for
    # visual review. The declared dimensions remain the authoritative envelope.
    components = (
        ("FR20AnomalyFigure", "sphere", (0.62, 0.72, 0.46), (0.0, 0.0, 0.15)),
        ("FR20AnomalyFigureHead", "sphere", (0.42, 0.56, 0.14), (0.0, 0.0, 0.43)),
        ("FR20AnomalyFigureLeftArm", "box", (0.20, 0.66, 0.34), (-0.40, 0.0, 0.15)),
        ("FR20AnomalyFigureRightArm", "box", (0.20, 0.66, 0.34), (0.40, 0.0, 0.15)),
        ("FR20AnomalyFigureLeftLeg", "box", (0.26, 0.58, 0.47), (-0.15, 0.0, -0.265)),
        ("FR20AnomalyFigureRightLeg", "box", (0.26, 0.58, 0.47), (0.15, 0.0, -0.265)),
        ("FR20AnomalyFigureLeftFoot", "box", (0.30, 1.0, 0.045), (-0.15, 0.0, -0.4775)),
        ("FR20AnomalyFigureRightFoot", "box", (0.30, 1.0, 0.045), (0.15, 0.0, -0.4775)),
    )
    component_names = (
        {"FR20AnomalyFigure"}
        if asset_id is not None
        else {component[0] for component in components}
    )
    existing_names = {item["name"] for item in (*scene["objects"], *scene["lights"])}
    collisions = sorted(component_names & existing_names)
    if collisions:
        raise ValueError(f"anomaly figure object name {collisions[0]!r} is already in the scene")
    material_name = "FR20AnomalySilhouette"
    if asset_id is None:
        materials = scene["materials"]
        existing_material = next(
            (item for item in materials if item["name"] == material_name), None
        )
        if existing_material is None:
            materials.append(
                {
                    "name": material_name,
                    "color": [0.015, 0.015, 0.015, 1.0],
                    "roughness": 0.92,
                }
            )
        elif existing_material["color"] != [0.015, 0.015, 0.015, 1.0]:
            raise ValueError(
                f"material {material_name!r} conflicts with the anomaly silhouette material"
            )
    base = (position[0], position[1], position[2] + height_m / 2)
    if asset_id is not None:
        scene["objects"].append(
            {
                "name": "FR20AnomalyFigure",
                # The asset path bypasses primitive creation; this required closed-set
                # discriminator remains inert for imported geometry.
                "kind": "sphere",
                "asset_id": asset_id,
                "location": list(base),
                "dimensions": [width_m, depth_m, height_m],
                "keyframes": [dict(key) for key in keyframes],
                "visibility_keyframes": [dict(key) for key in visibility_keyframes],
            }
        )
        return

    # Each constant offset is applied to the same derived path samples. No part
    # has its own timing or transform, so the silhouette moves as one rigid body.
    for part_name, kind, size_fractions, offset_fractions in components:
        dimensions = (
            size_fractions[0] * width_m,
            size_fractions[1] * depth_m,
            size_fractions[2] * height_m,
        )
        offset = (
            offset_fractions[0] * width_m,
            offset_fractions[1] * depth_m,
            offset_fractions[2] * height_m,
        )
        part_keyframes = [
            {
                **key,
                "location": [key["location"][axis] + offset[axis] for axis in range(3)],
            }
            for key in keyframes
        ]
        scene["objects"].append(
            {
                "name": part_name,
                "kind": kind,
                "location": [base[axis] + offset[axis] for axis in range(3)],
                "dimensions": list(dimensions),
                "material": material_name,
                "keyframes": part_keyframes,
                "visibility_keyframes": [dict(key) for key in visibility_keyframes],
            }
        )


def _validate_figure_geometry(
    request: RenderRequest,
    *,
    positions: tuple[Vec3, ...],
    height_m: float,
    width_m: float,
    depth_m: float,
    minimum_distance_m: float,
    maximum_on_frame_height_px: int,
    camera: dict[str, object],
    width: int,
    height: int,
) -> None:
    lens_mm = float(camera["field_of_view_mm"])
    camera_position = _resolved_camera_position(request, camera)
    camera_target = _resolved_camera_target(request)
    basis = _camera_basis(camera_position, camera_target)
    for index, base in enumerate(positions):
        label = f"subject position {index}"
        distance_m = _distance_to_box(
            camera_position,
            base,
            width_m=width_m,
            depth_m=depth_m,
            height_m=height_m,
        )
        if distance_m + 1e-9 < minimum_distance_m:
            raise ValueError(
                f"minimum_distance_m violation at {label}: measured {distance_m:.3f} m, "
                f"required at least {minimum_distance_m:.3f} m"
            )
        subject_height_px = _projected_box_height_px(
            base,
            width_m=width_m,
            depth_m=depth_m,
            height_m=height_m,
            camera_position=camera_position,
            basis=basis,
            lens_mm=lens_mm,
            image_width=width,
            image_height=height,
        )
        if subject_height_px > maximum_on_frame_height_px + 1e-9:
            raise ValueError(
                f"maximum_on_frame_height_px violation at {label}: projected height "
                f"{subject_height_px:.2f} px exceeds {maximum_on_frame_height_px} px"
            )


def _camera_basis(
    camera_position: Vec3 | tuple[float, float, float],
    camera_target: Vec3 | tuple[float, float, float],
) -> tuple[Vec3, Vec3, Vec3]:
    forward = _unit(
        tuple(target - origin for origin, target in zip(camera_position, camera_target))
    )
    world_up = (0.0, 0.0, 1.0)
    right = _cross(forward, world_up)
    if _length(right) <= 1e-9:
        right = _cross(forward, (0.0, 1.0, 0.0))
    right = _unit(right)
    up = _unit(_cross(right, forward))
    return forward, right, up


def _projected_box_height_px(
    base: Vec3,
    *,
    width_m: float,
    depth_m: float,
    height_m: float,
    camera_position: Vec3 | tuple[float, float, float],
    basis: tuple[Vec3, Vec3, Vec3],
    lens_mm: float,
    image_width: int,
    image_height: int,
) -> float:
    projected = []
    for x in (-width_m / 2, width_m / 2):
        for y in (-depth_m / 2, depth_m / 2):
            for z in (0.0, height_m):
                point = (base[0] + x, base[1] + y, base[2] + z)
                projected.append(
                    _project_y_px(
                        point,
                        camera_position=camera_position,
                        basis=basis,
                        lens_mm=lens_mm,
                        image_width=image_width,
                        image_height=image_height,
                    )
                )
    return max(projected) - min(projected)


def _project_y_px(
    point: Vec3,
    *,
    camera_position: Vec3 | tuple[float, float, float],
    basis: tuple[Vec3, Vec3, Vec3],
    lens_mm: float,
    image_width: int,
    image_height: int,
) -> float:
    forward, _right, up = basis
    relative = tuple(p - c for p, c in zip(point, camera_position))
    depth = _dot(relative, forward)
    if depth <= 1e-9:
        raise ValueError(f"subject geometry is behind the camera (camera depth {depth:.3f} m)")
    focal_px = lens_mm * image_width / _CAMERA_SENSOR_WIDTH_MM
    return image_height / 2 - _dot(relative, up) * focal_px / depth


def _distance_to_box(
    camera_position: Vec3 | tuple[float, float, float],
    base: Vec3,
    *,
    width_m: float,
    depth_m: float,
    height_m: float,
) -> float:
    bounds = (
        (base[0] - width_m / 2, base[0] + width_m / 2),
        (base[1] - depth_m / 2, base[1] + depth_m / 2),
        (base[2], base[2] + height_m),
    )
    nearest = tuple(
        min(max(value, low), high) for value, (low, high) in zip(camera_position, bounds)
    )
    return math.dist(camera_position, nearest)


def _visibility_window(
    start_frame: int, end_frame: int, *, hide_at_end: bool
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    if start_frame > 1:
        result.append({"frame": 1, "visible": False})
    result.append({"frame": start_frame, "visible": True})
    if hide_at_end and end_frame > start_frame:
        result.append({"frame": end_frame, "visible": False})
    return result


def _path_keyframes(
    path: tuple[Vec3, ...],
    start_frame: int,
    end_frame: int,
    *,
    z_offset: float,
    label: str,
) -> list[dict[str, object]]:
    available = end_frame - start_frame + 1
    if available < len(path):
        raise ValueError(f"{label} timing provides {available} frames for {len(path)} path points")
    keys = []
    for index, point in enumerate(path):
        frame = start_frame + round((end_frame - start_frame) * index / (len(path) - 1))
        keys.append(
            {
                "frame": frame,
                "location": [point[0], point[1], point[2] + z_offset],
            }
        )
    if len({item["frame"] for item in keys}) != len(keys):
        raise ValueError(f"{label} timing maps multiple path points to one frame")
    return keys


def _sample_keyframe_positions(
    keys: list[dict[str, object]],
    start_frame: int,
    end_frame: int,
    *,
    z_offset: float,
) -> tuple[Vec3, ...]:
    locations = [(item["frame"], item["location"]) for item in keys]
    sampled: list[Vec3] = []
    segment = 0
    for frame in range(start_frame, end_frame + 1):
        while segment < len(locations) - 2 and frame > locations[segment + 1][0]:
            segment += 1
        left_frame, left = locations[segment]
        right_frame, right = locations[min(segment + 1, len(locations) - 1)]
        if right_frame == left_frame:
            ratio = 0.0
        else:
            ratio = (frame - left_frame) / (right_frame - left_frame)
        sampled.append(
            (
                left[0] + (right[0] - left[0]) * ratio,
                left[1] + (right[1] - left[1]) * ratio,
                left[2] + (right[2] - left[2]) * ratio - z_offset,
            )
        )
    return tuple(sampled)


def _flicker_keyframes(
    *,
    base_energy: float,
    fraction: float,
    frequency_hz: float,
    start_frame: int,
    end_frame: int,
) -> list[dict[str, object]]:
    frame_span = end_frame - start_frame
    if frame_span < 2:
        raise ValueError("light_flicker timing must span at least two rendered frames")
    intervals = min(frame_span, max(2, round(frame_span / 60 * frequency_hz * 2)))
    if intervals % 2:
        intervals = intervals - 1 if intervals > 2 else 2
    keys = []
    for index in range(intervals + 1):
        frame = start_frame + round(frame_span * index / intervals)
        energy = base_energy * (1 - fraction) if index % 2 else base_energy
        keys.append({"frame": frame, "energy": energy})
    return keys


def _merge_keyframes(
    target: dict[str, object],
    field: str,
    keys: list[dict[str, object]],
    label: str,
) -> None:
    existing = list(target.get(field, []))
    frames = {item["frame"] for item in existing}
    collision = sorted(frames.intersection(item["frame"] for item in keys))
    if collision:
        raise ValueError(f"{label} has conflicting {field} at frame(s) {collision}")
    target[field] = sorted((*existing, *keys), key=lambda item: item["frame"])


def _find_named_item(
    items: object,
    name: str,
    kind: str,
    *,
    required: bool = True,
) -> dict[str, object] | None:
    for item in items:
        if item["name"] == name:
            return item
    if required:
        raise ValueError(f"anomaly references missing {kind} {name!r}")
    return None


def _frame_at(seconds: float, frame_end: int) -> int:
    return min(frame_end, max(1, math.ceil(seconds * 60 - 1e-9) + 1))


def _dot(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> Vec3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _length(vector: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(vector, vector))


def _unit(vector: tuple[float, float, float]) -> Vec3:
    magnitude = _length(vector)
    if magnitude <= 1e-12:
        raise ValueError("camera direction must have nonzero length")
    return tuple(component / magnitude for component in vector)


def _rebuild_camera_fields(profile: CameraProfile) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, field in CameraProfile.model_fields.items():
        # camera_mode changes the motion model and camera_target flows via scene.camera_target;
        # keep both out of plan["camera"] so unchanged locked-off plan hashes stay stable.
        if name in {"camera_mode", "camera_target"}:
            continue
        if (
            field.json_schema_extra
            and field.json_schema_extra.get("invalidation") == Invalidation.REBUILD.value
        ):
            result[name] = getattr(profile, name)
    expected = {
        "field_of_view_mm",
        "barrel_distortion",
        "exposure_ev",
        "practical_light_color_k",
        "practical_light_intensity",
        "monochrome_night",
        "camera_position",
        "camera_mount",
        "depth_of_field",
    }
    unsupported = set(result) - expected
    if unsupported:
        raise ValueError(f"unsupported rebuild-triggering camera fields: {sorted(unsupported)}")
    for name, value in result.items():
        if (
            isinstance(value, (float, int))
            and not isinstance(value, bool)
            and not math.isfinite(value)
        ):
            raise ValueError(f"camera rebuild field {name} must be finite")
    if result["depth_of_field"] is not None and result["depth_of_field"] <= 0:
        raise ValueError("depth_of_field must be positive when specified")
    if not 1000 <= result["practical_light_color_k"] <= 40000:
        raise ValueError("practical_light_color_k must be in the supported [1000, 40000] range")
    if not -1 <= result["barrel_distortion"] <= 1:
        raise ValueError("barrel_distortion must be in the supported [-1, 1] range")
    position = result["camera_position"]
    if position is not None and any(not math.isfinite(v) for v in position):
        raise ValueError("camera_position must contain only finite coordinates")
    if profile.camera_target is not None and any(not math.isfinite(v) for v in profile.camera_target):
        raise ValueError("camera_target must contain only finite coordinates")
    return result
