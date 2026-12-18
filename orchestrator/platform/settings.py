"""Validated ``settings.toml`` (FR-23, AT-16).

Every configurable value in the PRD is a named field with a stated default. Loading
fails at startup with a ``SettingsError`` listing each offending key and what to do
about it. Secrets never live here: credentials are *names of environment variables*, and
unknown keys are rejected so a pasted ``api_key = "..."`` is an error, not a leak.
"""

from __future__ import annotations

import ipaddress
import math
import os
import re
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from orchestrator.platform.containment import UploadLimits

_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SETTINGS_ENV = "SHOTWRIGHT_SETTINGS"
INSTANCE_ID_ENV = "SHOTWRIGHT_INSTANCE_ID"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class BinariesSettings(_Section):
    blender_exe: Path = Field(Path(r"D:\Blender\blender.exe"), description="Blender executable.")
    blender_vulkan_device: str | None = Field(
        None,
        pattern=r"^[0-9A-Fa-f]{1,8}/[0-9A-Fa-f]{1,8}/[0-9]+$",
        description=(
            "Optional Blender Vulkan adapter selector as listed by Blender "
            "(hexadecimal vendor/device IDs and decimal index). Disables device fallback."
        ),
    )
    ffmpeg_exe: Path = Field(Path("ffmpeg"), description="FFmpeg executable; a bare name is looked up on PATH.")
    ntsc_pipe_exe: Path = Field(
        Path(__file__).resolve().parents[2] / "tools" / "bin" / "ntsc-pipe.exe",
        description=(
            "Pinned local ntsc-rs frame processor built by tools/build_ntsc_pipe.ps1; "
            "required only when CameraProfile.analog_artifacts is active."
        ),
    )
    comfyui_root: Path = Field(
        Path(r"E:\AI\ComfyUI_0.44.0\ComfyUI_windows_portable"), description="ComfyUI portable install directory."
    )
    comfyui_port: int = Field(8188, ge=1, le=65535, description="Port the orchestrator launches ComfyUI on.")


class ModelsSettings(_Section):
    extra_model_paths_file: Path | None = Field(
        None, description="Deprecated; forbidden under the pinned-weights policy."
    )
    model_roots: list[Path] = Field(
        default_factory=list, description="Deprecated; forbidden under the pinned-weights policy."
    )

    @field_validator("extra_model_paths_file")
    @classmethod
    def _reject_extra_model_paths_file(cls, value: Path | None) -> Path | None:
        if value is not None:
            raise ValueError(
                "ambient extra_model_paths_file is forbidden under the pinned-weights policy; "
                "remove it and configure explicit pinned paths such as image_models.weights_dir"
            )
        return value

    @field_validator("model_roots")
    @classmethod
    def _reject_model_roots(cls, value: list[Path]) -> list[Path]:
        if value:
            raise ValueError(
                "ambient model_roots are forbidden under the pinned-weights policy; "
                "remove them and configure explicit pinned paths such as image_models.weights_dir"
            )
        return value


#: Names of the pinned still-image model profiles. The profile contents live with the
#: adapter (`orchestrator.adapters.comfyui.profiles`); only the names belong to settings.
ProfileName = Literal["z_image_realgen", "z_image"]


#: The reference machine keeps its weights on E:. Off Windows that path is not absolute, and
#: the validator below would then refuse the default and Settings() could not be built at all.
DEFAULT_WEIGHTS_DIR = (
    Path(r"E:\AI\pipeline-models") if os.name == "nt" else Path.home() / "pipeline-models"
)


class ImageModelSettings(_Section):
    weights_dir: Path = Field(DEFAULT_WEIGHTS_DIR, description="Directory containing pinned image model weights.")
    default_profile: ProfileName = Field("z_image_realgen", description="Pinned still-image model profile used when callers omit models.")

    @field_validator("weights_dir")
    @classmethod
    def _absolute_weights_dir(cls, value: Path) -> Path:
        # Model pins must be absolute (ModelPin); a relative root would only fail later,
        # at composition, instead of when the settings are loaded.
        if not value.is_absolute():
            raise ValueError("weights_dir must be an absolute path")
        return value


class ServerSettings(_Section):
    host: str = Field("127.0.0.1", description="API bind address; must be loopback (FR-25).")
    # UNMEASURED PLACEHOLDER: 8765 is an arbitrary default, not a measured or spec-derived value.
    port: int = Field(8765, ge=1, le=65535, description="API port.")
    idle_shutdown_seconds: float = Field(
        600.0,
        gt=0,
        description=(
            "Seconds without queued/running jobs or HTTP requests before an "
            "MCP-started server shuts itself down."
        ),
    )

    @field_validator("idle_shutdown_seconds", mode="before")
    @classmethod
    def _finite_idle_shutdown(cls, value: object) -> object:
        return _strict_finite_number(value, "server.idle_shutdown_seconds")

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, host: str) -> str:
        if host == "localhost":
            return host
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
        if not is_loopback:
            raise ValueError(
                f"{host!r} is not a loopback address; the API must bind to 127.0.0.1 (or ::1) per FR-25"
            )
        return host


class BudgetSettings(_Section):
    """FR-26 ceilings. Exceeding any hard-stops the job."""

    # UNMEASURED PLACEHOLDERS: every default in this block is an invented number, not a measured figure.
    # Replace each with a value measured on this hardware before relying on it.
    gpu_minutes_per_shot: float = Field(20.0, gt=0)
    retries_per_shot: int = Field(3, ge=0)
    gpu_minutes_per_episode: float = Field(240.0, gt=0)
    disk_ceiling_gb: float = Field(40.0, gt=0, description="Project size ceiling.")
    min_free_disk_gb: float = Field(10.0, ge=0, description="Hard threshold below which jobs are refused.")
    per_shot_wall_clock_seconds: float = Field(900.0, gt=0, description="AT-15 final-render wall-clock budget.")
    # UNMEASURED PLACEHOLDER: no cut encode has been timed on this machine.
    cut_assembly_wall_clock_seconds: float = Field(900.0, gt=0)


class RetentionSettings(_Section):
    unapproved_versions_per_shot: int = Field(3, ge=0, description="Latest N unapproved versions kept per shot.")
    purge_previews: bool = Field(True, description="Previews are purgeable.")
    hosted_metadata_max_age_days: int = Field(
        30, ge=1, le=30, description="Hosted-platform metadata is refreshed or purged within 30 days (section 6.2)."
    )


class ResourceSettings(_Section):
    # UNMEASURED PLACEHOLDERS: the three defaults below are invented numbers, not measured figures.
    # Replace each with a value measured on this hardware before relying on it.
    vram_floor_mb: int = Field(1024, ge=0, description="Device memory used must fall below this after a lease release.")
    vram_release_timeout_seconds: float = Field(30.0, gt=0)
    foreign_vram_allowance_mb: int | None = Field(
        None, ge=0, description="Unset means: use the idle VRAM baseline recorded by preflight (FR-24)."
    )
    ram_floor_gb: float = Field(4.0, ge=0, description="Free system RAM that must remain after loading a checkpoint.")
    # UNMEASURED PLACEHOLDER: configure from observed progress rates on this hardware.
    throughput_floor_per_second: float = Field(
        0.001, ge=0, description="Minimum job progress per second before the GPU stall watchdog fires."
    )
    startup_allowance_seconds: float = Field(
        150.0,
        ge=0,
        description=(
            "Derived watchdog bound, not a measurement: 150 s is just over 2x the measured ~74 s cold "
            "Blender shader/kernel cache cost (PRD §8.4), with allowance through the first frame."
        ),
    )

    @field_validator("throughput_floor_per_second", "startup_allowance_seconds")
    @classmethod
    def _watchdog_value_is_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("watchdog thresholds must be finite")
        return value


class AssetProviderSettings(_Section):
    user_agent: str = "shotwright/0.1"
    sketchfab_token_file: Path | None = None
    request_timeout_seconds: float = Field(30.0, gt=0)
    max_attempts: int = Field(3, ge=1, le=5)
    max_search_pages: int = Field(3, ge=1, le=3)
    max_archive_files: int = Field(128, ge=1)

    @field_validator("user_agent")
    @classmethod
    def _valid_provider_agent(cls, value: str) -> str:
        if "shotwright" not in value.casefold() or "\r" in value or "\n" in value:
            raise ValueError("user_agent must identify shotwright and contain no line breaks")
        return value

    @field_validator("request_timeout_seconds")
    @classmethod
    def _finite_timeout(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("request_timeout_seconds must be finite")
        return value


def _absolute_runtime_dir(value: Path | None, label: str) -> Path | None:
    if value is not None and not value.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    return value


class MinimaxH3Settings(_Section):
    enabled: bool = False
    runtime_dir: Path | None = Field(
        None, description="Absolute directory containing local_runtime/ and local_models/; unset uses shared runtime discovery."
    )

    required_vram_gb: float | None = None
    required_ram_gb: float | None = None
    required_disk_gb: float | None = None
    startup_allowance_seconds: float = Field(600.0, gt=0)
    execution_timeout_seconds: float = Field(1800.0, gt=0)
    wall_clock_seconds: float = Field(2400.0, gt=0)
    throughput_floor_per_second: float | None = None

    @field_validator("runtime_dir")
    @classmethod
    def _absolute_h3_runtime_dir(cls, value: Path | None) -> Path | None:
        return _absolute_runtime_dir(value, "minimax_h3.runtime_dir")

    @field_validator("required_vram_gb", "required_ram_gb", "required_disk_gb", "throughput_floor_per_second", mode="before")
    @classmethod
    def _strict_numeric_when_set(cls, value: object) -> object:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("H3 reservations and throughput floor must be numeric values, not booleans or strings")
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("H3 reservations and throughput floor must be finite positive values")
        return value

    @model_validator(mode="after")
    def _enabled_is_explicit(self) -> MinimaxH3Settings:
        if self.enabled and any(value is None for value in (
            self.required_vram_gb, self.required_ram_gb, self.required_disk_gb,
            self.throughput_floor_per_second,
        )):
            raise ValueError("enabled MiniMax H3 requires explicit VRAM/RAM/disk reservations and throughput floor")
        return self


def _strict_finite_number(value: object, label: str) -> object:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, not a boolean or string")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


class Indextts2Settings(_Section):
    """IndexTTS-2 (GPU) diegetic voice synthesis. Disabled by default.

    The reservations are operator admission policy, not measured model minima: no VRAM
    figure for IndexTTS-2 has been measured (spike 05, Finding 5 measured host RAM only).
    """

    enabled: bool = False
    runtime_dir: Path | None = Field(
        None, description="Absolute IndexTTS-2 checkout directory; unset uses shared runtime discovery."
    )
    required_vram_gb: float | None = None
    required_ram_gb: float | None = None
    required_disk_gb: float | None = None
    startup_allowance_seconds: float = Field(300.0, gt=0)
    execution_timeout_seconds: float = Field(900.0, gt=0)
    use_fp16: bool = True

    @field_validator("runtime_dir")
    @classmethod
    def _absolute_indextts2_runtime_dir(cls, value: Path | None) -> Path | None:
        return _absolute_runtime_dir(value, "indextts2.runtime_dir")

    @field_validator("required_vram_gb", "required_ram_gb", "required_disk_gb", mode="before")
    @classmethod
    def _strict_numeric_when_set(cls, value: object) -> object:
        if value is None:
            return value
        _strict_finite_number(value, "IndexTTS-2 reservations")
        if value <= 0:  # type: ignore[operator]
            raise ValueError("IndexTTS-2 reservations must be finite positive values")
        return value

    @field_validator("startup_allowance_seconds", "execution_timeout_seconds", mode="before")
    @classmethod
    def _strict_timeouts(cls, value: object) -> object:
        return _strict_finite_number(value, "IndexTTS-2 timeouts")

    @model_validator(mode="after")
    def _enabled_is_explicit(self) -> Indextts2Settings:
        if self.enabled and any(value is None for value in (
            self.required_vram_gb, self.required_ram_gb, self.required_disk_gb,
        )):
            raise ValueError("enabled IndexTTS-2 requires explicit VRAM/RAM/disk reservations")
        return self


class FreesoundSettings(_Section):
    """OAuth-backed Freesound access, disabled until the operator enables it."""

    enabled: bool = False
    api_terms_basis: Literal["non_commercial", "commercial_licence"] | None = None
    token_file: Path | None = None
    user_agent: str = "shotwright/0.1"
    request_timeout_seconds: float = Field(30.0, gt=0)
    max_attempts: int = Field(3, ge=1, le=5)
    max_download_bytes: int = Field(100 * 1024 * 1024, ge=1024 * 1024)

    @field_validator("user_agent")
    @classmethod
    def _valid_freesound_agent(cls, value: str) -> str:
        if "shotwright" not in value.casefold() or "\r" in value or "\n" in value:
            raise ValueError("user_agent must identify shotwright and contain no line breaks")
        return value

    @field_validator("request_timeout_seconds", mode="before")
    @classmethod
    def _finite_freesound_timeout(cls, value: object) -> object:
        _strict_finite_number(value, "freesound.request_timeout_seconds")
        if value <= 0:  # type: ignore[operator]
            raise ValueError("freesound.request_timeout_seconds must be positive")
        return value

    @model_validator(mode="after")
    def _enabled_freesound_is_configured(self) -> FreesoundSettings:
        if self.enabled and self.api_terms_basis is None:
            raise ValueError("enabled Freesound requires api_terms_basis")
        if self.enabled and self.token_file is None:
            raise ValueError("enabled Freesound requires token_file")
        if self.token_file is not None and not self.token_file.is_absolute():
            raise ValueError("freesound.token_file must be an absolute path")
        return self


class StableAudioSettings(_Section):
    """Admission policy and explicit pins for local Stable Audio 3 Medium."""

    enabled: bool = False
    required_vram_gb: float | None = None
    required_ram_gb: float | None = None
    required_disk_gb: float | None = None
    # Pin hashing (10.4 GB) plus server boot, paid on every take because the worker is
    # shut down after each one. Measured live on 2026-12-04 (spike 33): a 5 s take ran
    # 185.75 s wall with 39.0 s of generation, so about 147 s of startup. 220 s is
    # about 1.5x that, for a cold file cache.
    startup_allowance_seconds: float = Field(220.0, gt=0)
    execution_timeout_seconds: float = Field(600.0, gt=0)
    # Live 0.44.0 /object_info gives EmptyLatentAudio.seconds default 47.6 and max 1000
    # (a UI bound, not a model limit). Only 5 s takes are verified (spike 33); keep the
    # ceiling at 30 s until a longer take is measured.
    max_seconds: float = Field(30.0, gt=0, le=30.0)
    checkpoint_path: Path | None = None
    text_encoder_path: Path | None = None

    @field_validator(
        "required_vram_gb", "required_ram_gb", "required_disk_gb",
        "startup_allowance_seconds", "execution_timeout_seconds", "max_seconds",
        mode="before",
    )
    @classmethod
    def _strict_stable_audio_numbers(cls, value: object) -> object:
        if value is None:
            return value
        _strict_finite_number(value, "stable_audio settings")
        if value <= 0:  # type: ignore[operator]
            raise ValueError("stable_audio numbers must be finite and positive")
        return value

    @field_validator("checkpoint_path", "text_encoder_path")
    @classmethod
    def _absolute_audio_pin(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("Stable Audio pin paths must be absolute")
        return value

    @model_validator(mode="after")
    def _enabled_stable_audio_is_configured(self) -> StableAudioSettings:
        if self.enabled and any(value is None for value in (
            self.required_vram_gb, self.required_ram_gb, self.required_disk_gb,
            self.checkpoint_path, self.text_encoder_path,
        )):
            raise ValueError(
                "enabled Stable Audio requires explicit VRAM/RAM/disk reservations, "
                "checkpoint_path and text_encoder_path"
            )
        return self


_TRELLIS_DETAIL_LEVELS = frozenset({"clutter", "standard", "hero"})


def _strict_reservations_by_detail(value: object, label: str) -> object:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != _TRELLIS_DETAIL_LEVELS:
        levels = ", ".join(sorted(_TRELLIS_DETAIL_LEVELS))
        raise ValueError(f"{label} must specify exactly these detail levels: {levels}")
    for level, number in value.items():
        _strict_finite_number(number, f"{label}.{level}")
        if number <= 0:  # type: ignore[operator]
            raise ValueError(f"{label}.{level} must be finite and positive")
    return value


class TrellisSettings(_Section):
    """Admission and pinned runtime paths for the isolated TRELLIS.2 ComfyUI."""

    enabled: bool = False
    comfyui_root: Path | None = None
    python_exe: Path | None = None
    port: int = Field(8189, ge=1, le=65535)
    rembg_model_path: Path | None = None
    required_vram_gb: dict[Literal["clutter", "standard", "hero"], float] | None = Field(
        None, description="Explicit clutter/standard/hero VRAM GiB reservations; measured starting values are 3/5/7."
    )
    required_ram_gb: dict[Literal["clutter", "standard", "hero"], float] | None = Field(
        None, description="Explicit clutter/standard/hero RAM GiB reservations; measured starting values are 6/8/11."
    )
    required_disk_gb: dict[Literal["clutter", "standard", "hero"], float] | None = Field(
        None, description="Explicit clutter/standard/hero disk GiB reservations; measured starting values are 2/2/2."
    )
    startup_allowance_seconds: float = Field(300.0, gt=0)
    execution_timeout_seconds: float = Field(1200.0, gt=0)

    @field_validator("comfyui_root", "python_exe", "rembg_model_path")
    @classmethod
    def _absolute_trellis_paths(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("TRELLIS paths must be absolute")
        return value

    @field_validator("required_vram_gb", "required_ram_gb", "required_disk_gb", mode="before")
    @classmethod
    def _strict_trellis_reservations(cls, value: object, info: Any) -> object:
        return _strict_reservations_by_detail(value, f"trellis.{info.field_name}")

    @field_validator("startup_allowance_seconds", "execution_timeout_seconds", mode="before")
    @classmethod
    def _strict_trellis_timeouts(cls, value: object, info: Any) -> object:
        _strict_finite_number(value, f"trellis.{info.field_name}")
        if value <= 0:  # type: ignore[operator]
            raise ValueError(f"trellis.{info.field_name} must be finite and positive")
        return value

    @model_validator(mode="after")
    def _enabled_trellis_is_configured(self) -> TrellisSettings:
        if self.enabled and any(value is None for value in (
            self.comfyui_root, self.python_exe, self.rembg_model_path,
            self.required_vram_gb, self.required_ram_gb, self.required_disk_gb,
        )):
            raise ValueError(
                "enabled TRELLIS requires comfyui_root, python_exe, rembg_model_path, "
                "and explicit VRAM/RAM/disk reservations for clutter, standard, and hero"
            )
        return self


class MatfuseSettings(_Section):
    """Admission and pinned local model paths for the MatFuse worker."""

    enabled: bool = False
    python_exe: Path | None = None
    model_dir: Path | None = None
    clip_dir: Path | None = None
    required_vram_gb: float | None = Field(None, description="Explicit VRAM GiB reservation; measured starting value is 3.")
    required_ram_gb: float | None = Field(None, description="Explicit RAM GiB reservation; measured starting value is 4.")
    required_disk_gb: float | None = Field(None, description="Explicit disk GiB reservation; measured starting value is 0.1.")
    execution_timeout_seconds: float = Field(300.0, gt=0)

    @field_validator("python_exe", "model_dir", "clip_dir")
    @classmethod
    def _absolute_matfuse_paths(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("MatFuse paths must be absolute")
        return value

    @field_validator(
        "required_vram_gb", "required_ram_gb", "required_disk_gb", "execution_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _strict_matfuse_numbers(cls, value: object, info: Any) -> object:
        if value is None:
            return None
        _strict_finite_number(value, f"matfuse.{info.field_name}")
        if value <= 0:  # type: ignore[operator]
            raise ValueError(f"matfuse.{info.field_name} must be finite and positive")
        return value

    @model_validator(mode="after")
    def _enabled_matfuse_is_configured(self) -> MatfuseSettings:
        if self.enabled and any(value is None for value in (
            self.python_exe, self.model_dir, self.clip_dir,
            self.required_vram_gb, self.required_ram_gb, self.required_disk_gb,
        )):
            raise ValueError(
                "enabled MatFuse requires python_exe, model_dir, clip_dir, "
                "and explicit VRAM/RAM/disk reservations"
            )
        return self


class AgyReviewSettings(_Section):
    """Executable, model, timeout, and explicit external-upload consent for agy reviews."""

    executable: str = Field("agy", min_length=1)
    model: str = Field("gemini-4-hydrogen-high", min_length=1)
    timeout_sec: int = Field(1800, gt=0, strict=True)
    upload_consent: bool = Field(False, strict=True)

    @field_validator("executable", "model")
    @classmethod
    def _nonempty_agy_strings(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("agy review executable and model must be nonempty and contain no NUL")
        return value


class QwenReviewSettings(_Section):
    """Admission, runtime location, and watchdog policy for queued advisory Qwen reviews."""

    runtime_dir: Path | None = Field(
        None, description="Absolute directory containing env/ and model/; unset uses shared runtime discovery."
    )
    required_vram_gb: float = Field(8.0, gt=0, description="Measured helper admission guard.")
    required_ram_gb: float = Field(6.0, gt=0, description="Measured helper admission guard.")
    required_disk_gb: float = Field(8.0, gt=0, description="Measured helper admission guard.")
    startup_allowance_seconds: float = Field(
        960.0, gt=0, description="One native batch can run for up to its 900-second deadline."
    )
    wall_clock_seconds: float = Field(
        1800.0, gt=0,
        description="A1 unmeasured placeholder; the existing GPU-minute ceiling remains binding.",
    )
    max_interval_seconds: float = Field(
        120.0, gt=0, description="A1 limit: five 25-second windows in two native batches."
    )

    @field_validator("runtime_dir")
    @classmethod
    def _absolute_qwen_runtime_dir(cls, value: Path | None) -> Path | None:
        return _absolute_runtime_dir(value, "qwen_review.runtime_dir")

    @field_validator(
        "required_vram_gb", "required_ram_gb", "required_disk_gb",
        "startup_allowance_seconds", "wall_clock_seconds", "max_interval_seconds",
        mode="before",
    )
    @classmethod
    def _strict_qwen_review_numbers(cls, value: object) -> object:
        _strict_finite_number(value, "qwen_review settings")
        if value <= 0:  # type: ignore[operator]
            raise ValueError("Qwen review settings must be finite positive values")
        return value


class LocationSandboxSettings(_Section):
    """Windows AppContainer controls for script-built Location structures."""

    wall_clock_seconds: float = Field(
        900.0, gt=0,
        description="Maximum elapsed seconds for a sandboxed Blender Location build.",
    )
    profile_name: str = Field(
        "Shotwright.LocationBuilds",
        min_length=1,
        max_length=64,
        description="Persistent Windows AppContainer profile name used for Location builds.",
    )

    @field_validator("profile_name")
    @classmethod
    def _safe_appcontainer_profile_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value):
            raise ValueError("location_sandbox.profile_name may contain only letters, digits, dot, underscore, and hyphen")
        return value

    @field_validator("wall_clock_seconds", mode="before")
    @classmethod
    def _finite_wall_clock(cls, value: object) -> object:
        _strict_finite_number(value, "location_sandbox.wall_clock_seconds")
        if value <= 0:  # type: ignore[operator]
            raise ValueError("location_sandbox.wall_clock_seconds must be finite and positive")
        return value


class ApprovalSettings(_Section):
    #: D1. When false (default), an agent-authored Review is an opinion and approves nothing.
    agent_may_approve: bool = False


class SetupSettings(_Section):
    """Persisted stage choices from ``shotwright setup`` for stages without an ``enabled`` flag."""

    skipped_stages: list[str] = Field(
        default_factory=list,
        description="Stage identifiers explicitly skipped or left unconfigured during setup.",
    )

    @field_validator("skipped_stages")
    @classmethod
    def _clean_skipped_stages(cls, value: list[str]) -> list[str]:
        seen: list[str] = []
        for item in value:
            cleaned = item.strip()
            if not cleaned:
                raise ValueError("setup.skipped_stages entries must be non-empty strings")
            if cleaned not in seen:
                seen.append(cleaned)
        return seen


class Settings(_Section):
    _runtime_secrets: set[str] = PrivateAttr(default_factory=set)
    project_root: Path = Field(Path("projects"), description="Active project root; all writes are contained here.")
    use_windows_share_delete_reads: bool = Field(
        False,
        description=(
            "Opt into slower Windows CreateFileW reads requesting FILE_SHARE_DELETE. "
            "The measured Amendment 2 replacement experiment disproved the original "
            "rationale; this option is retained for evaluation and is not known to fix anything."
        ),
    )
    hosted_video_tier: Literal[1, 2, 3] = Field(1, description="Section 6.2 access tier; 1 = annotate only.")
    binaries: BinariesSettings = BinariesSettings()
    models: ModelsSettings = ModelsSettings()
    image_models: ImageModelSettings = ImageModelSettings()
    server: ServerSettings = ServerSettings()
    upload: UploadLimits = UploadLimits()
    approvals: ApprovalSettings = ApprovalSettings()
    location_sandbox: LocationSandboxSettings = LocationSandboxSettings()
    budget: BudgetSettings = BudgetSettings()
    retention: RetentionSettings = RetentionSettings()
    resources: ResourceSettings = ResourceSettings()
    asset_providers: AssetProviderSettings = AssetProviderSettings()
    minimax_h3: MinimaxH3Settings = MinimaxH3Settings()
    indextts2: Indextts2Settings = Indextts2Settings()
    freesound: FreesoundSettings = FreesoundSettings()
    stable_audio: StableAudioSettings = StableAudioSettings()
    trellis: TrellisSettings = TrellisSettings()
    matfuse: MatfuseSettings = MatfuseSettings()
    agy_review: AgyReviewSettings = AgyReviewSettings()
    qwen_review: QwenReviewSettings = QwenReviewSettings()
    setup: SetupSettings = SetupSettings()
    credentials: dict[str, str] = Field(
        default_factory=dict,
        description="provider name -> NAME of the environment variable holding its secret. Never the secret.",
    )

    @field_validator("credentials")
    @classmethod
    def _credentials_are_env_var_names(cls, credentials: dict[str, str]) -> dict[str, str]:
        for provider, env_name in credentials.items():
            if not _ENV_VAR_NAME.fullmatch(env_name):
                raise ValueError(
                    f"value for {provider!r} must be the NAME of an environment variable "
                    "(letters, digits, underscore), not the secret itself; settings files must not contain secrets"
                )
        return credentials

    @model_validator(mode="after")
    def _disk_thresholds_consistent(self) -> Settings:
        if self.budget.min_free_disk_gb >= self.budget.disk_ceiling_gb:
            raise ValueError(
                "budget.min_free_disk_gb must be smaller than budget.disk_ceiling_gb "
                f"(got {self.budget.min_free_disk_gb} >= {self.budget.disk_ceiling_gb})"
            )
        if self.trellis.enabled and self.trellis.port == self.binaries.comfyui_port:
            raise ValueError("trellis.port must differ from binaries.comfyui_port")
        token_file = self.freesound.token_file
        if token_file is not None:
            candidate = token_file.resolve(strict=False)
            home = Path.home().resolve(strict=False)
            if not candidate.is_relative_to(home):
                raise ValueError("freesound.token_file must be under Path.home()")
            repository = Path(__file__).resolve().parents[2]
            project_root = self.project_root.resolve(strict=False)
            if candidate.is_relative_to(repository) or candidate.is_relative_to(project_root):
                raise ValueError("freesound.token_file must be outside the repository and project roots")
        return self

    def resolve_credential(self, provider: str) -> str:
        """Read a provider's secret from the environment at the moment of use."""
        if provider not in self.credentials:
            raise KeyError(f"No credential configured for {provider!r}; add it under [credentials] in settings.toml")
        env_name = self.credentials[provider]
        value = os.environ.get(env_name)
        if not value:
            raise KeyError(f"Environment variable {env_name} (credential for {provider!r}) is not set")
        return value

    def register_runtime_secret(self, value: str) -> None:
        """Make an in-memory runtime token available to diagnostic redaction."""
        if value:
            self._runtime_secrets.add(value)

    def diagnostic_secrets(self) -> tuple[str, ...]:
        """Return configured credential values and runtime tokens for redaction."""
        values = {value for value in self._runtime_secrets if value}
        values.update(
            value for name in self.credentials.values() if (value := os.environ.get(name))
        )
        return tuple(sorted(values, key=len, reverse=True))


@dataclass(frozen=True)
class SettingIssue:
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.key}: {self.message}"


class SettingsError(Exception):
    """Startup validation failure listing every offending key."""

    def __init__(self, source: str, issues: list[SettingIssue]) -> None:
        self.source = source
        self.issues = issues
        lines = "\n".join(f"  - {issue}" for issue in issues)
        super().__init__(f"Invalid settings in {source}:\n{lines}")


def _issues_from_validation_error(error: ValidationError) -> list[SettingIssue]:
    issues = []
    for item in error.errors():
        key = ".".join(str(part) for part in item["loc"]) or "(root)"
        if item["type"] == "extra_forbidden":
            message = "unknown key; remove it (secrets must not be stored in settings.toml)"
        else:
            message = item["msg"].removeprefix("Value error, ")
        issues.append(SettingIssue(key, message))
    return issues


def parse_settings(raw: dict[str, object], *, source: str = "settings") -> Settings:
    """Validate an already-parsed mapping. Pure: touches no filesystem."""
    try:
        return Settings.model_validate(raw)
    except ValidationError as error:
        raise SettingsError(source, _issues_from_validation_error(error)) from error


def check_paths_exist(settings: Settings) -> list[SettingIssue]:
    """Verify that configured executables and directories exist (startup, not mid-render)."""
    issues: list[SettingIssue] = []
    skipped = set(settings.setup.skipped_stages)
    b = settings.binaries
    if "blender" not in skipped and not b.blender_exe.is_file():
        issues.append(SettingIssue("binaries.blender_exe", f"{b.blender_exe} does not exist; set the Blender path"))
    if "ffmpeg" not in skipped and not (b.ffmpeg_exe.is_file() or shutil.which(str(b.ffmpeg_exe))):
        issues.append(SettingIssue("binaries.ffmpeg_exe", f"{b.ffmpeg_exe} not found on disk or PATH; install FFmpeg or set the path"))
    if "comfyui" not in skipped and not b.comfyui_root.is_dir():
        issues.append(SettingIssue("binaries.comfyui_root", f"{b.comfyui_root} is not a directory; set the ComfyUI install path"))
    if settings.trellis.enabled:
        trellis = settings.trellis
        if trellis.comfyui_root is not None and not trellis.comfyui_root.is_dir():
            issues.append(SettingIssue(
                "trellis.comfyui_root", f"{trellis.comfyui_root} is not a directory; set the TRELLIS ComfyUI install path"
            ))
        if trellis.python_exe is not None and not trellis.python_exe.is_file():
            issues.append(SettingIssue(
                "trellis.python_exe", f"{trellis.python_exe} does not exist; set the TRELLIS Python executable"
            ))
        if trellis.rembg_model_path is not None and not trellis.rembg_model_path.is_file():
            issues.append(SettingIssue(
                "trellis.rembg_model_path", f"{trellis.rembg_model_path} does not exist; set the pinned BRIA ONNX path"
            ))
    if settings.matfuse.enabled:
        matfuse = settings.matfuse
        if matfuse.python_exe is not None and not matfuse.python_exe.is_file():
            issues.append(SettingIssue(
                "matfuse.python_exe", f"{matfuse.python_exe} does not exist; set the MatFuse Python executable"
            ))
        if matfuse.model_dir is not None and not matfuse.model_dir.is_dir():
            issues.append(SettingIssue(
                "matfuse.model_dir", f"{matfuse.model_dir} is not a directory; set the pinned MatFuse model directory"
            ))
        if matfuse.clip_dir is not None and not matfuse.clip_dir.is_dir():
            issues.append(SettingIssue(
                "matfuse.clip_dir", f"{matfuse.clip_dir} is not a directory; set the pinned CLIP model directory"
            ))
    if "comfyui" not in skipped and not settings.image_models.weights_dir.is_dir():
        issues.append(SettingIssue("image_models.weights_dir", f"{settings.image_models.weights_dir} is not a directory; set the pinned image weights path"))
    if not settings.project_root.is_dir():
        issues.append(SettingIssue("project_root", f"{settings.project_root} is not a directory; create it or change the setting"))
    extra = settings.models.extra_model_paths_file
    if extra is not None:
        issues.append(SettingIssue(
            "models.extra_model_paths_file",
            "ambient extra_model_paths_file is forbidden under the pinned-weights policy; remove it",
        ))
    if settings.models.model_roots:
        issues.append(SettingIssue(
            "models.model_roots",
            "ambient model_roots are forbidden under the pinned-weights policy; remove them",
        ))
    return issues


def load_settings(path: Path | str, *, verify_paths: bool = True) -> Settings:
    """Read and validate ``settings.toml``. Raises ``SettingsError`` naming each bad key."""
    path = Path(path)
    source = str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise SettingsError(source, [SettingIssue("(file)", "settings file not found; create it or pass its path")]) from error
    except OSError as error:
        raise SettingsError(source, [SettingIssue("(file)", f"cannot read settings file: {error}")]) from error
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise SettingsError(source, [SettingIssue("(file)", f"not valid TOML: {error}")]) from error

    settings = parse_settings(raw, source=source)
    if verify_paths:
        issues = check_paths_exist(settings)
        if issues:
            raise SettingsError(source, issues)
    return settings


SettingsSource = Literal["flag", "env", "user_default", "builtin_default"]


@dataclass(frozen=True)
class ResolvedSettings:
    """Resolved settings together with the file path and precedence tier used."""

    settings: Settings
    path: Path | None
    source: SettingsSource


def _is_windows() -> bool:
    return os.name == "nt"


def default_settings_dir() -> Path:
    """Return the per-user configuration directory for Shotwright."""
    if _is_windows():
        appdata = os.environ.get("APPDATA", "").strip()
        base = Path(appdata).expanduser() if appdata else Path.home() / "AppData" / "Roaming"
        return base / "Shotwright"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "shotwright"


def default_settings_path() -> Path:
    """Return the per-user ``settings.toml`` path."""
    return default_settings_dir() / "settings.toml"


def resolve_settings_path(explicit: Path | str | None = None) -> tuple[Path | None, SettingsSource]:
    """Resolve settings path: ``--settings`` > ``SHOTWRIGHT_SETTINGS`` > user default > none."""
    if explicit is not None:
        return Path(explicit).expanduser(), "flag"
    env_value = os.environ.get(SETTINGS_ENV, "").strip()
    if env_value:
        return Path(env_value).expanduser(), "env"
    user_default = default_settings_path()
    if user_default.is_file():
        return user_default, "user_default"
    return None, "builtin_default"


def resolve_settings(
    explicit: Path | str | None = None,
    *,
    verify_paths: bool = True,
) -> ResolvedSettings:
    """Load settings using shared CLI/server/MCP resolution order.

    If no settings file is specified or present at the per-user default location,
    built-in ``Settings()`` defaults are returned without path checks so existing
    workflows and tests remain unchanged.
    """
    path, source = resolve_settings_path(explicit)
    if path is None:
        return ResolvedSettings(settings=Settings(), path=None, source=source)
    return ResolvedSettings(
        settings=load_settings(path, verify_paths=verify_paths),
        path=path,
        source=source,
    )
