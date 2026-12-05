"""Shot-bound Stable Audio take composition, readiness and persistence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from orchestrator.adapters.comfyui.audio_workflow import StableAudioRequest
from orchestrator.adapters.comfyui.profiles import STABLE_AUDIO_PINS, PinSpec
from orchestrator.domain.entities import Asset, GenerationRun, Job, Project, Shot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict

__all__ = [
    "StableAudioBody",
    "StableAudioRequestError",
    "StableAudioSetupError",
    "compose_stable_audio_request",
    "effective_stable_audio_settings",
    "inspect_stable_audio",
    "persist_stable_audio_success",
    "persist_stable_audio_terminal",
    "submit_stable_audio",
]

_MAX_AUDIO_BYTES_MARGIN = 1024
_TOOL = "comfyui-stable-audio"
_ASSET_PROVIDER = "stable-audio-3-medium"
_ASSET_LICENSE = "Stability-AI-Community-License-output"
_MODEL_LICENSE = "Stability AI Community License (Stable Audio 3 Medium, revision 75aad88)"


class StableAudioRequestError(ValueError):
    """A request cannot be bound to the requested Shot or runtime policy."""


class StableAudioSetupError(RuntimeError):
    """Stable Audio is disabled or its operator admission settings are incomplete."""


class StableAudioBody(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    prompt: str = Field(min_length=1, max_length=1000)
    negative_prompt: str = Field("", max_length=1000)
    seconds: float = Field(gt=0)
    seed: StrictInt = Field(ge=0, le=2**31 - 1)
    steps: StrictInt = Field(8, ge=1, le=50)
    cfg: float = Field(1.0, ge=0, le=10)
    sampler: Literal["lcm"] = "lcm"
    expected_version: StrictInt = Field(ge=1)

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


def effective_stable_audio_settings(settings: Settings) -> Settings:
    policy = settings.stable_audio
    if not policy.enabled:
        raise StableAudioRequestError(
            "stable_audio is disabled; set [stable_audio] enabled = true"
        )
    if any(value is None or value <= 0 for value in (
        policy.required_vram_gb, policy.required_ram_gb, policy.required_disk_gb,
    )):
        raise StableAudioSetupError("Stable Audio requires explicit positive VRAM/RAM/disk reservations")
    if policy.checkpoint_path is None or policy.text_encoder_path is None:
        raise StableAudioSetupError("Stable Audio requires absolute checkpoint_path and text_encoder_path pins")
    budget = settings.budget.model_copy(update={
        "retries_per_shot": 0,
        "per_shot_wall_clock_seconds": policy.startup_allowance_seconds + policy.execution_timeout_seconds,
    })
    resources = settings.resources.model_copy(update={
        "startup_allowance_seconds": policy.startup_allowance_seconds,
        "throughput_floor_per_second": 0.0,
    })
    return settings.model_copy(update={"budget": budget, "resources": resources})


def inspect_stable_audio(settings: Settings) -> dict[str, Any]:
    """Presence and expected size only; inspection never hashes weights or starts ComfyUI."""
    configured = _pin_paths(settings)
    pins = {}
    for spec in STABLE_AUDIO_PINS:
        path = configured[spec.role]
        present = path is not None and path.is_file()
        size = path.stat().st_size if present else None
        pins[spec.role] = {
            "present": present,
            "size_matches": bool(present and size == spec.bytes),
            "expected_bytes": spec.bytes,
            "observed_bytes": size,
        }
    policy = settings.stable_audio
    return {
        "enabled": policy.enabled,
        "pins": pins,
        "limits": {
            "max_seconds": policy.max_seconds,
            "execution_timeout_seconds": policy.execution_timeout_seconds,
            "required_vram_gb": policy.required_vram_gb,
            "required_ram_gb": policy.required_ram_gb,
            "required_disk_gb": policy.required_disk_gb,
        },
    }


def compose_stable_audio_request(
    store: ProjectStore,
    *,
    shot_id: str,
    episode_id: str,
    body: StableAudioBody,
    run_id: str,
) -> StableAudioRequest:
    if not isinstance(body, StableAudioBody):
        try:
            body = StableAudioBody.model_validate(body)
        except ValidationError as exc:
            raise StableAudioRequestError(str(exc)) from exc
    store.load(Project)
    with store.command():
        shot, token = store.load_with_version(Shot, shot_id, episode_id=episode_id)
        if token != body.expected_version:
            raise VersionConflict(f"episodes/{episode_id}/shots/{shot_id}", body.expected_version, token, shot)
        asset_id = f"stable-audio-{run_id}"
        try:
            current, version = store.load_with_version(Asset, asset_id)
        except RecordNotFound:
            pass
        else:
            raise VersionConflict(f"assets/registry/{asset_id}", 0, version, current)
        try:
            return StableAudioRequest(
                shot_id=shot_id,
                episode_id=episode_id,
                shot_version=shot.version,
                run_id=run_id,
                prompt=body.prompt,
                negative_prompt=body.negative_prompt,
                seconds=body.seconds,
                seed=body.seed,
                steps=body.steps,
                cfg=body.cfg,
                sampler=body.sampler,
            )
        except ValidationError as exc:
            raise StableAudioRequestError(str(exc)) from exc


def submit_stable_audio(
    job_runner: Any,
    project_id: str,
    store: ProjectStore,
    settings: Settings,
    *,
    shot_id: str,
    episode_id: str,
    body: StableAudioBody,
    run_id: str,
) -> tuple[Any, StableAudioRequest]:
    """Bind and enqueue one generated take without changing Shot lifecycle state."""
    policy = settings.stable_audio
    effective_stable_audio_settings(settings)
    if not isinstance(body, StableAudioBody):
        try:
            body = StableAudioBody.model_validate(body)
        except ValidationError as exc:
            raise StableAudioRequestError(str(exc)) from exc
    audio_request = compose_stable_audio_request(
        store,
        shot_id=shot_id,
        episode_id=episode_id,
        body=body,
        run_id=run_id,
    )
    if audio_request.seconds > policy.max_seconds:
        raise StableAudioRequestError(
            f"seconds exceeds settings.stable_audio.max_seconds ({policy.max_seconds:g})"
        )
    projected_bytes = audio_request.seconds * 44_100 * 2 * 3 + _MAX_AUDIO_BYTES_MARGIN
    if projected_bytes > settings.upload.max_audio_bytes:
        max_duration = max(
            0.0,
            (settings.upload.max_audio_bytes - _MAX_AUDIO_BYTES_MARGIN) / (44_100 * 2 * 3),
        )
        raise StableAudioRequestError(
            "requested WAV exceeds upload.max_audio_bytes; maximum duration at 44.1 kHz stereo "
            f"24-bit PCM is approximately {max_duration:.2f} seconds"
        )
    from orchestrator.service.runner import AdapterKind, AdapterRequest

    request = AdapterRequest(
        kind=AdapterKind.GENERATE_AUDIO,
        payload={"request": audio_request, "expected_version": body.expected_version},
        record_id=shot_id,
        record_version=audio_request.shot_version,
        episode_id=episode_id,
        required_vram_gb=float(policy.required_vram_gb or 0),
        required_ram_gb=float(policy.required_ram_gb or 0),
        required_disk_gb=float(policy.required_disk_gb or 0),
    )
    job = job_runner.submit(project_id, request)
    return job, audio_request


def persist_stable_audio_success(store: ProjectStore, job: Job, result: Any,
                                 request: StableAudioRequest) -> Asset:
    from orchestrator.adapters.comfyui.audio_runner import StableAudioResult
    from orchestrator.adapters.audio_wav import inspect_audio_wav

    request = StableAudioRequest.model_validate(request.model_dump(mode="python"))
    if (not isinstance(result, StableAudioResult) or result.run_id != request.run_id
            or job.run_id != request.run_id or job.shot_id != request.shot_id):
        raise StableAudioRequestError("Stable Audio result run_id and Shot binding must match the request")
    root = store._root
    expected_run_dir = _run_dir(request)
    if (result.run_dir != expected_run_dir
            or result.wav_path != f"{expected_run_dir}/attempt-0001/audio.wav"
            or result.generation_run.run_id != request.run_id
            or result.generation_run.status != "completed"
            or result.generation_run.tool != _TOOL):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Stable Audio receipt does not match its run")
    output_paths = result.generation_run.output_paths
    hashes = {}
    for relative in output_paths:
        path = root.resolve(relative)
        if not path.is_file():
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Stable Audio output is missing: {relative}")
        digest = _sha256(path)
        if result.generation_run.output_hashes.get(relative) != digest:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Stable Audio output hash changed: {relative}")
        hashes[relative] = digest
    wav = inspect_audio_wav(root.resolve(result.wav_path), max_bytes=root.resolve(result.wav_path).stat().st_size)
    if (hashes.get(result.wav_path) != result.wav_sha256
            or wav.samplerate != result.samplerate or wav.channels != result.channels
            or not math.isclose(wav.duration_sec, result.duration_sec, rel_tol=0, abs_tol=1e-6)):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Stable Audio WAV facts changed before Asset registration")
    with store.command():
        try:
            current, version = store.load_with_version(Asset, request.asset_id)
        except RecordNotFound:
            pass
        else:
            raise VersionConflict(f"assets/registry/{request.asset_id}", 0, version, current)
        store.save(result.generation_run, expected_version=0)
        asset = Asset(
            asset_id=request.asset_id,
            type="audio",
            generated=True,
            provider=_ASSET_PROVIDER,
            license=_ASSET_LICENSE,
            model_or_voice_license=_MODEL_LICENSE,
            file_path=result.wav_path,
            checksum=hashes[result.wav_path],
            reuse_scope="project",
        )
        store.save(asset, expected_version=0)
    return asset


def persist_stable_audio_terminal(store: ProjectStore, job: Job, request: StableAudioRequest,
                                  *, status: str) -> GenerationRun:
    if status not in {"failed", "cancelled"}:
        raise ValueError("terminal Stable Audio status must be failed or cancelled")
    root = store._root
    try:
        existing, token = store.load_with_version(GenerationRun, request.run_id)
    except RecordNotFound:
        existing = None
        token = None
    directory = _run_dir(request)
    audio_rel = f"{directory}/attempt-0001/audio.wav"
    if existing is not None:
        if existing.status != "completed":
            return existing
        try:
            store.load(Asset, f"stable-audio-{request.run_id}")
        except RecordNotFound:
            pass
        else:
            return existing
    discarded = False
    try:
        audio_path = root.resolve(audio_rel)
        discarded = audio_path.is_file()
        audio_path.unlink(missing_ok=True)
    except OSError:
        raise JobError(JobErrorKind.DISK_EXHAUSTED, "partial Stable Audio WAV could not be removed") from None
    metadata_rel = f"{directory}/attempt-0001/metadata.json"
    if root.resolve(metadata_rel).is_file():
        try:
            metadata = json.loads(root.read_text(metadata_rel, encoding="utf-8"))
        except (OSError, ValueError):
            metadata = {}
        if isinstance(metadata, dict):
            metadata["status"] = status
            if discarded:
                metadata["take_discarded"] = True
            root.write_text(metadata_rel, json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    if existing is not None:
        kept = [path for path in existing.output_paths
                if path != audio_rel and root.resolve(path).is_file()]
        repaired = existing.model_copy(update={
            "status": status,
            "output_paths": kept,
            "output_hashes": {path: _sha256(root.resolve(path)) for path in kept
                              if path in existing.output_hashes},
        })
        store.save(GenerationRun.model_validate(repaired.model_dump()), expected_version=token)
        return repaired
    outputs = [
        f"{directory}/attempt-0001/{name}"
        for name in ("workflow.json", "object-info.json", "metadata.json")
        if root.resolve(f"{directory}/attempt-0001/{name}").is_file()
    ]
    workflow_rel = f"{directory}/attempt-0001/workflow.json"
    invocation = root.read_text(workflow_rel, encoding="utf-8") if workflow_rel in outputs else ""
    hashes = {path: _sha256(root.resolve(path)) for path in outputs}
    log_path = f"{directory}/attempt-0001/job.jsonl"
    tool_version = "0.44.0"
    generation = GenerationRun(
        run_id=request.run_id,
        tool=_TOOL,
        tool_version=tool_version,
        invocation=invocation,
        seed=request.seed,
        settings=_settings_record(request, {}),
        output_paths=outputs,
        output_hashes=hashes,
        log_path=log_path if root.resolve(log_path).is_file() else None,
        status=status,
        resource_metrics={key: float(value) for key, value in job.resource_metrics.items()},
    )
    with store.command():
        store.save(generation, expected_version=0)
    return generation


def pin_paths(settings: Settings) -> dict[str, Path | None]:
    return _pin_paths(settings)


def _pin_paths(settings: Settings) -> dict[str, Path | None]:
    policy = settings.stable_audio
    return {
        "checkpoint": policy.checkpoint_path,
        "text_encoder": policy.text_encoder_path,
    }


def pin_specs() -> tuple[PinSpec, ...]:
    return STABLE_AUDIO_PINS


def settings_record(request: StableAudioRequest, pin_records: dict[str, dict[str, Any]],
                    comfyui_version: str) -> dict[str, str | bool | int | float]:
    return _settings_record(request, pin_records, comfyui_version)


def _settings_record(request: StableAudioRequest, pin_records: dict[str, dict[str, Any]],
                     comfyui_version: str = "0.44.0") -> dict[str, str | bool | int | float]:
    settings: dict[str, str | bool | int | float] = {
        "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
        "negative_prompt_sha256": hashlib.sha256(request.negative_prompt.encode("utf-8")).hexdigest(),
        "seconds": request.seconds,
        "steps": request.steps,
        "cfg": request.cfg,
        "sampler": request.sampler,
        "scheduler": "simple",
        "comfyui_version": comfyui_version,
    }
    for role, prefix in (("checkpoint", "pin_checkpoint"), ("text_encoder", "pin_text_encoder")):
        record = pin_records.get(role)
        if not isinstance(record, dict):
            continue
        if isinstance(record.get("sha256"), str):
            settings[f"{prefix}_sha256"] = record["sha256"]
        if type(record.get("bytes")) is int:
            settings[f"{prefix}_bytes"] = record["bytes"]
    return settings


def _run_dir(request: StableAudioRequest) -> str:
    return f"generated/stable_audio/{request.shot_id}/v{request.shot_version:04d}/{request.run_id}"


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
