"""Deterministic, rights-free procedural episode sound stems."""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
import struct
import wave
from array import array
from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from orchestrator.domain.entities import Asset, GenerationRun
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict

SAMPLE_RATE = 48_000
ALGORITHM_VERSION = "1.0.0"
_ASSET_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DEFAULT_EFFECT_DURATION = {"click": 0.12, "thump": 0.45}

SoundKind = Literal[
    "hvac_rumble", "fluorescent_buzz", "mains_hum", "noise_floor", "click", "thump",
]


class SoundLayer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: SoundKind
    start_sec: float = Field(0.0, ge=0, le=180, allow_inf_nan=False)
    duration_sec: float | None = Field(None, gt=0, le=180, allow_inf_nan=False)
    gain_db: float = Field(-18.0, ge=-48, le=6, allow_inf_nan=False)

    @field_validator("start_sec", "duration_sec", "gain_db", mode="before")
    @classmethod
    def _number_not_boolean(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("must be a number, not a boolean")
        return value


class EpisodeSoundRequest(BaseModel):
    """One complete, seeded mono WAV recipe written as a registered audio Asset."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1, max_length=64)
    expected_version: StrictInt = Field(0, ge=0, le=0)
    seed: StrictInt = Field(ge=0, le=2**31 - 1)
    duration_sec: float = Field(gt=0, le=180, allow_inf_nan=False)
    layers: list[SoundLayer] = Field(min_length=1, max_length=8)

    @field_validator("asset_id")
    @classmethod
    def _safe_asset_id(cls, value: str) -> str:
        if not _ASSET_ID.fullmatch(value):
            raise ValueError("asset_id must contain only letters, digits, underscores or hyphens")
        return value

    @field_validator("duration_sec", mode="before")
    @classmethod
    def _duration_not_boolean(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("duration_sec must be a number, not a boolean")
        return value

    @model_validator(mode="after")
    def _layers_fit_episode(self) -> EpisodeSoundRequest:
        if round(self.duration_sec * SAMPLE_RATE) < 1:
            raise ValueError("duration_sec must contain at least one PCM sample")
        for index, layer in enumerate(self.layers):
            end = _layer_end(layer, self.duration_sec)
            if end > self.duration_sec + 1e-9 or round(end * SAMPLE_RATE) <= round(layer.start_sec * SAMPLE_RATE):
                raise ValueError(f"layers[{index}] falls outside duration_sec")
        return self


def _layer_end(layer: SoundLayer, duration_sec: float) -> float:
    if layer.duration_sec is not None:
        return layer.start_sec + layer.duration_sec
    default_duration = _DEFAULT_EFFECT_DURATION.get(layer.kind)
    if default_duration is not None:
        return min(duration_sec, layer.start_sec + default_duration)
    return duration_sec


def generate_episode_sound(store: ProjectStore, request: EpisodeSoundRequest) -> Asset:
    """Create deterministic PCM ambience/effects and persist its provenance and Asset."""
    selected = EpisodeSoundRequest.model_validate(request)
    pcm = _synthesize(selected)
    relative_path = f"assets/audio/{selected.asset_id}/{selected.asset_id}.wav"
    content_hash = hashlib.sha256(pcm).hexdigest()
    run_id = f"episode-sound-{selected.asset_id}"
    recipe = {
        "algorithm": f"procedural_episode_sound@{ALGORITHM_VERSION}",
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "duration_sec": selected.duration_sec,
        "layers": [layer.model_dump(mode="json") for layer in selected.layers],
    }
    generation = GenerationRun(
        run_id=run_id,
        tool="procedural_episode_sound",
        tool_version=ALGORITHM_VERSION,
        invocation=json.dumps(recipe, sort_keys=True, separators=(",", ":")),
        seed=selected.seed,
        settings={"sample_rate": SAMPLE_RATE, "channels": 1, "subtype": "PCM_16"},
        output_paths=[relative_path],
        output_hashes={relative_path: content_hash},
        status="completed",
    )
    asset = Asset(
        asset_id=selected.asset_id,
        type="audio",
        generated=True,
        provider=f"procedural_episode_sound@{ALGORITHM_VERSION}",
        license="procedural",
        file_path=relative_path,
        checksum=content_hash,
        reuse_scope="project",
    )

    with store.command():
        try:
            current_asset, asset_token = store.load_with_version(Asset, selected.asset_id)
        except RecordNotFound:
            current_asset = None
            asset_token = 0
        if current_asset is not None:
            raise VersionConflict(
                f"assets/registry/{selected.asset_id}", selected.expected_version,
                asset_token, current_asset,
            )

        try:
            current_run, run_token = store.load_with_version(GenerationRun, run_id)
        except RecordNotFound:
            current_run = None
            run_token = 0
        if current_run is not None and current_run != generation:
            raise VersionConflict(f"generations/{run_id}", 0, run_token, current_run)

        target = store._root.resolve(relative_path)
        if target.is_file():
            if _sha256_file(target) != content_hash:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"existing generated sound file has a different SHA-256: {relative_path}",
                )
        else:
            store._root.write_bytes(relative_path, pcm)
        if current_run is None:
            store.save(generation, expected_version=0)
        store.save(asset, expected_version=selected.expected_version)
    return asset


def _synthesize(request: EpisodeSoundRequest) -> bytes:
    frame_count = round(request.duration_sec * SAMPLE_RATE)
    mix = array("d", [0.0]) * frame_count
    for layer_index, layer in enumerate(request.layers):
        start = round(layer.start_sec * SAMPLE_RATE)
        end = min(frame_count, round(_layer_end(layer, request.duration_sec) * SAMPLE_RATE))
        count = end - start
        gain = 10 ** (layer.gain_db / 20.0)
        samples = _layer_samples(layer.kind, count, request.seed + layer_index * 104_729)
        for offset, sample in enumerate(samples):
            mix[start + offset] += sample * gain

    peak = max((abs(sample) for sample in mix), default=0.0)
    scale = min(1.0, 0.9 / peak) if peak else 1.0
    pcm = bytearray(frame_count * 2)
    for index, sample in enumerate(mix):
        quantized = round(max(-0.999, min(0.999, sample * scale)) * 32767)
        struct.pack_into("<h", pcm, index * 2, quantized)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return output.getvalue()


def _layer_samples(kind: SoundKind, count: int, seed: int) -> Iterator[float]:
    generator = random.Random(seed)
    if kind == "click":
        decay = max(1, count / 8)
        return (generator.uniform(-1.0, 1.0) * math.exp(-index / decay)
                for index in range(count))
    if kind == "thump":
        return (
            math.sin(2.0 * math.pi * (48.0 - 27.0 * index / max(1, count)) * index / SAMPLE_RATE)
            * math.exp(-7.0 * index / max(1, count)) for index in range(count)
        )
    if kind == "fluorescent_buzz":
        return (
            0.18 * math.sin(2.0 * math.pi * 120.0 * index / SAMPLE_RATE)
            + 0.08 * math.sin(2.0 * math.pi * 240.0 * index / SAMPLE_RATE)
            for index in range(count)
        )
    if kind == "mains_hum":
        return (
            0.35 * math.sin(2.0 * math.pi * 60.0 * index / SAMPLE_RATE)
            + 0.12 * math.sin(2.0 * math.pi * 120.0 * index / SAMPLE_RATE)
            for index in range(count)
        )
    if kind == "hvac_rumble":
        return _filtered_noise(generator, count, alpha=0.012)
    if kind == "noise_floor":
        return _filtered_noise(generator, count, alpha=0.36)
    raise ValueError(f"unsupported procedural sound kind {kind!r}")


def _filtered_noise(generator: random.Random, count: int, *, alpha: float):
    state = 0.0
    for _ in range(count):
        state += alpha * (generator.uniform(-1.0, 1.0) - state)
        yield state


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
