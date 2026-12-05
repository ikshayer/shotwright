"""Project-bound Freesound search and licence-aware audio acquisition."""

from __future__ import annotations

import hashlib
import errno
import json
import math
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from orchestrator.adapters.freesound.client import classify_licence, search_freesound as _search
from orchestrator.adapters.freesound.http import FreesoundHTTP
from orchestrator.adapters.freesound.models import (
    FreesoundAcquireRequest,
    FreesoundConfigurationError,
    FreesoundSearchRequest,
    FreesoundSearchResult,
    FreesoundSound,
)
from orchestrator.adapters.audio_wav import inspect_audio_wav
from orchestrator.domain.entities import Asset, Project
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.service.assets import register_asset
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict

__all__ = [
    "FreesoundRequestError",
    "acquire_freesound_sound",
    "search_freesound",
]

_METADATA_FIELDS = ",".join((
    "id", "name", "username", "license", "url", "type", "samplerate", "channels",
    "bitdepth", "duration", "filesize", "previews",
))
_MIN_FREE_BYTES = 64 * 1024 * 1024


class FreesoundRequestError(ValueError):
    """A safe request-level refusal, such as unsupported channel count."""


def search_freesound(
    store: ProjectStore,
    settings: Settings,
    request: FreesoundSearchRequest,
    *,
    http: FreesoundHTTP | None = None,
) -> FreesoundSearchResult:
    request = _validate(FreesoundSearchRequest, request)
    store.load(Project)
    _require_enabled(settings)
    return _search(http or FreesoundHTTP(settings), settings, request)


def acquire_freesound_sound(
    store: ProjectStore,
    settings: Settings,
    request: FreesoundAcquireRequest,
    *,
    http: FreesoundHTTP | None = None,
) -> Asset:
    request = _validate(FreesoundAcquireRequest, request)
    store.load(Project)
    _require_enabled(settings)
    if request.expected_version != 0:
        raise FreesoundRequestError("a new Freesound Asset requires expected_version=0")
    assert request.asset_id is not None
    _reject_existing_asset(store, request.asset_id)

    transport = http or FreesoundHTTP(settings)
    metadata = transport.get_json(f"/sounds/{request.sound_id}/", {"fields": _METADATA_FIELDS})
    sound = _fresh_sound(metadata)
    if sound.sound_id != request.sound_id:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound returned metadata for a different sound")
    if sound.channels > 2:
        raise FreesoundRequestError("only mono or stereo sounds are supported")
    if sound.filesize > settings.freesound.max_download_bytes:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound original exceeds max_download_bytes")
    sample_rate = _sample_rate(sound.samplerate)
    estimated = _estimated_wav_bytes(sound, sample_rate)
    _check_disk(store, sound.filesize, estimated)

    original, extension = transport.get_original(
        request.sound_id, max_bytes=settings.freesound.max_download_bytes,
    )
    if not isinstance(original, bytes) or not original:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound original is empty or not binary")
    if len(original) > settings.freesound.max_download_bytes:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound original exceeds max_download_bytes")
    _check_disk(store, len(original), estimated)

    root = store._root
    original_sha = hashlib.sha256(original).hexdigest()
    original_rel = f"assets/provider_cache/{original_sha}"
    normalized_rel = f"assets/provider_cache/normalised/{uuid.uuid4().hex}.wav"
    output_path = root.resolve(normalized_rel)
    codec = "pcm_s16le" if sound.bitdepth in (8, 16) else "pcm_s24le"
    try:
        if root.resolve(original_rel).exists():
            if hashlib.sha256(root.read_bytes(original_rel)).hexdigest() != original_sha:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound content cache checksum mismatch")
        else:
            root.write_bytes(original_rel, original)
        _check_disk(store, 0, estimated)
        root.make_dir("assets/provider_cache/normalised")
        version = _ffmpeg_version(settings)
        root.write_with(normalized_rel, lambda target: _normalise(
            settings, root.resolve(original_rel), target, codec, sample_rate, sound.channels,
        ))
        wav_path = root.resolve(normalized_rel)
        size = wav_path.stat().st_size
        if size > settings.upload.max_audio_bytes:
            bit_depth = 16 if codec == "pcm_s16le" else 24
            seconds = settings.upload.max_audio_bytes / (sample_rate * sound.channels * (bit_depth // 8))
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                "normalised WAV exceeds upload.max_audio_bytes; at the source rate and channel count "
                f"the duration limit is approximately {seconds:.2f} seconds",
            )
        wav = inspect_audio_wav(wav_path, max_bytes=settings.upload.max_audio_bytes)
        normalized_sha = _sha256_file(wav_path)
        original_format = extension.lower().lstrip(".") if isinstance(extension, str) and extension else ""
        if original_format == "bin":
            original_format = ""
        original_format = original_format or sound.original_format
        if original_format.startswith("."):
            original_format = original_format[1:]
        manifest = {
            "provider": "freesound",
            "sound_id": sound.sound_id,
            "source_url": sound.source_url,
            "username": sound.username,
            "licence": sound.licence,
            "licence_url": sound.licence_url,
            "original_format": original_format,
            "original_sha256": original_sha,
            "original_filesize": len(original),
            "ffmpeg_version": version,
            "normalised_sha256": normalized_sha,
            "samplerate": wav.samplerate,
            "channels": wav.channels,
            "duration_sec": wav.duration_sec,
            "api_terms_basis": settings.freesound.api_terms_basis,
            "acquired_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_rel = (
            f"assets/provider_cache/manifests/{request.asset_id}-{uuid.uuid4().hex}.json"
        )
        root.write_bytes(
            manifest_rel,
            (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        )
        return register_asset(
            store,
            wav_path,
            filename="audio.wav",
            asset_id=request.asset_id,
            asset_type="audio",
            generated=False,
            provider="freesound",
            source_url=sound.source_url,
            license=sound.licence,
            attribution=sound.attribution,
            attribution_surface_required=sound.licence in {"CC-BY-3.0", "CC-BY-4.0"},
            reuse_scope="project",
            expected_version=request.expected_version,
        )
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise JobError(JobErrorKind.DISK_EXHAUSTED,
                           "Freesound acquisition ran out of disk space") from None
        raise
    finally:
        output_path.unlink(missing_ok=True)


def _validate(model, value):
    try:
        if isinstance(value, model):
            return model.model_validate(value.model_dump(mode="python"))
        return model.model_validate(value)
    except ValidationError as exc:
        raise FreesoundRequestError(str(exc)) from exc


def _require_enabled(settings: Settings) -> None:
    if not settings.freesound.enabled:
        raise FreesoundConfigurationError(
            "freesound is disabled; set [freesound] enabled = true"
        )
    if settings.freesound.api_terms_basis is None:
        raise FreesoundConfigurationError("Freesound api_terms_basis is missing")


def _reject_existing_asset(store: ProjectStore, asset_id: str) -> None:
    try:
        current, token = store.load_with_version(Asset, asset_id)
    except RecordNotFound:
        return
    raise VersionConflict(f"assets/registry/{asset_id}", 0, token, current)


def _fresh_sound(payload: object) -> FreesoundSound:
    if not isinstance(payload, dict):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound sound metadata is invalid")
    licence = classify_licence(payload.get("license"))
    if licence is None:
        raise JobError(JobErrorKind.UNRESOLVED_LICENSE, "Freesound sound has no supported CC0 or CC-BY licence")
    try:
        from orchestrator.adapters.freesound.client import _sound

        return _sound(payload, licence)
    except (KeyError, TypeError, ValueError, ValidationError):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound sound metadata is invalid") from None


def _sample_rate(value: float) -> int:
    if not math.isfinite(value) or not value.is_integer() or value <= 0:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound source sample rate is invalid")
    return int(value)


def _estimated_wav_bytes(sound: FreesoundSound, sample_rate: int) -> int:
    bits = 16 if sound.bitdepth in (8, 16) else 24
    return math.ceil(sound.duration_sec * sample_rate * sound.channels * (bits // 8)) + 44


def _check_disk(store: ProjectStore, raw_bytes: int, wav_bytes: int) -> None:
    try:
        free = shutil.disk_usage(store._root.path).free
    except OSError:
        raise JobError(JobErrorKind.DISK_EXHAUSTED, "project free disk space could not be checked") from None
    required = raw_bytes + wav_bytes + _MIN_FREE_BYTES
    if free < required:
        raise JobError(
            JobErrorKind.DISK_EXHAUSTED,
            f"audio acquisition needs {required} bytes of free disk including its safety reserve",
        )


def _input_demuxer(source: Path) -> str:
    """Name the FFmpeg demuxer for an untrusted original from its magic bytes.

    Never let FFmpeg probe the format itself: a crafted upload could select a playlist or
    concat demuxer that reads local files or opens network URLs.
    """
    with source.open("rb") as handle:
        head = handle.read(12)
    if head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    if head[4:8] == b"ftyp":
        return "mov"
    raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound original is not a supported audio container")


def _normalise(settings: Settings, source: Path, output: Path, codec: str,
               samplerate: int, channels: int) -> None:
    command = [
        str(settings.binaries.ffmpeg_exe), "-nostdin", "-v", "error",
        "-protocol_whitelist", "file", "-f", _input_demuxer(source), "-i", str(source),
        "-map", "0:a:0", "-vn", "-c:a", codec, "-ar", str(samplerate), "-ac", str(channels),
        str(output),
    ]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, check=False, timeout=300)
    except (OSError, subprocess.SubprocessError):
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "FFmpeg could not normalise the Freesound original") from None
    if result.returncode != 0:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound original could not be decoded by FFmpeg")


def _ffmpeg_version(settings: Settings) -> str:
    try:
        result = subprocess.run(
            [str(settings.binaries.ffmpeg_exe), "-version"], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "FFmpeg version could not be read") from None
    if result.returncode != 0 or not result.stdout:
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "FFmpeg version could not be read")
    return result.stdout.decode("utf-8", errors="replace").splitlines()[0][:300]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
