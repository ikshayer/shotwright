"""Private reference-board storage, sampling, and style-bible writes (FR-17/18)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
from typing import BinaryIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError

from orchestrator.domain.base import EvidenceTier, InputKind, ReferenceRole
from orchestrator.domain.entities import (
    Episode,
    Project,
    Reference,
    Shot,
    StyleBible,
    StyleClaim,
)
from orchestrator.platform.containment import (
    UploadLimits,
    UploadRejected,
    validate_upload,
)
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict
from orchestrator.service.perception import (
    _Deadline,
    _audio_stream_duration,
    _measure_audio,
    _probe_media,
)


class ReferenceRequestError(ValueError):
    """A reference or style-bible request violates the supported contract."""


REFERENCE_UPLOAD_LIMITS = UploadLimits()
_REFERENCE_ID = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
_IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_VIDEO_MIME = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm"}
_STYLE_FIELDS = (
    "camera", "composition", "lighting", "temporal_artifacts",
    "sound_and_pacing", "desired", "avoided",
)


def reference_upload_limit(
    input_kind: InputKind | str, *, upload_limits: UploadLimits = REFERENCE_UPLOAD_LIMITS,
) -> int:
    """Return the configured upload byte limit for an image or local video reference."""
    try:
        kind = InputKind(input_kind)
    except ValueError as exc:
        raise ReferenceRequestError(f"unsupported reference input kind {input_kind!r}") from exc
    if kind is InputKind.IMAGE_UPLOAD:
        return upload_limits.max_image_bytes
    if kind is InputKind.VIDEO_UPLOAD:
        return upload_limits.max_video_bytes
    raise ReferenceRequestError("hosted URL references do not accept an uploaded file")


def create_reference(
    store: ProjectStore,
    *,
    reference: Reference,
    expected_version: int = 0,
    content: bytes | None = None,
    filename: str | None = None,
    source: Path | BinaryIO | None = None,
    source_size: int | None = None,
    source_head: bytes | None = None,
    upload_limits: UploadLimits = REFERENCE_UPLOAD_LIMITS,
    ffmpeg_exe: str | Path = "ffmpeg",
    ffprobe_exe: str | Path | None = None,
) -> tuple[Reference, int]:
    """Create a tier-1 hosted annotation or a validated private image/video upload.

    Local upload bytes are written below ``references/media`` through ProjectRoot.
    The caller may omit the digest and path. A supplied digest must match the bytes.
    """
    if expected_version != 0:
        raise ReferenceRequestError("creating a Reference requires expected_version=0")
    _validate_identity(reference)
    if store.versions(Reference, reference.reference_id):
        store.create(reference)
    _validate_scope(store, reference.owner_scope)
    if reference.inspection_tier not in (1, 3):
        raise ReferenceRequestError("inspection tier 2 is disabled; tier 1 is annotation-only")
    if reference.input_kind is InputKind.HOSTED_URL:
        if content is not None or source is not None or filename is not None:
            raise ReferenceRequestError("hosted URL annotations do not accept downloaded content")
        if reference.inspection_tier != 1:
            raise ReferenceRequestError("hosted URLs support tier 1 annotation only")
        if reference.sha256 is not None or reference.copy_retained:
            raise ReferenceRequestError("hosted URL annotations cannot retain media or a media digest")
        created = reference.model_copy(update={"sha256": None, "removed": False})
        with store.command():
            store.create(created)
        return created, 1

    if content is None and source is None:
        raise ReferenceRequestError("local image and video references require an uploaded file")
    if content is None:
        return _create_spooled_reference(
            store, reference=reference, source=source, filename=filename,
            source_size=source_size, source_head=source_head,
            upload_limits=upload_limits, ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
        )
    if filename is None:
        raise ReferenceRequestError("local image and video references require a filename")
    limit = reference_upload_limit(reference.input_kind, upload_limits=upload_limits)
    if len(content) > limit:
        raise UploadRejected(
            f"reference upload exceeds the configured byte limit ({len(content)} > {limit})",
            limit_name="reference_upload_bytes", limit=limit, observed=len(content),
        )
    validated = validate_upload(filename, content[:256], len(content), upload_limits)
    if validated.kind != ("image" if reference.input_kind is InputKind.IMAGE_UPLOAD else "video"):
        raise UploadRejected("uploaded file kind does not match the reference input_kind")
    media_duration = _validate_local_media(
        content, validated.extension, reference.input_kind, upload_limits,
        ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
    )
    digest = hashlib.sha256(content).hexdigest()
    if reference.sha256 is not None and reference.sha256 != digest:
        raise ReferenceRequestError("provided reference SHA-256 does not match uploaded bytes")
    if reference.inspection_tier == 3 and reference.attestation is None:
        raise ReferenceRequestError("tier 3 local video requires the creator's attestation")
    if reference.inspection_tier == 3 and reference.input_kind is not InputKind.VIDEO_UPLOAD:
        raise ReferenceRequestError("tier 3 is reserved for an explicitly attested local video")
    media_area = "authorized_samples" if reference.inspection_tier == 3 else "media"
    relative = f"references/{media_area}/{reference.reference_id}/v0001{validated.extension}"
    created = reference.model_copy(update={
        "path_or_url": relative,
        "sha256": digest,
        "media_duration_sec": media_duration,
        "copy_retained": True,
        "removed": False,
        "analysis_status": "not_inspected",
    })
    with store.command():
        if store.versions(Reference, reference.reference_id):
            # Let the canonical store raise its standard 409 with the current record.
            store.create(created)
        root = store._root
        target = root.resolve(relative)
        if target.exists():
            existing = root.read_bytes(relative)
            if hashlib.sha256(existing).hexdigest() != digest:
                raise ReferenceRequestError(
                    "a prior interrupted upload left different bytes at the reference path; use a new reference_id"
                )
        else:
            root.write_bytes(relative, content)
        try:
            store.create(created)
        except BaseException:
            # The content is immutable and harmless if persistence fails. It remains
            # private, contained, and can be reclaimed by explicit project maintenance.
            raise
    return created, 1


def _create_spooled_reference(
    store: ProjectStore,
    *,
    reference: Reference,
    source: Path | BinaryIO | None,
    filename: str | None,
    source_size: int | None,
    source_head: bytes | None,
    upload_limits: UploadLimits,
    ffmpeg_exe: str | Path,
    ffprobe_exe: str | Path | None,
) -> tuple[Reference, int]:
    if source is None or filename is None:
        raise ReferenceRequestError("spooled reference upload needs a source and filename")
    if isinstance(source, Path):
        source_size = source.stat().st_size
        with source.open("rb") as stream:
            source_head = stream.read(256)
    elif source_size is None or source_head is None:
        raise ReferenceRequestError("spooled file objects need measured size and a content header")
    if type(source_size) is not int or source_size <= 0:
        raise ReferenceRequestError("reference upload must contain at least one byte")
    limit = reference_upload_limit(reference.input_kind, upload_limits=upload_limits)
    if source_size > limit:
        raise UploadRejected(
            f"reference upload exceeds the configured byte limit ({source_size} > {limit})",
            limit_name="reference_upload_bytes", limit=limit, observed=source_size,
        )
    validated = validate_upload(filename, source_head, source_size, upload_limits)
    expected_kind = "image" if reference.input_kind is InputKind.IMAGE_UPLOAD else "video"
    if validated.kind != expected_kind:
        raise UploadRejected("uploaded file kind does not match the reference input_kind")
    source_digest = _hash_upload_source(source)
    if reference.sha256 is not None and reference.sha256 != source_digest:
        raise ReferenceRequestError("provided reference SHA-256 does not match uploaded bytes")
    if reference.inspection_tier == 3 and (
        reference.input_kind is not InputKind.VIDEO_UPLOAD or reference.attestation is None
    ):
        raise ReferenceRequestError("tier 3 requires an explicitly attested local video")
    media_area = "authorized_samples" if reference.inspection_tier == 3 else "media"
    relative = f"references/{media_area}/{reference.reference_id}/v0001{validated.extension}"
    with store.command():
        if store.versions(Reference, reference.reference_id):
            store.create(reference)
        root = store._root
        target = root.resolve(relative)
        existed_before = target.exists()
        original_position: int | None = None
        try:
            if existed_before:
                digest = _hash_file(target)
                if target.stat().st_size != source_size or digest != source_digest:
                    raise ReferenceRequestError(
                        "a prior interrupted upload left different bytes; use a new reference_id"
                    )
            else:
                if isinstance(source, Path):
                    with source.open("rb") as stream:
                        root.write_stream(relative, stream)
                else:
                    try:
                        original_position = source.tell()
                        source.seek(0)
                    except (AttributeError, OSError) as exc:
                        raise ReferenceRequestError("multipart reference source must be seekable") from exc
                    root.write_stream(relative, source)
                if target.stat().st_size != source_size:
                    raise ReferenceRequestError("reference upload changed while being copied")
                digest = _hash_file(target)
                if digest != source_digest:
                    raise ReferenceRequestError("reference upload changed while being copied")
            if reference.sha256 is not None and reference.sha256 != digest:
                raise ReferenceRequestError("provided reference SHA-256 does not match uploaded bytes")
            media_duration = _validate_local_media(
                target, validated.extension, reference.input_kind, upload_limits,
                ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
            )
            if media_duration is not None:
                if reference.start_sec is not None and reference.start_sec >= media_duration:
                    raise ReferenceRequestError("reference start_sec must fall inside the uploaded video")
                if reference.end_sec is not None and reference.end_sec > media_duration:
                    raise ReferenceRequestError("reference end_sec exceeds the uploaded video duration")
        except BaseException:
            if not existed_before:
                target.unlink(missing_ok=True)
            raise
        finally:
            if original_position is not None and not isinstance(source, Path):
                source.seek(original_position)
        created = reference.model_copy(update={
            "path_or_url": relative,
            "sha256": digest,
            "media_duration_sec": media_duration,
            "copy_retained": True,
            "removed": False,
            "analysis_status": "not_inspected",
        })
        store.create(created)
    return created, 1


def revise_reference(
    store: ProjectStore, *, reference: Reference, expected_version: int,
) -> tuple[Reference, int]:
    """Append reference annotations or a removal marker while retaining old versions."""
    _validate_identity(reference)
    current, token = store.load_with_version(Reference, reference.reference_id)
    if token != expected_version:
        raise VersionConflict(f"Reference {reference.reference_id}", expected_version, token, current)
    _validate_scope(store, reference.owner_scope)
    if current.removed:
        raise ReferenceRequestError("a removed Reference cannot be revised")
    if reference.input_kind != current.input_kind or reference.path_or_url != current.path_or_url:
        raise ReferenceRequestError("changing a Reference media source requires a new reference_id")
    if reference.sha256 != current.sha256:
        raise ReferenceRequestError("a Reference media digest is immutable")
    # Creation alone decides inspection access, retention and measured duration, under
    # its upload checks (hosted URLs stay tier 1; tier 3 needs an attested local video
    # stored under authorized_samples). A revision only annotates.
    for field in ("inspection_tier", "attestation", "copy_retained", "media_duration_sec"):
        if getattr(reference, field) != getattr(current, field):
            raise ReferenceRequestError(
                f"a Reference {field} is fixed at creation; create a new reference_id to change it"
            )
    if reference.version == current.version:
        reference = reference.model_copy(update=current.next_version())
    elif reference.version != current.version + 1 or reference.supersedes != current.version:
        raise ReferenceRequestError("Reference revision must name the current version and supersede it")
    with store.command():
        store.revise(reference, expected_version=expected_version)
    return reference, token + 1


def remove_reference(
    store: ProjectStore, *, reference_id: str, expected_version: int,
) -> tuple[Reference, int]:
    """Soft-remove a reference by appending a version, keeping prior media and records."""
    current, token = store.load_with_version(Reference, reference_id)
    if token != expected_version:
        raise VersionConflict(f"Reference {reference_id}", expected_version, token, current)
    if current.removed:
        raise ReferenceRequestError("Reference is already removed")
    removed = current.model_copy(update={**current.next_version(), "removed": True})
    return revise_reference(store, reference=removed, expected_version=expected_version)


def get_reference(
    store: ProjectStore, *, reference_id: str, version: int | None = None,
) -> tuple[Reference, int]:
    """Read a reference head or retained historical content version and verify its file."""
    reference, token = store.load_with_version(Reference, reference_id, version=version)
    _verify_reference_file(store, reference)
    return reference, token


def list_references(
    store: ProjectStore, *, owner_scope: str | None = None,
) -> list[tuple[Reference, int]]:
    """List active Reference heads, optionally restricted to one owner scope."""
    active: list[tuple[Reference, int]] = []
    for reference_id in store.ids(Reference):
        reference, token = store.load_with_version(Reference, reference_id)
        if reference.removed or (owner_scope is not None and reference.owner_scope != owner_scope):
            continue
        _verify_reference_file(store, reference)
        active.append((reference, token))
    return active


def sample_reference(
    store: ProjectStore,
    *,
    reference_id: str,
    ffmpeg_exe: str | Path = "ffmpeg",
    ffprobe_exe: str | Path | None = None,
    max_frames: int = 6,
) -> dict[str, Any]:
    """Return bounded frames and simple metrics for a local mood reference.

    Hosted tier-1 references return an explicit uninspected result without network
    access. Framing references are rejected and cannot enter style interpretation.
    """
    if type(max_frames) is not int or not 1 <= max_frames <= 12:
        raise ReferenceRequestError("max_frames must be an integer from 1 through 12")
    reference, _ = get_reference(store, reference_id=reference_id)
    if reference.role is ReferenceRole.FRAMING:
        raise ReferenceRequestError("framing references are excluded from style sampling")
    base: dict[str, Any] = {
        "reference_id": reference.reference_id,
        "version": reference.version,
        "evidence_tier": "reported" if reference.input_kind is InputKind.HOSTED_URL else "observed",
        "inspection_tier": reference.inspection_tier,
        "source": reference.path_or_url,
        "sha256": reference.sha256,
    }
    if reference.input_kind is InputKind.HOSTED_URL:
        return {
            **base,
            "analysis_status": "not_inspected",
            "reason": "hosted URL tier 1 stores creator annotations and permitted metadata only",
            "frames": [],
            "metrics": {"permitted_metadata": reference.permitted_metadata},
        }
    path = _verify_reference_file(store, reference)
    suffix = path.suffix.lower()
    if reference.input_kind is InputKind.IMAGE_UPLOAD:
        data = store._root.read_bytes(reference.path_or_url)
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            source_width, source_height = image.size
            image.thumbnail((960, 960), Image.Resampling.LANCZOS)
            sample_width, sample_height = image.size
            metrics = _frame_metrics(image)
            sample = io.BytesIO()
            image.convert("RGB").save(sample, format="JPEG", quality=85, optimize=True)
            sample_bytes = sample.getvalue()
        return {
            **base,
            "analysis_status": "inspected",
            "frames": [{"timestamp_sec": 0.0, "mime_type": "image/jpeg",
                        "data_base64": base64.b64encode(sample_bytes).decode("ascii"),
                        "width": sample_width, "height": sample_height,
                        "source_width": source_width, "source_height": source_height,
                        "metrics": metrics}],
            "metrics": {"source_width": source_width, "source_height": source_height,
                        "sample_width": sample_width, "sample_height": sample_height,
                        "format": suffix.lstrip(".")},
        }
    return _sample_video(path, reference, ffmpeg_exe=ffmpeg_exe,
                         ffprobe_exe=ffprobe_exe, max_frames=max_frames, base=base)


def write_style_bible(
    store: ProjectStore, *, bible: StyleBible, expected_version: int,
) -> tuple[StyleBible, int]:
    """Create or revise a provenance-checked StyleBible and clear inherited approval."""
    project = store.load(Project)
    if project.project_id != bible.project_id:
        raise ReferenceRequestError(
            f"StyleBible project_id {bible.project_id!r} does not match this project"
        )
    try:
        current, token = store.load_with_version(StyleBible, bible.project_id)
    except RecordNotFound:
        if expected_version != 0 or bible.version != 1 or bible.supersedes is not None:
            raise ReferenceRequestError("creating a StyleBible requires version=1 and expected_version=0")
        if bible.approval_review_id is not None:
            raise ReferenceRequestError("StyleBible approval is recorded only by the approval service")
        bible = _validate_style_claims(store, bible)
        with store.command():
            store.create(bible)
        return bible, 1
    if token != expected_version:
        raise VersionConflict(f"StyleBible {bible.project_id}", expected_version, token, current)
    if bible.approval_review_id is not None:
        raise ReferenceRequestError("StyleBible approval is recorded only by the approval service")
    bible = _validate_style_claims(store, bible)
    if bible.version == current.version:
        bible = bible.model_copy(update=current.next_version())
    elif bible.version != current.version + 1 or bible.supersedes != current.version:
        raise ReferenceRequestError("StyleBible revision must name the current version and supersede it")
    with store.command():
        store.revise(bible, expected_version=expected_version)
    return bible, token + 1


def _validate_identity(reference: Reference) -> None:
    if not _REFERENCE_ID.fullmatch(reference.reference_id):
        raise ReferenceRequestError("reference_id must contain 1-96 letters, digits, underscores, or hyphens")
    if reference.inspection_tier == 2:
        raise ReferenceRequestError("inspection tier 2 is disabled until hosted inspection is implemented")
    if reference.input_kind is InputKind.HOSTED_URL:
        parts = urlsplit(reference.path_or_url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ReferenceRequestError("hosted references require a credential-free https URL")


def _validate_scope(store: ProjectStore, owner_scope: str) -> None:
    if owner_scope == "project":
        store.load(Project)
        return
    if owner_scope.startswith("episode:"):
        episode_id = owner_scope.removeprefix("episode:")
        if not episode_id or "/" in episode_id:
            raise ReferenceRequestError("episode scope must be episode:<episode_id>")
        store.load(Episode, episode_id)
        return
    if owner_scope.startswith("shot:"):
        binding = owner_scope.removeprefix("shot:")
        episode_id, separator, shot_id = binding.partition("/")
        if not separator or not episode_id or not shot_id or "/" in shot_id:
            raise ReferenceRequestError("shot scope must be shot:<episode_id>/<shot_id>")
        store.load(Shot, shot_id, episode_id=episode_id)
        return
    raise ReferenceRequestError("owner_scope must be project, episode:<id>, or shot:<episode_id>/<shot_id>")


def _validate_local_media(
    content: bytes | Path,
    extension: str,
    kind: InputKind,
    limits: UploadLimits,
    *,
    ffmpeg_exe: str | Path,
    ffprobe_exe: str | Path | None,
) -> float | None:
    if kind is InputKind.IMAGE_UPLOAD:
        if extension not in _IMAGE_MIME:
            raise UploadRejected("reference images support PNG, JPEG, and WebP formats")
        try:
            with Image.open(io.BytesIO(content) if isinstance(content, bytes) else content) as image:
                image.verify()
            with Image.open(io.BytesIO(content) if isinstance(content, bytes) else content) as image:
                width, height = image.size
                image.load()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
            raise UploadRejected(f"image decoder rejected the uploaded file: {exc}") from exc
        if max(width, height) > limits.max_image_long_edge_px:
            raise UploadRejected(
                f"image long edge {max(width, height)} exceeds {limits.max_image_long_edge_px} pixels",
                limit_name="max_image_long_edge_px", limit=limits.max_image_long_edge_px,
                observed=max(width, height),
            )
        return None
    if extension not in _VIDEO_MIME:
        raise UploadRejected("reference videos support MP4, MOV, and WebM formats")
    probe_exe = _resolve_ffprobe(ffmpeg_exe, ffprobe_exe)
    demuxer = {".mp4": "mov", ".mov": "mov", ".webm": "matroska"}[extension]
    try:
        command = [probe_exe, "-hide_banner", "-v", "error", "-protocol_whitelist", "file"]
        if isinstance(content, bytes):
            command.extend(("-protocol_whitelist", "file,pipe", "-f", demuxer, "-show_entries",
                            "format=duration:stream=codec_type,width,height,avg_frame_rate",
                            "-of", "json", "pipe:0"))
            result = subprocess.run(command, input=content, capture_output=True, timeout=45, check=False)
        else:
            command.extend(("-f", demuxer, "-show_entries", "format=duration:stream=codec_type,width,height,avg_frame_rate",
                            "-of", "json", str(content)))
            result = subprocess.run(command, capture_output=True, timeout=45, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                       f"ffprobe could not inspect reference upload: {exc}", cause=exc) from exc
    if result.returncode:
        raise UploadRejected(f"ffprobe rejected reference video: {result.stderr.decode('utf-8', 'replace')[:300]}")
    try:
        payload = json.loads(result.stdout.decode("utf-8"))
        duration = float(payload["format"]["duration"])
        video = next(row for row in payload["streams"] if row.get("codec_type") == "video")
        width, height = int(video["width"]), int(video["height"])
    except (KeyError, TypeError, ValueError, StopIteration, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadRejected(f"ffprobe returned invalid reference video metadata: {exc}") from exc
    if not math.isfinite(duration) or duration <= 0 or width <= 0 or height <= 0:
        raise UploadRejected("reference video must have a positive duration and dimensions")
    if duration > limits.max_video_seconds:
        raise UploadRejected(
            f"video duration {duration:.3f}s exceeds {limits.max_video_seconds:.3f}s",
            limit_name="max_video_seconds", limit=limits.max_video_seconds, observed=duration,
        )
    return duration


def _resolve_ffprobe(ffmpeg_exe: str | Path, ffprobe_exe: str | Path | None) -> str:
    if ffprobe_exe is not None:
        return str(ffprobe_exe)
    ffmpeg = Path(ffmpeg_exe)
    located = shutil.which(str(ffmpeg)) if not ffmpeg.is_file() else str(ffmpeg.resolve())
    if located:
        sibling = Path(located).with_name("ffprobe" + Path(located).suffix)
        if sibling.is_file():
            return str(sibling)
    found = shutil.which("ffprobe")
    if found:
        return found
    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ffprobe is required to validate local video references")


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_upload_source(source: Path | BinaryIO) -> str:
    digest = hashlib.sha256()
    if isinstance(source, Path):
        with source.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()
    try:
        position = source.tell()
        source.seek(0)
    except (AttributeError, OSError) as exc:
        raise ReferenceRequestError("multipart reference source must be seekable") from exc
    try:
        while chunk := source.read(1024 * 1024):
            if not isinstance(chunk, bytes):
                raise ReferenceRequestError("multipart reference source must be a binary stream")
            digest.update(chunk)
    finally:
        source.seek(position)
    return digest.hexdigest()


def _verify_reference_file(store: ProjectStore, reference: Reference) -> Path | None:
    if reference.input_kind is InputKind.HOSTED_URL:
        return None
    if not reference.sha256:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"local Reference {reference.reference_id!r} has no SHA-256 receipt")
    media_area = "authorized_samples" if reference.inspection_tier == 3 else "media"
    extensions = _IMAGE_MIME if reference.input_kind is InputKind.IMAGE_UPLOAD else _VIDEO_MIME
    allowed_paths = {
        f"references/{media_area}/{reference.reference_id}/v0001{extension}"
        for extension in extensions
    }
    if reference.path_or_url.replace("\\", "/") not in allowed_paths:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"local Reference {reference.reference_id!r} has an invalid private media path")
    try:
        path = store._root.resolve(reference.path_or_url)
        actual = _hash_file(path)
    except (OSError, ValueError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"local Reference {reference.reference_id!r} cannot be read: {exc}", cause=exc) from exc
    if actual != reference.sha256:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"local Reference {reference.reference_id!r} SHA-256 changed")
    return path


def _sample_video(
    path: Path,
    reference: Reference,
    *,
    ffmpeg_exe: str | Path,
    ffprobe_exe: str | Path | None,
    max_frames: int,
    base: dict[str, Any],
) -> dict[str, Any]:
    demuxer = {".mp4": "mov", ".mov": "mov", ".webm": "matroska"}[path.suffix.lower()]
    probe_exe = _resolve_ffprobe(ffmpeg_exe, ffprobe_exe)
    try:
        probe = subprocess.run(
            [probe_exe, "-hide_banner", "-v", "error", "-protocol_whitelist", "file",
             "-f", {".mp4": "mov", ".mov": "mov", ".webm": "matroska"}[path.suffix.lower()],
             "-show_entries", "format=duration,bit_rate:stream=codec_type,width,height,avg_frame_rate",
             "-of", "json", str(path)], capture_output=True, timeout=45, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                       f"ffprobe failed while sampling a local reference: {exc}", cause=exc) from exc
    if probe.returncode:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"ffprobe could not read reference {reference.reference_id!r}")
    try:
        payload = json.loads(probe.stdout.decode("utf-8"))
        duration = float(payload["format"]["duration"])
        video = next(row for row in payload["streams"] if row.get("codec_type") == "video")
        width, height = int(video["width"]), int(video["height"])
        rate = str(video.get("avg_frame_rate", "0/0"))
    except (KeyError, TypeError, ValueError, StopIteration, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"ffprobe returned invalid reference metadata: {exc}", cause=exc) from exc
    if duration <= 0 or width <= 0 or height <= 0:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "reference video has invalid dimensions or duration")
    range_start = reference.start_sec or 0.0
    range_end = min(reference.end_sec or duration, duration)
    if range_start >= duration or range_end <= range_start:
        raise ReferenceRequestError("annotated reference timestamp range falls outside the video")
    selected_duration = range_end - range_start
    count = min(max_frames, max(1, math.ceil(selected_duration / 3)))
    timestamps = [range_start + selected_duration * (index + 0.5) / count for index in range(count)]
    frames: list[dict[str, Any]] = []
    for timestamp in timestamps:
        try:
            result = subprocess.run(
                [str(ffmpeg_exe), "-hide_banner", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                 "-ss", f"{timestamp:.6f}", "-f", demuxer, "-i", str(path), "-frames:v", "1", "-vf", "scale=960:-2",
                 "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
                capture_output=True, timeout=60, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"ffmpeg failed extracting reference frame at {timestamp:.3f}s: {exc}", cause=exc) from exc
        if result.returncode or not result.stdout:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"ffmpeg returned no frame at reference timestamp {timestamp:.3f}s")
        try:
            with Image.open(io.BytesIO(result.stdout)) as frame:
                frame.load()
                metrics = _frame_metrics(frame)
                frame_width, frame_height = frame.size
        except (UnidentifiedImageError, OSError) as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"ffmpeg returned an invalid reference frame: {exc}", cause=exc) from exc
        frames.append({
            "timestamp_sec": round(timestamp, 6), "mime_type": "image/jpeg",
            "data_base64": base64.b64encode(result.stdout).decode("ascii"),
            "width": frame_width, "height": frame_height,
            "source_width": width, "source_height": height, "metrics": metrics,
        })
    bit_rate = payload["format"].get("bit_rate")
    probe_result = _probe_media(
        path, demuxer=demuxer, ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
        deadline=_Deadline(), require_video=True,
    )
    if probe_result.audio is None:
        audio_metrics: dict[str, Any] = {"present": False}
    else:
        audio_metrics = {
            "present": True,
            **_measure_audio(
                path, demuxer=demuxer, ffmpeg_exe=ffmpeg_exe, deadline=_Deadline(),
                audio=probe_result.audio,
                stream_duration=_audio_stream_duration(probe_result.audio, probe_result.duration_sec),
            ),
        }
    return {
        **base,
        "analysis_status": "inspected",
        "frames": frames,
        "metrics": {
            "width": width, "height": height, "fps": rate,
            "duration_sec": duration,
            "sampled_range_sec": [range_start, range_end],
            "bitrate_bps": int(bit_rate) if bit_rate not in (None, "N/A") else None,
            "sample_count": len(frames),
            "audio": audio_metrics,
        },
    }


def _frame_metrics(image: Image.Image) -> dict[str, float | bool]:
    gray = image.convert("L").resize((min(160, image.width), min(120, image.height)))
    pixels = gray.tobytes()
    mean = sum(pixels) / len(pixels)
    variance = sum((value - mean) ** 2 for value in pixels) / len(pixels)
    width, height = gray.size
    rows = [pixels[row * width:(row + 1) * width] for row in range(height)]
    edges: list[int] = []
    for y in range(height):
        for x in range(width):
            value = 0
            if x + 1 < width:
                value += abs(rows[y][x + 1] - rows[y][x])
            if y + 1 < height:
                value += abs(rows[y + 1][x] - rows[y][x])
            edges.append(value)
    threshold = 8
    top_black = sum(value < threshold for value in rows[0]) / width > 0.98
    bottom_black = sum(value < threshold for value in rows[-1]) / width > 0.98
    return {
        "mean_luma": round(mean / 255, 6),
        "contrast_stddev": round(math.sqrt(variance) / 255, 6),
        "edge_energy": round(sum(edges) / (len(edges) * 510), 6),
        "letterbox_edge_suspected": top_black or bottom_black,
    }


def _validate_style_claims(store: ProjectStore, bible: StyleBible) -> StyleBible:
    updated: dict[str, list[StyleClaim]] = {}
    for field_name in _STYLE_FIELDS:
        updated[field_name] = [
            _validate_style_claim(store, claim, field_name)
            for claim in getattr(bible, field_name)
        ]
    return bible.model_copy(update=updated)


def _validate_style_claim(store: ProjectStore, claim: StyleClaim, field_name: str) -> StyleClaim:
    if claim.evidence_tier is EvidenceTier.CREATOR:
        if claim.reference_id is None:
            if claim.reference_version is not None or claim.inspection_tier is not None:
                raise ReferenceRequestError("an unlinked creator claim cannot pin a reference version or tier")
            return claim
    elif claim.reference_id is None:
        raise ReferenceRequestError(f"{field_name} claim at evidence tier {claim.evidence_tier} requires a reference_id")
    if claim.reference_id is None:
        return claim
    reference, _ = get_reference(
        store, reference_id=claim.reference_id, version=claim.reference_version,
    )
    if reference.removed:
        raise ReferenceRequestError(f"style claim references removed Reference {claim.reference_id!r}")
    if reference.role is ReferenceRole.FRAMING:
        raise ReferenceRequestError("framing references cannot be evidence for style-bible claims")
    if claim.timestamp_sec is not None:
        if reference.start_sec is not None and claim.timestamp_sec < reference.start_sec:
            raise ReferenceRequestError("claim timestamp precedes the annotated reference range")
        if reference.end_sec is not None and claim.timestamp_sec > reference.end_sec:
            raise ReferenceRequestError("claim timestamp follows the annotated reference range")
        if reference.media_duration_sec is not None and claim.timestamp_sec >= reference.media_duration_sec:
            raise ReferenceRequestError("claim timestamp falls beyond the local media duration")
    if claim.inspection_tier is not None and claim.inspection_tier != reference.inspection_tier:
        raise ReferenceRequestError("claim inspection_tier does not match its pinned Reference version")
    if claim.evidence_tier is EvidenceTier.OBSERVED:
        if reference.input_kind is InputKind.HOSTED_URL:
            raise ReferenceRequestError("observed claims require a local mood reference")
        if reference.input_kind is InputKind.VIDEO_UPLOAD and claim.timestamp_sec is None:
            raise ReferenceRequestError("observed video claims require a timestamp")
    elif (claim.evidence_tier is EvidenceTier.REPORTED
          and not reference.notes.strip() and not reference.permitted_metadata):
        raise ReferenceRequestError("reported claims require creator notes on the cited reference")
    return claim.model_copy(update={
        "reference_version": reference.version,
        "inspection_tier": reference.inspection_tier,
    })
