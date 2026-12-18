"""Register an externally rendered Blender master as an immutable ShotOutput."""

from __future__ import annotations

import hashlib
import math
import uuid
from fractions import Fraction
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import Episode, ExternalMasterProvenance, Shot, ShotOutput, ShotOutputKind
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.compose import invalidate_current_shot_for_new_master
from orchestrator.service.dependencies import _pending_error, validated_cascades
from orchestrator.service.perception import _Deadline, _VIDEO_DEMUXERS, _probe_media
from orchestrator.store.json_store import ProjectStore, VersionConflict


class MasterImportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=0, strict=True)
    shot_version: int = Field(ge=1, strict=True)
    video_path: str = Field(min_length=1, max_length=1024)
    video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_scene_path: str = Field(min_length=1, max_length=1024)
    source_scene_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    blender_version: str = Field(min_length=1, max_length=256)
    rights_basis: str = Field(
        min_length=1,
        max_length=2048,
        description=(
            "Rights evidence for the external scene and video. This value is always recorded. "
            "Publication clearance requires it to start exactly with `cleared: ` followed by "
            "nonblank evidence; any other value remains recorded and blocks publication."
        ),
    )

    @field_validator("video_path", "source_scene_path")
    @classmethod
    def relative_paths(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("path must not contain NUL")
        posix = PurePosixPath(value.replace("\\", "/"))
        if any(part.casefold() == "references" for part in posix.parts):
            raise ValueError("reference media cannot be registered as a master")
        return value

    @field_validator("blender_version", "rights_basis")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contained_file(store: ProjectStore, relative: str) -> Path:
    path = store._root.resolve(relative)
    if any(part.casefold() == "references" for part in path.relative_to(store._root.path).parts):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "reference media cannot be registered as a master")
    if not path.is_file():
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"source file does not exist or is not regular: {relative}")
    return path


def register_external_master(
    store: ProjectStore, *, episode_id: str, shot_id: str,
    body: MasterImportBody, ffmpeg_exe: str | Path,
) -> tuple[ShotOutput, int]:
    """Copy, verify, probe, then append a historical or current Shot master receipt."""
    store.load(Episode, episode_id)
    store.load(Shot, shot_id, episode_id=episode_id, version=body.shot_version)
    outputs = store.list_shot_outputs(shot_id, episode_id=episode_id)
    if len(outputs) != body.expected_version:
        # The append remains authoritative; this early check avoids copying on a stale token.
        current = outputs[-1] if outputs else store.load(Shot, shot_id, episode_id=episode_id)
        raise VersionConflict(f"shot_outputs/{episode_id}/{shot_id}", body.expected_version, len(outputs), current)

    video_src = _contained_file(store, body.video_path)
    scene_src = _contained_file(store, body.source_scene_path)
    if video_src.suffix.casefold() not in {".mkv", ".mp4", ".mov"}:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video_path must end in .mkv, .mp4, or .mov")
    if scene_src.suffix.casefold() != ".blend":
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "source_scene_path must end in .blend")
    if video_src.stat().st_size <= 0 or scene_src.stat().st_size <= 0:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video and Blender scene files must be nonempty")

    output_id = f"external-{uuid.uuid4().hex}"
    extension = video_src.suffix.lower()
    video_rel = f"generated/imported-masters/{output_id}/master{extension}"
    scene_rel = f"generated/imported-masters/{output_id}/source.blend"
    receipt_rel = store._shot_output_path(
        episode_id, shot_id, body.expected_version + 1, output_id
    )
    try:
        with video_src.open("rb") as video_stream:
            store._root.write_stream(video_rel, video_stream)
        with scene_src.open("rb") as scene_stream:
            store._root.write_stream(scene_rel, scene_stream)
        if _hash(store._root.resolve(video_rel)) != body.video_sha256:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "copied video SHA-256 does not match video_sha256")
        if _hash(store._root.resolve(scene_rel)) != body.source_scene_sha256:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "copied Blender scene SHA-256 does not match source_scene_sha256")

        demuxer = _VIDEO_DEMUXERS[extension]
        probe = _probe_media(store._root.resolve(video_rel), demuxer=demuxer,
                             ffmpeg_exe=ffmpeg_exe, ffprobe_exe=None,
                             deadline=_Deadline(), require_video=True)
        video_streams = [row for row in probe.streams if row.get("codec_type") == "video"
                         and not row.get("disposition", {}).get("attached_pic")]
        if len(video_streams) != 1:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video must contain exactly one normal video stream")
        video = video_streams[0]
        width, height = video.get("width"), video.get("height")
        if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video stream dimensions must be positive integers")
        def parse_rate(value: object) -> Fraction | None:
            try:
                candidate = Fraction(str(value))
            except (ValueError, ZeroDivisionError, TypeError, OverflowError):
                return None
            return candidate if candidate > 0 else None

        fps = parse_rate(video.get("avg_frame_rate")) or parse_rate(video.get("r_frame_rate"))
        if fps is None:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video stream frame rate is invalid")
        stream_duration = video.get("duration")
        if stream_duration in (None, "N/A"):
            duration = probe.duration_sec
        else:
            try:
                duration = float(stream_duration)
            except (TypeError, ValueError, OverflowError) as exc:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video stream duration is invalid", cause=exc) from exc
            if not math.isfinite(duration) or duration <= 0:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "video stream duration must be positive and finite")
        raw_frames = video.get("nb_frames")
        frame_count = int(raw_frames) if raw_frames not in (None, "N/A") and str(raw_frames).isdigit() and int(raw_frames) > 0 else None

        output = ShotOutput(
            output_id=output_id, episode_id=episode_id, shot_id=shot_id,
            record_version=body.shot_version, kind=ShotOutputKind.MASTER,
            relative_path=video_rel, content_sha256=body.video_sha256,
            engine_id="blender-external", engine_build=body.blender_version,
            external_master=ExternalMasterProvenance(
                source_scene_path=scene_rel, source_scene_sha256=body.source_scene_sha256,
                rights_basis=body.rights_basis, width=width, height=height,
                frame_rate=f"{fps.numerator}/{fps.denominator}",
                duration_sec=duration, frame_count=frame_count,
            ),
        )
        with store.command():
            validated_cascades(store)
            pending = store.cascades(pending_only=True)
            matching_cascade_ids: list[str] = []
            unrelated = False
            for plan in pending:
                if (
                    plan.get("entity_type") == "MasterInvalidation"
                    and plan.get("before") == {
                        "episode_id": episode_id,
                        "shot_id": shot_id,
                        "shot_version": body.shot_version,
                    }
                ):
                    matching_cascade_ids.append(plan["cascade_id"])
                else:
                    unrelated = True
            if unrelated:
                _pending_error(store)
            current_outputs = store.list_shot_outputs(shot_id, episode_id=episode_id)
            if len(current_outputs) != body.expected_version:
                current_head = (
                    current_outputs[-1]
                    if current_outputs
                    else store.load(Shot, shot_id, episode_id=episode_id)
                )
                raise VersionConflict(
                    f"shot_outputs/{episode_id}/{shot_id}",
                    body.expected_version,
                    len(current_outputs),
                    current_head,
                )
            episode, _ = store.load_with_version(Episode, episode_id)
            shot, shot_token = store.load_with_version(Shot, shot_id, episode_id=episode_id)
            cut_gate_active = (
                episode.approved_cut_version is not None
                or episode.approved_cut_output_id is not None
                or episode.approval_review_id is not None
            )
            needs_invalidation = shot.version == body.shot_version and (
                shot.status in {ShotStatus.REVIEW, ShotStatus.APPROVED}
                or (shot.status is ShotStatus.POST_STALE and cut_gate_active)
            )
            if needs_invalidation and not matching_cascade_ids:
                cascade_id = uuid.uuid4().hex
                store.record_cascade({
                    "cascade_id": cascade_id,
                    "entity_type": "MasterInvalidation",
                    "before": {
                        "episode_id": episode_id,
                        "shot_id": shot_id,
                        "shot_version": body.shot_version,
                    },
                    "after": {
                        "episode_id": episode_id,
                        "shot_id": shot_id,
                        "shot_version": body.shot_version,
                        "output_id": output_id,
                    },
                    "expected_version": shot_token,
                    "episode_ids": [episode_id],
                    "affected": [{
                        "episode_id": episode_id,
                        "shot_id": shot_id,
                        "version": body.shot_version,
                        "scope": "post",
                    }],
                })
                matching_cascade_ids.append(cascade_id)
            invalidate_current_shot_for_new_master(
                store,
                episode_id=episode_id,
                shot_id=shot_id,
                record_version=body.shot_version,
            )
            token = store.append_shot_output(output, expected_version=body.expected_version)
            for cascade_id in matching_cascade_ids:
                store.complete_cascade(cascade_id)
        return output, token
    except BaseException as error:
        try:
            store._root.resolve(receipt_rel).stat()
        except FileNotFoundError:
            for relative in (video_rel, scene_rel):
                try:
                    store._root.resolve(relative).unlink(missing_ok=True)
                except BaseException as cleanup_error:
                    error.add_note(
                        f"Could not clean up unpublished import artifact {relative!r}: {cleanup_error}"
                    )
        except BaseException as check_error:
            error.add_note(
                f"Could not determine whether ShotOutput receipt {receipt_rel!r} was published; "
                f"retained imported artifacts: {check_error}"
            )
        raise
