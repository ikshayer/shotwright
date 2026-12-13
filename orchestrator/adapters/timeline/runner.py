"""Display-aspect-aware, supervised FFmpeg episode assembly."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from orchestrator.adapters.postprofile.profile import (
    OverlaySpec,
    PostProfileSpec,
    clock_pts_expression,
    serialize_clock_drawtext_filter,
)
from orchestrator.adapters.audiopost.profile import (
    LoudnessMeasurementError,
    parse_loudnorm_report,
)
from orchestrator.domain.entities import ShotOutput, ShotOutputKind, Timeline
from orchestrator.platform.containment import ContainmentError, ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.ffmpeg_identity import normalize_ffmpeg_identity
from orchestrator.platform.settings import Settings


class ProcessSupervisor(Protocol):
    """The child-process surface required from the owning job supervisor."""

    def launch(
        self, command: list[str], *, popen: Callable[..., subprocess.Popen[bytes]] | None = None,
        **kwargs: object,
    ) -> subprocess.Popen[bytes]: ...

    def clear_process(self, process: subprocess.Popen[bytes]) -> None: ...

    def stopped(self) -> bool: ...

    def stop_for(self, reason: JobErrorKind) -> bool: ...


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    sample_aspect_ratio: Fraction
    frame_rate: Fraction
    duration: Fraction
    start_time: Fraction = Fraction(0)

    @property
    def display_aspect_ratio(self) -> Fraction:
        return Fraction(self.width, self.height) * self.sample_aspect_ratio


@dataclass(frozen=True)
class TimelineAssemblyResult:
    relative_path: str
    log_path: str
    content_sha256: str
    ffmpeg_identity: str
    argv: tuple[str, ...]
    narrative_duration_sec: float = 0.0
    credit_duration_sec: float = 0.0


@dataclass(frozen=True)
class _Segment:
    kind: str
    duration: Fraction
    shot_id: str | None = None
    media: MediaInfo | None = None
    card_text: str | None = None
    card_text_file: Path | None = None
    card_fontsize: int = 32


def build_assembly_command(
    ffmpeg_exe: Path,
    *,
    timeline: Timeline,
    shot_outputs: Mapping[str, ShotOutput],
    media_info: Mapping[str, MediaInfo],
    source_paths: Mapping[str, Path],
    profile: PostProfileSpec,
    shot_profiles: Mapping[str, PostProfileSpec] | None = None,
    clock_offset_seconds: float = 0.0,
    output: Path,
    font_path: Path | None = None,
    card_text_files: Mapping[int, tuple[Path, int]] | None = None,
    audio_sources: Sequence[Path] = (),
    audio_loudnorm_filter: str | None = None,
) -> list[str]:
    """Build a deterministic CFR concat-filter command for one persisted Timeline."""
    width, height = profile.storage_resolution
    fps = profile.output_fps
    target_sar = _parse_ratio(profile.sample_aspect_ratio, "delivery sample aspect ratio")
    if width <= 0 or height <= 0 or fps <= 0:
        raise _invalid("delivery resolution and frame rate must be positive")
    if len(audio_sources) != len(timeline.audio_tracks):
        raise _invalid("audio_sources must bind every ordered Timeline.audio_tracks entry")
    if not timeline.entries:
        raise _invalid(f"Timeline for episode {timeline.episode_id!r} has no entries")
    if not math.isfinite(clock_offset_seconds) or clock_offset_seconds < 0:
        raise _invalid("clock_offset_seconds must be finite and nonnegative")

    segments: list[_Segment] = []
    cursor = Fraction(0)
    card_text_files = card_text_files or {}
    for entry_index, entry in enumerate(timeline.entries):
        start = Fraction(str(entry.start_sec))
        duration = Fraction(str(entry.duration_sec))
        if start < cursor:
            raise _invalid(
                f"Timeline entry at {entry.start_sec}s overlaps or is out of order; overlaps are unsupported"
            )
        if start > cursor:
            segments.append(_Segment("pause", start - cursor))
        if entry.type == "shot":
            if not entry.ref:
                raise _invalid("Timeline shot entry is missing its shot reference")
            output_receipt = shot_outputs.get(entry.ref)
            media = media_info.get(entry.ref)
            if output_receipt is None:
                raise _invalid(f"Shot {entry.ref!r} has no delivered artifact; run degrade_media first")
            if output_receipt.kind is not ShotOutputKind.DEGRADED:
                raise _invalid(f"Shot {entry.ref!r} receipt is not a delivered degraded output")
            if media is None:
                raise _invalid(f"Shot {entry.ref!r} has no probed video metadata")
            if duration - media.duration > Fraction(1, 1) / media.frame_rate:
                raise _invalid(
                    f"Timeline duration {entry.duration_sec}s exceeds delivered media duration "
                    f"{float(media.duration):.6f}s for Shot {entry.ref!r}"
                )
            segments.append(_Segment(
                "shot", duration, shot_id=entry.ref, media=media,
            ))
        elif entry.type == "pause":
            if entry.ref is not None:
                raise _invalid("Timeline pause entry must not carry a reference")
            segments.append(_Segment("pause", duration))
        elif entry.type == "card":
            if not entry.ref:
                raise _invalid("Timeline card entry must store its text in ref")
            if font_path is None:
                raise _invalid("Timeline card needs a contained font file from the delivery PostProfile")
            if any((ord(char) < 32 and char != "\n") or ord(char) == 127 for char in entry.ref):
                raise _invalid("Timeline card text may contain line breaks but no control characters")
            if "\n" in entry.ref and entry_index not in card_text_files:
                raise _invalid("multiline cards require a contained textfile reference")
            if entry_index in card_text_files:
                text_file, fontsize = card_text_files[entry_index]
                if fontsize <= 0 or not text_file.is_file():
                    raise _invalid("Timeline card text file is missing or fontsize is invalid")
                segments.append(_Segment("card", duration, card_text_file=text_file, card_fontsize=fontsize))
            else:
                segments.append(_Segment("card", duration, card_text=entry.ref))
        else:
            raise _invalid(f"Timeline entry type {entry.type!r} is unsupported; use shot, card, or pause")
        cursor = start + duration

    arguments = [
        str(ffmpeg_exe), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
        "-fflags", "+bitexact",
    ]
    for segment in segments:
        if segment.kind == "shot":
            source = source_paths.get(segment.shot_id or "")
            if source is None:
                raise _invalid(f"Shot {segment.shot_id!r} has no contained source path")
            arguments.extend(("-i", str(source)))
        else:
            color = f"color=c=black:s={width}x{height}:r={fps}:d={_format_seconds(segment.duration)}"
            arguments.extend(("-f", "lavfi", "-i", color))

    for source in audio_sources:
        if not source.is_file():
            raise _invalid(f"registered audio source is missing: {source}")
        arguments.extend(("-i", str(source)))

    filter_parts: list[str] = []
    labels: list[str] = []
    for index, segment in enumerate(segments):
        chain = [
            f"trim=duration={_format_seconds(segment.duration)}",
            "setpts=PTS-STARTPTS",
            f"fps=fps={fps}:round=near",
        ]
        if segment.kind == "shot":
            assert segment.media is not None and segment.shot_id is not None
            chain.extend(_conform_filters(segment.media, width, height, target_sar))
            shot_profile = (shot_profiles or {}).get(segment.shot_id)
            if shot_profile is not None and _on_playback_overlay(shot_profile) is not None:
                overlay = _on_playback_overlay(shot_profile)
                assert overlay is not None
                if output_receipt.frame_count is None or output_receipt.frame_count < 1:
                    raise _invalid(
                        f"Shot {segment.shot_id!r} DEGRADED receipt has no positive frame_count; "
                        "cannot map its on_playback clock through EOF"
                    )
                font_relative = (
                    shot_profile.identity.overlay.font_relative
                    if shot_profile.identity.overlay is not None else None
                )
                if not font_relative:
                    raise _invalid(
                        f"Shot {segment.shot_id!r} on_playback clock has no project font; "
                        "run install_default_overlay_font or set a licensed font_relative"
                    )
                chain.extend(_playback_clock_filters(
                    shot_profile,
                    source_rate=segment.media.frame_rate,
                    cut_rate=Fraction(fps, 1),
                    source_frame_count=output_receipt.frame_count,
                    clock_offset_seconds=clock_offset_seconds,
                ))
                chain.append(serialize_clock_drawtext_filter(
                    font_path=font_relative,
                    overlay=overlay,
                    x=overlay.x,
                    y=overlay.y,
                    fontsize=overlay.fontsize,
                ))
                # concat requires every input segment to start at PTS zero. Restore a
                # cut-local timebase after drawtext has consumed the schedule timebase.
                chain.extend((f"settb=1/{fps}", "setpts=N"))
        else:
            chain.append(f"setsar={_ratio_text(target_sar)}")
            if segment.kind == "card":
                assert font_path is not None
                font = _escape_filter_value(str(font_path.resolve()))
                if segment.card_text_file is not None:
                    text_file = _escape_filter_value(str(segment.card_text_file.resolve()))
                    chain.append(
                        f"drawtext=fontfile='{font}':textfile='{text_file}':expansion=none:"
                        f"fontcolor=white:fontsize={segment.card_fontsize}:x=(w-text_w)/2:y=(h-text_h)/2"
                    )
                else:
                    assert segment.card_text is not None
                    text = _escape_filter_value(segment.card_text)
                    chain.append(
                        f"drawtext=fontfile='{font}':text='{text}':fontcolor=white:fontsize=32:"
                        "x=(w-text_w)/2:y=(h-text_h)/2"
                    )
        chain.append(f"format={profile.encode.pix_fmt}")
        label = f"v{index}"
        filter_parts.append(f"[{index}:v:0]{','.join(chain)}[{label}]")
        labels.append(f"[{label}]")

    filter_parts.append(f"{''.join(labels)}concat=n={len(segments)}:v=1:a=0[outv]")
    if audio_sources:
        duration = _format_seconds(Fraction(str(timeline.total_duration_sec)))
        filter_parts.extend(_audio_filter_parts(
            len(audio_sources), len(segments), duration,
            audio_loudnorm_filter or "loudnorm=I=-18:TP=-2:LRA=11:linear=false",
        ))
    audio_mapping = (
        ["-map", "[outa]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "1",
         "-threads:a", "1", "-flags:a", "+bitexact"]
        if audio_sources else ["-an"]
    )
    arguments.extend((
        "-filter_complex", ";".join(filter_parts), "-map", "[outv]", *audio_mapping,
        "-sn", "-dn",
        "-fps_mode", "cfr", "-r", str(fps), "-c:v", profile.encode.codec,
        "-preset", profile.encode.preset, "-crf", str(profile.encode.crf),
        "-pix_fmt", profile.encode.pix_fmt, "-threads", str(profile.encode.threads),
    ))
    if profile.encode.codec in {"libx264", "libx264rgb"}:
        # The default x264 macroblock-tree lookahead varied the first IDR packet
        # across identical one-thread cut encodes on the measured host. Disabling
        # it keeps the byte-level cut receipt deterministic.
        arguments.extend(("-x264-params", "mbtree=0"))
    arguments.extend((
        "-movflags", "+faststart", "-map_metadata", "-1", "-map_chapters", "-1",
        "-flags", "+bitexact", str(output),
    ))
    return arguments


def _audio_filter_parts(
    audio_count: int, first_input: int, duration: str, loudnorm_filter: str,
) -> list[str]:
    labels: list[str] = []
    filters: list[str] = []
    for offset in range(audio_count):
        label = f"a{offset}"
        filters.append(
            f"[{first_input + offset}:a:0]aresample=48000:async=1:first_pts=0,"
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono,"
            f"asetpts=PTS-STARTPTS,apad,atrim=duration={duration},asetpts=PTS-STARTPTS"
            f"[{label}]"
        )
        labels.append(f"[{label}]")
    filters.append(
        f"{''.join(labels)}amix=inputs={audio_count}:duration=longest:normalize=0,"
        f"{loudnorm_filter},aresample=48000,"
        "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono[outa]"
    )
    return filters


def _conform_filters(
    source: MediaInfo,
    width: int,
    height: int,
    target_sar: Fraction,
) -> list[str]:
    """Fit by display AR, preserving the full image and adding bars when needed."""
    source_dar = source.display_aspect_ratio
    target_dar = Fraction(width, height) * target_sar
    if source_dar == target_dar:
        content_width, content_height = width, height
    elif source_dar > target_dar:
        content_width = width
        content_height = _round_positive(Fraction(width) * target_sar / source_dar)
    else:
        content_height = height
        content_width = _round_positive(Fraction(height) * source_dar / target_sar)
    content_width = min(width, max(1, content_width))
    content_height = min(height, max(1, content_height))

    filters: list[str] = []
    if (source.width, source.height) != (content_width, content_height):
        filters.append(f"scale={content_width}:{content_height}:flags=bicubic")
    if (content_width, content_height) != (width, height):
        filters.append(f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black")
    if source.sample_aspect_ratio != target_sar:
        filters.append(f"setsar={_ratio_text(target_sar)}")
    # If only the storage dimensions differ, the scale is still required. If all
    # storage and aspect fields already match, this function adds no video filter.
    return filters


def _on_playback_overlay(profile: PostProfileSpec) -> OverlaySpec | None:
    overlay = profile.overlay
    return overlay if overlay is not None and overlay.placement == "on_playback" else None


def _playback_clock_filters(
    profile: PostProfileSpec,
    *,
    source_rate: Fraction,
    cut_rate: Fraction,
    source_frame_count: int,
    clock_offset_seconds: float,
) -> list[str]:
    """Map each conformed segment frame back to clock_timebase's degraded frame index."""
    expected_source_rate = Fraction(profile.output_fps, 1)
    if source_rate != expected_source_rate:
        raise _invalid(
            f"Shot clock source rate {_ratio_text(source_rate)} does not match its derived "
            f"PostProfile output rate {profile.output_fps}; cannot reproduce clock_timebase"
        )
    if source_rate == cut_rate:
        local_source_index = "N"
    else:
        ratio = source_rate / cut_rate
        # The fps filter holds each source frame until the next source timestamp,
        # so output frame N uses floor(N * source_rate / cut_rate). Nearest-frame
        # rounding advances the clock before FFmpeg advances the video (for example
        # output frame 23 at 12 -> 24 fps).
        selected = (
            f"floor(N*{ratio.numerator}/{ratio.denominator})"
        )
        # fps holds the final available frame at EOF. The receipt's frame count is
        # authoritative here; duration-based estimates can be off by one frame.
        local_source_index = f"min({source_frame_count - 1},max(0,{selected}))"
    offset = _format_seconds(Fraction(str(clock_offset_seconds)))
    global_source_index = (
        f"({local_source_index}+({offset}*{source_rate.numerator}/{source_rate.denominator}))"
    )
    schedule_pts = clock_pts_expression(
        profile.artifact_schedule,
        frame_index=global_source_index,
    )
    # Keep the entire PTS expression in the numerator. Without these inner
    # parentheses FFmpeg's multiplication precedence scales only the drop
    # correction, treating the frame index itself as seconds.
    seconds = (
        f"(({schedule_pts})*{source_rate.denominator}/{source_rate.numerator})"
    )
    return [
        "settb=1/1000000",
        f"setpts='round({seconds}*1000000)'",
    ]


class TimelineAssembler:
    """Probe, conform, encode, and hash a cut while FFmpeg stays supervised."""

    def __init__(
        self,
        root: ProjectRoot,
        settings: Settings,
        control: ProcessSupervisor,
        *,
        ffprobe_exe: Path | None = None,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.root = root
        self.settings = settings
        self.control = control
        self.ffmpeg_exe = settings.binaries.ffmpeg_exe
        self.ffprobe_exe = ffprobe_exe or Path("ffprobe")
        self.popen = popen
        self.clock = clock

    def run(
        self,
        *,
        timeline: Timeline,
        shot_outputs: Mapping[str, ShotOutput],
        profile: PostProfileSpec,
        shot_profiles: Mapping[str, PostProfileSpec] | None = None,
        clock_offset_seconds: float = 0.0,
        output_relative: str,
        log_relative: str,
        font_relative: str | None = None,
        budget_seconds: float | None = None,
        card_text_files: Mapping[int, tuple[str, int]] | None = None,
        narrative_duration_sec: float | None = None,
        audio_sources: Sequence[str] = (),
    ) -> TimelineAssemblyResult:
        validated = Timeline.model_validate(timeline.model_dump(mode="python"))
        profile = PostProfileSpec.model_validate(profile.model_dump(mode="python"))
        budget = (
            self.settings.budget.per_shot_wall_clock_seconds
            if budget_seconds is None else budget_seconds
        )
        if not math.isfinite(budget) or budget <= 0:
            raise _invalid("timeline assembly budget must be a finite positive number")
        if not math.isfinite(clock_offset_seconds) or clock_offset_seconds < 0:
            raise _invalid("clock_offset_seconds must be finite and nonnegative")
        deadline = self.clock() + budget
        output_path = self.root.resolve(output_relative)
        log_path = self.root.resolve(log_relative)
        if output_path.exists():
            raise _invalid(f"episode cut output already exists: {output_relative}")
        if log_path.exists():
            raise _invalid(f"episode FFmpeg log already exists: {log_relative}")
        font_path = self._font_path(font_relative, validated, profile)
        shot_profiles = shot_profiles or {}
        shot_durations: dict[str, float] = {}
        for entry in validated.entries:
            if entry.type != "shot" or not entry.ref:
                continue
            shot_durations[entry.ref] = max(shot_durations.get(entry.ref, 0.0), entry.duration_sec)
        for shot_id, duration_sec in shot_durations.items():
            shot_profile = shot_profiles.get(shot_id)
            if shot_profile is None or _on_playback_overlay(shot_profile) is None:
                continue
            overlay_record = shot_profile.identity.overlay
            font_relative = overlay_record.font_relative if overlay_record is not None else None
            if not font_relative:
                raise _invalid(
                    f"Shot {entry.ref!r} on_playback clock has no project font; "
                    "run install_default_overlay_font or set a licensed font_relative"
                )
            try:
                shot_font = self.root.resolve(font_relative)
            except ContainmentError as exc:
                raise _invalid(f"Shot {shot_id!r} overlay font path is invalid: {exc}") from exc
            if not shot_font.is_file():
                raise _invalid(
                    f"Shot {shot_id!r} overlay font is missing: {font_relative}; run "
                    "install_default_overlay_font or set a licensed font_relative"
                )
            try:
                from orchestrator.adapters.postprofile.overlay_fit import (
                    OverlayFitError,
                    validate_on_playback_overlays,
                )

                validate_on_playback_overlays(
                    shot_profile,
                    shot_font,
                    target_resolution=profile.storage_resolution,
                    font_filter_path=font_relative,
                    working_directory=self.root.path,
                    ffmpeg_exe=self.ffmpeg_exe,
                    duration_sec=duration_sec,
                    clock_offset_seconds=clock_offset_seconds,
                )
            except OverlayFitError as exc:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"Shot {shot_id!r}: {exc}",
                    shot_id=shot_id,
                    cause=exc,
                ) from exc
            except (OSError, ValueError) as exc:
                raise _invalid(
                    f"Shot {shot_id!r} on_playback overlay fit is undecidable: {exc}"
                ) from exc
        resolved_card_files: dict[int, tuple[Path, int]] = {}
        for index, item in (card_text_files or {}).items():
            if type(index) is not int or index < 0 or index >= len(validated.entries) or validated.entries[index].type != "card":
                raise _invalid("card_text_files must point to an existing card entry index")
            relative, fontsize = item
            if type(fontsize) is not int or fontsize <= 0:
                raise _invalid("card text fontsize must be a positive integer")
            text_path = self.root.resolve(relative)
            if not text_path.is_file() or self.root.read_text(relative, encoding="utf-8") != validated.entries[index].ref:
                raise _invalid("contained credit-card textfile does not match the declared card text")
            resolved_card_files[index] = (text_path, fontsize)

        source_paths: dict[str, Path] = {}
        media: dict[str, MediaInfo] = {}
        for entry in validated.entries:
            if entry.type != "shot" or not entry.ref or entry.ref in media:
                continue
            receipt = shot_outputs.get(entry.ref)
            if receipt is None:
                raise _invalid(f"Shot {entry.ref!r} has no delivered artifact; run degrade_media first")
            source_path = self.root.resolve(receipt.relative_path)
            source_paths[entry.ref] = source_path
            media[entry.ref] = self._probe(source_path, deadline, entry.ref)

        resolved_audio_sources: list[Path] = []
        for index, relative in enumerate(audio_sources):
            try:
                source_path = self.root.resolve(relative)
            except ContainmentError as exc:
                raise _invalid(f"audio source path escapes the project: {relative!r}") from exc
            if not source_path.is_file():
                raise _invalid(f"registered audio source is missing: {relative!r}")
            self._probe_audio(source_path, deadline, f"audio track {index + 1}")
            resolved_audio_sources.append(source_path)

        identity = self._ffmpeg_identity(deadline)
        pinned = profile.identity.pinned_binaries.get("ffmpeg")
        if pinned and normalize_ffmpeg_identity(pinned) != identity:
            raise _invalid(
                f"PostProfile {profile.identity.name!r} pins FFmpeg {pinned!r}, "
                f"but the supervised executable reports {identity.splitlines()[0]!r}"
            )
        audio_loudnorm_filter = (
            self._measure_loudnorm(resolved_audio_sources, timeline=validated, deadline=deadline)
            if resolved_audio_sources else None
        )
        command_box: list[list[str]] = []

        def authorize_output(path: Path) -> None:
            command = build_assembly_command(
                self.ffmpeg_exe, timeline=validated, shot_outputs=shot_outputs,
                media_info=media, source_paths=source_paths, profile=profile,
                shot_profiles=shot_profiles, clock_offset_seconds=clock_offset_seconds,
                output=path, font_path=font_path, card_text_files=resolved_card_files,
                audio_sources=resolved_audio_sources,
                audio_loudnorm_filter=audio_loudnorm_filter,
            )
            command_box.append(command)

            def write_log(log_target: Path) -> None:
                self._encode(command, log_target, deadline, output_relative, log_relative)

            self.root.write_with(log_relative, write_log)

        try:
            self.root.write_with(output_relative, authorize_output)
        except OSError as exc:
            kind = JobErrorKind.DISK_EXHAUSTED if getattr(exc, "errno", None) in {28, 112} else JobErrorKind.INTERNAL
            raise JobError(kind, f"episode FFmpeg assembly could not write its output: {exc}", cause=exc) from exc
        if not command_box:
            raise JobError(JobErrorKind.INTERNAL, "episode FFmpeg assembly command was not recorded")
        argv = command_box[0]

        final_path = self.root.resolve(output_relative)
        try:
            if not final_path.is_file() or final_path.stat().st_size <= 0:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               "FFmpeg episode assembly produced a missing or empty file")
        except OSError as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"cannot inspect the assembled episode cut: {exc}", cause=exc) from exc
        final_info = self._probe(final_path, deadline, "episode cut")
        width, height = profile.storage_resolution
        target_sar = _parse_ratio(profile.sample_aspect_ratio, "delivery sample aspect ratio")
        target_dar = Fraction(width, height) * target_sar
        target_fps = Fraction(profile.output_fps, 1)
        if (final_info.width, final_info.height) != (width, height):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"episode cut resolution is {final_info.width}x{final_info.height}; expected {width}x{height}")
        if final_info.sample_aspect_ratio != target_sar:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"episode cut sample aspect ratio is {_ratio_text(final_info.sample_aspect_ratio)}; "
                           f"expected {_ratio_text(target_sar)}")
        if final_info.display_aspect_ratio != target_dar:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"episode cut display aspect ratio is "
                           f"{_ratio_text(final_info.display_aspect_ratio)}; expected {_ratio_text(target_dar)}")
        if final_info.frame_rate != target_fps:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"episode cut frame rate is {_ratio_text(final_info.frame_rate)}; expected {profile.output_fps}")
        if resolved_audio_sources:
            audio_info = self._probe_audio(final_path, deadline, "assembled episode audio")
            if audio_info["sample_rate"] != 48000 or audio_info["channels"] != 1:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "assembled episode audio must be mono at 48 kHz, got "
                    f"{audio_info['channels']} channel(s) at {audio_info['sample_rate']} Hz",
                )
            video_start = float(final_info.start_time)
            audio_start = audio_info["start_time"]
            video_end = video_start + float(final_info.duration)
            audio_end = audio_start + audio_info["duration"]
            start_delta = abs(audio_start - video_start)
            end_delta = abs(audio_end - video_end)
            if max(start_delta, end_delta) > 0.04:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "assembled episode audio is not synchronized to the delivered video "
                    f"within 40 ms (start {start_delta:.3f}s, end {end_delta:.3f}s)",
                )
            integrated, true_peak = self._measure_audio(final_path, deadline)
            if integrated is None and true_peak is not None:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "assembled episode audio is below the loudness meter gate but contains "
                    "nonzero samples, so its loudness cannot be verified",
                )
            if integrated is not None and true_peak is None:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "assembled episode audio has measurable loudness but no measurable true peak",
                )
            if integrated is not None and abs(integrated - (-18.0)) > 0.5:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"assembled episode audio measures {integrated:.1f} LUFS, outside the "
                    "0.5 LU tolerance around -18 LUFS",
                )
            if true_peak is not None and true_peak > -1.0:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"assembled episode audio true peak is {true_peak:.1f} dBTP, above -1 dBTP",
                )
        expected_duration = Fraction(str(validated.total_duration_sec))
        previous_end = 0.0
        gap_count = 0
        for entry in validated.entries:
            if entry.start_sec > previous_end:
                gap_count += 1
            previous_end = entry.start_sec + entry.duration_sec
        duration_tolerance = Fraction(len(validated.entries) + gap_count + 1, 2) / target_fps
        if abs(final_info.duration - expected_duration) > duration_tolerance:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"episode cut duration is {float(final_info.duration):.6f}s; "
                           f"Timeline declares {float(expected_duration):.6f}s")
        try:
            digest = _sha256(final_path)
        except OSError as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"cannot hash assembled episode cut: {exc}", cause=exc) from exc
        credit_duration = sum(
            entry.duration_sec for index, entry in enumerate(validated.entries)
            if index in resolved_card_files
        )
        narrative_duration = (
            validated.total_duration_sec - credit_duration
            if narrative_duration_sec is None else narrative_duration_sec
        )
        return TimelineAssemblyResult(
            relative_path=output_relative,
            log_path=log_relative,
            content_sha256=digest,
            ffmpeg_identity=identity,
            argv=tuple(argv),
            narrative_duration_sec=narrative_duration,
            credit_duration_sec=credit_duration,
        )

    def _font_path(
        self, font_relative: str | None, timeline: Timeline, profile: PostProfileSpec,
    ) -> Path | None:
        has_card = any(entry.type == "card" for entry in timeline.entries)
        if not has_card:
            return None
        if not font_relative:
            raise _invalid(
                f"PostProfile {profile.identity.name!r} has no overlay.font_relative for timeline card text"
            )
        font = self.root.resolve(font_relative)
        if not font.is_file():
            raise _invalid(f"PostProfile {profile.identity.name!r} font is missing: {font_relative}")
        return font

    def _ffmpeg_identity(self, deadline: float) -> str:
        raw = self._capture(
            [str(self.ffmpeg_exe), "-hide_banner", "-version"], deadline,
            failure_kind=JobErrorKind.WORKER_UNREACHABLE,
            context="FFmpeg identity probe",
        )
        try:
            identity = normalize_ffmpeg_identity(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "FFmpeg identity output was not valid UTF-8", cause=exc) from exc
        if not identity:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "FFmpeg returned an empty build identity")
        return identity

    def _probe(self, path: Path, deadline: float, label: str) -> MediaInfo:
        command = [
            str(self.ffprobe_exe), "-v", "error", "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,duration:format=duration",
            "-of", "json", str(path),
        ]
        raw = self._capture(
            command, deadline, failure_kind=JobErrorKind.CORRUPT_ARTIFACT,
            context=f"ffprobe for {label}",
        )
        try:
            data = json.loads(raw.decode("utf-8"))
            stream = data["streams"][0]
            width, height = int(stream["width"]), int(stream["height"])
            sar = _parse_ratio(stream.get("sample_aspect_ratio"), "input sample aspect ratio", default=Fraction(1))
            fps_value = stream.get("avg_frame_rate")
            if fps_value in (None, "N/A", "0/0"):
                fps_value = stream.get("r_frame_rate")
            fps = _parse_ratio(fps_value, "input average frame rate")
            duration_value = stream.get("duration")
            if duration_value in (None, "N/A"):
                duration_value = data.get("format", {}).get("duration")
            duration = Fraction(str(duration_value))
            start_value = stream.get("start_time", "0")
            start_time = Fraction("0") if start_value in (None, "N/A") else Fraction(str(start_value))
            if width <= 0 or height <= 0 or fps <= 0 or duration <= 0:
                raise ValueError("width, height, frame rate, and duration must be positive")
            return MediaInfo(width, height, sar, fps, duration, start_time)
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, json.JSONDecodeError) as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"ffprobe returned invalid media metadata for {label}: {exc}", cause=exc) from exc

    def _probe_audio(self, path: Path, deadline: float, label: str) -> dict[str, int | float]:
        command = [
            str(self.ffprobe_exe), "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,duration,start_time:format=duration,start_time",
            "-of", "json", str(path),
        ]
        raw = self._capture(
            command, deadline, failure_kind=JobErrorKind.CORRUPT_ARTIFACT,
            context=f"ffprobe for {label}",
        )
        try:
            data = json.loads(raw.decode("utf-8"))
            stream = data["streams"][0]
            rate = int(stream["sample_rate"])
            channels = int(stream["channels"])
            duration = stream.get("duration") or data.get("format", {}).get("duration")
            seconds = float(duration)
            start_value = stream.get("start_time")
            if start_value in (None, "N/A"):
                start_value = data.get("format", {}).get("start_time", 0)
            start_time = float(start_value)
            if rate <= 0 or channels <= 0 or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("sample rate, channel count and duration must be positive")
            if not math.isfinite(start_time):
                raise ValueError("start time must be finite")
            return {
                "sample_rate": rate, "channels": channels, "duration": seconds,
                "start_time": start_time,
            }
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"ffprobe returned invalid audio metadata for {label}: {exc}", cause=exc,
            ) from exc

    def _measure_audio(self, path: Path, deadline: float) -> tuple[float | None, float | None]:
        command = [
            str(self.ffmpeg_exe), "-hide_banner", "-nostdin", "-loglevel", "info",
            "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true:framelog=quiet",
            "-f", "null", "-",
        ]
        report = self._capture_stderr(command, deadline, "episode audio loudness measurement")
        summary = report.rsplit("Summary:", 1)[-1]
        integrated_token = re.search(
            r"\bI:\s*(-?inf|[-+]?[0-9.]+)\s+LUFS", summary,
        )
        peak_token = re.search(
            r"\bPeak:\s*(-?inf|[-+]?[0-9.]+)\s+dB(?:TP|FS)", summary,
        )
        if integrated_token is None or peak_token is None:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                "episode audio loudness measurement omitted integrated loudness or true peak",
            )
        integrated_text, peak_text = integrated_token.group(1), peak_token.group(1)
        integrated = None if "inf" in integrated_text else float(integrated_text)
        peak = None if "inf" in peak_text else float(peak_text)
        return integrated, peak

    def _measure_loudnorm(
        self, sources: Sequence[Path], *, timeline: Timeline, deadline: float,
    ) -> str:
        inputs = [str(self.ffmpeg_exe), "-hide_banner", "-nostdin", "-loglevel", "info"]
        for source in sources:
            inputs.extend(("-i", str(source)))
        duration = _format_seconds(Fraction(str(timeline.total_duration_sec)))
        loudnorm_filter = "loudnorm=I=-18:TP=-2:LRA=11:print_format=json"
        graph = ";".join(_audio_filter_parts(len(sources), 0, duration, loudnorm_filter))
        command = [
            *inputs, "-filter_complex", graph, "-map", "[outa]", "-f", "null", "-",
        ]
        report = self._capture_stderr(command, deadline, "episode audio loudness pass 1")
        try:
            measurement = parse_loudnorm_report(report)
        except LoudnessMeasurementError as exc:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"episode audio cannot be normalized from a measurable signal: {exc}", cause=exc,
            ) from exc
        return (
            "loudnorm=I=-18:TP=-2:LRA=11:"
            f"measured_I={measurement.input_i!r}:measured_TP={measurement.input_tp!r}:"
            f"measured_LRA={measurement.input_lra!r}:"
            f"measured_thresh={measurement.input_thresh!r}:offset={measurement.target_offset!r}:"
            "linear=true"
        )

    def _capture_stderr(self, command: list[str], deadline: float, context: str) -> str:
        process = self._launch(
            command, deadline, context,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            while True:
                self._check_running(deadline, context)
                try:
                    _stdout, stderr = process.communicate(timeout=min(0.05, deadline - self.clock()))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except OSError as exc:
            raise JobError(
                JobErrorKind.WORKER_UNREACHABLE,
                f"could not wait for {context}: {exc}", cause=exc,
            ) from exc
        self.control.clear_process(process)
        self._check_running(deadline, context)
        report = (stderr or b"").decode("utf-8", errors="replace")
        if process.returncode != 0:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"{context} exited {process.returncode}: {report[-2000:]}",
            )
        return report

    def _capture(
        self,
        command: list[str],
        deadline: float,
        *,
        failure_kind: JobErrorKind,
        context: str,
    ) -> bytes:
        process = self._launch(command, deadline, context, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            while True:
                self._check_running(deadline, context)
                try:
                    stdout, stderr = process.communicate(timeout=min(0.05, deadline - self.clock()))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except OSError as exc:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"could not wait for {context}: {exc}", cause=exc) from exc
        self.control.clear_process(process)
        self._check_running(deadline, context)
        if process.returncode != 0:
            detail = (stderr or b"").decode("utf-8", errors="replace")[-3000:]
            raise JobError(failure_kind, f"{context} exited {process.returncode}: {detail}")
        return stdout or b""

    def _encode(
        self,
        command: list[str],
        log_path: Path,
        deadline: float,
        output_relative: str,
        log_relative: str,
    ) -> None:
        with log_path.open("wb") as log_stream:
            process = self._launch(
                command, deadline, "FFmpeg episode assembly",
                stdout=log_stream, stderr=subprocess.STDOUT,
            )
            try:
                while True:
                    self._check_running(deadline, "FFmpeg episode assembly")
                    remaining = deadline - self.clock()
                    try:
                        code = process.wait(timeout=min(0.05, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except OSError as exc:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               f"could not wait for FFmpeg episode assembly: {exc}", cause=exc) from exc
        # Keep a live or indeterminate child registered. The supervisor must stop it
        # before the owning job can report quiescence or release resources.
        self.control.clear_process(process)
        self._check_running(deadline, "FFmpeg episode assembly")
        if code != 0:
            try:
                detail = self.root.read_text(log_relative, encoding="utf-8")[-3000:]
            except (OSError, ValueError):
                detail = "FFmpeg did not leave a readable contained log"
            lowered = detail.lower()
            if any(token in lowered for token in ("no space left on device", "enospc", "error -28", "error 112")):
                kind = JobErrorKind.DISK_EXHAUSTED
            elif any(token in lowered for token in ("unknown encoder", "no such filter", "option not found", "not implemented")):
                kind = JobErrorKind.INVALID_MANIFEST
            else:
                kind = JobErrorKind.CORRUPT_ARTIFACT
            raise JobError(kind, f"FFmpeg episode assembly exited {code}: {detail}")
        if not self.root.resolve(output_relative).is_file():
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "FFmpeg episode assembly exited successfully without producing the cut")

    def _launch(self, command: list[str], deadline: float, context: str, **streams: object) -> subprocess.Popen[bytes]:
        self._check_running(deadline, context)
        try:
            return self.control.launch(
                command,
                popen=self.popen,
                stdin=subprocess.DEVNULL,
                shell=False,
                cwd=self.root.path,
                **streams,
            )
        except OSError as exc:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"could not launch {context}: {exc}", cause=exc) from exc
        except JobError:
            raise
        except Exception as exc:
            self._raise_if_stopped(context)
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"could not launch {context}: {exc}", cause=exc) from exc

    def _check_running(self, deadline: float, context: str) -> None:
        if self.control.stopped():
            self._raise_if_stopped(context)
        remaining = deadline - self.clock()
        if remaining <= 0:
            try:
                stopped_cleanly = self.control.stop_for(JobErrorKind.BUDGET_EXCEEDED)
            except Exception as exc:
                raise JobError(
                    JobErrorKind.WORKER_UNREACHABLE,
                    f"supervisor could not stop {context} after its wall-clock budget: {exc}",
                    cause=exc,
                ) from exc
            if not stopped_cleanly:
                raise JobError(
                    JobErrorKind.WORKER_UNREACHABLE,
                    f"supervisor could not confirm {context} stopped after its wall-clock budget",
                )
            self._raise_if_stopped(context)
            raise JobError(JobErrorKind.BUDGET_EXCEEDED, f"{context} exceeded its wall-clock budget")

    def _raise_if_stopped(self, context: str) -> None:
        if not self.control.stopped():
            return
        reason = getattr(self.control, "stop_reason", None) or JobErrorKind.CANCELLED
        message = f"{context} exceeded its wall-clock budget" if reason is JobErrorKind.BUDGET_EXCEEDED else f"{context} was cancelled"
        raise JobError(reason, message)


def _parse_ratio(value: object, name: str, *, default: Fraction | None = None) -> Fraction:
    if value in (None, "", "N/A", "0/0") and default is not None:
        return default
    if not isinstance(value, (str, int)):
        raise _invalid(f"{name} must be a positive ratio")
    try:
        parsed = Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError) as exc:
        raise _invalid(f"{name} {value!r} is not a valid positive ratio") from exc
    if parsed <= 0:
        raise _invalid(f"{name} must be positive")
    return parsed


def _ratio_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _round_positive(value: Fraction) -> int:
    return max(1, (2 * value.numerator + value.denominator) // (2 * value.denominator))


def _format_seconds(value: Fraction) -> str:
    return f"{float(value):.9f}".rstrip("0").rstrip(".") or "0"


def _escape_filter_value(value: str) -> str:
    value = value.replace("\\", "\\\\")
    for char in (":", "'", ",", ";", "[", "]"):
        value = value.replace(char, "\\" + char)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _invalid(message: str) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message)
