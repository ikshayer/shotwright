"""Contained media staging and owned subprocesses for the agy review adapter."""
from __future__ import annotations

import copy
import errno
import hashlib
import json
import math
import os
import signal
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from orchestrator.adapters.agy.core import (
    AgyComparisonCancelled,
    AgyResultError,
    PROMPT_TEMPLATE_SHA256,
    PROMPT_TEMPLATE_VERSION,
    build_prompt,
    compare_expected_events,
    extract_json_object,
    plan_frame_times,
    resolve_agy_executable,
    translate_times,
    validate_result,
)
from orchestrator.jobs.process_lifetime import ChildProcessJob
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.worker_env import scrub_worker_environment
from orchestrator.service.audio_review import MAX_AGY_INTERVAL_SECONDS

_MAX_CAPTURE_BYTES = 2 * 1024 * 1024
_MEDIA_TIMEOUT_SECONDS = 900
_MAX_AUDIO_PACKET_PROBE_PACKETS = 1_000_000
_AUDIO_COVERAGE_TOLERANCE_SECONDS = 0.05


@dataclass(frozen=True)
class CommandOutcome:
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    cancelled: bool = False
    stdin_write_error: str | None = None
    stdin_write_broken_pipe: bool = False


class ProcessBackend(Protocol):
    def run(self, command: Sequence[str], *, cwd: Path, stdin_text: str,
            timeout_sec: int, cancel: Callable[[], bool] | None = None) -> CommandOutcome: ...


class _Tail:
    def __init__(self, limit: int = _MAX_CAPTURE_BYTES) -> None:
        self.limit = limit
        self.data = bytearray()
        self.lock = threading.Lock()

    def add(self, chunk: bytes) -> None:
        with self.lock:
            self.data.extend(chunk)
            if len(self.data) > self.limit:
                del self.data[:len(self.data) - self.limit]

    def text(self) -> str:
        with self.lock:
            value = bytes(self.data)
        return value.decode("utf-8", errors="replace")


def _is_broken_stdin_write(error: BaseException) -> bool:
    if isinstance(error, (BrokenPipeError, EOFError)):
        return True
    if not isinstance(error, OSError):
        return False
    return error.errno == errno.EPIPE or getattr(error, "winerror", None) in {109, 232}


class SubprocessBackend:
    """Run only an owned process tree and retain bounded stdout/stderr tails."""

    def __init__(self, sensitive_names: Sequence[str] = ()) -> None:
        self.sensitive_names = tuple(sensitive_names)

    def run(self, command: Sequence[str], *, cwd: Path, stdin_text: str,
            timeout_sec: int, cancel: Callable[[], bool] | None = None) -> CommandOutcome:
        args = [str(item) for item in command]
        if not args or not isinstance(stdin_text, str):
            raise ValueError("process command and stdin text are required")
        if type(timeout_sec) is not int or timeout_sec <= 0:
            raise ValueError("timeout_sec must be a positive integer")
        windows_job: ChildProcessJob | None = None
        if os.name == "nt":
            # Fail closed if an owned descendant-kill boundary cannot be created.
            windows_job = ChildProcessJob()
        began = time.monotonic()
        process: subprocess.Popen[bytes] | None = None
        stdout_tail, stderr_tail = _Tail(), _Tail()
        writer_error: list[tuple[BaseException, bool]] = []
        threads: list[threading.Thread] = []
        timed_out = False
        cancelled = False
        callback_error: BaseException | None = None
        try:
            process = subprocess.Popen(
                args, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=scrub_worker_environment(sensitive_names=self.sensitive_names),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
            if windows_job is not None:
                try:
                    windows_job.assign(int(process._handle))  # type: ignore[attr-defined]
                except BaseException:
                    self._stop_tree(process, windows_job)
                    raise

            def drain(stream: Any, target: _Tail) -> None:
                while True:
                    chunk = stream.read(64 * 1024)
                    if not chunk:
                        return
                    target.add(chunk)

            def send_prompt() -> None:
                try:
                    assert process is not None and process.stdin is not None
                    process.stdin.write(stdin_text.encode("utf-8"))
                    process.stdin.flush()
                except BaseException as exc:
                    writer_error.append((exc, _is_broken_stdin_write(exc)))
                finally:
                    if process is not None and process.stdin is not None:
                        try:
                            process.stdin.close()
                        except BaseException as exc:
                            if not writer_error:
                                writer_error.append((exc, _is_broken_stdin_write(exc)))

            assert process.stdout is not None and process.stderr is not None
            for thread in (
                threading.Thread(target=drain, args=(process.stdout, stdout_tail), daemon=True),
                threading.Thread(target=drain, args=(process.stderr, stderr_tail), daemon=True),
                threading.Thread(target=send_prompt, daemon=True),
            ):
                thread.start()
                threads.append(thread)

            deadline = began + timeout_sec
            while process.poll() is None:
                if cancel is not None:
                    try:
                        if cancel():
                            cancelled = True
                            break
                    except BaseException as exc:  # cleanup then surface callback failure.
                        callback_error = exc
                        cancelled = True
                        break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(0.1)
            if cancelled or timed_out:
                self._stop_tree(process, windows_job)
            else:
                process.wait()
                self._stop_tree(process, windows_job, leader_already_exited=True)
            for thread in threads:
                thread.join(timeout=5)
            if callback_error is not None:
                raise RuntimeError(f"agy cancellation callback failed: {callback_error}") from callback_error
            writer_failure = writer_error[0] if writer_error else None
            return CommandOutcome(
                exit_code=process.returncode, stdout=stdout_tail.text(), stderr=stderr_tail.text(),
                duration_seconds=max(0.0, time.monotonic() - began),
                timed_out=timed_out, cancelled=cancelled,
                stdin_write_error=str(writer_failure[0]) if writer_failure else None,
                stdin_write_broken_pipe=writer_failure[1] if writer_failure else False,
            )
        except BaseException:
            if process is not None:
                self._stop_tree(process, windows_job)
                for thread in threads:
                    thread.join(timeout=5)
            elif windows_job is not None:
                windows_job.close()
            raise

    @staticmethod
    def _stop_tree(process: subprocess.Popen[bytes], windows_job: ChildProcessJob | None,
                   *, leader_already_exited: bool = False) -> None:
        if windows_job is not None:
            try:
                windows_job.terminate()
            finally:
                if process.poll() is None:
                    try:
                        process.kill()
                    except OSError:
                        pass
        else:
            # The process was started in its own session, so this addresses only its tree.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                if process.poll() is None:
                    try:
                        process.kill()
                    except OSError:
                        pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class AgyRunFailure(Exception):
    """A typed job failure plus the bounded agy report to persist before raising it."""

    def __init__(self, error: JobError, report: dict[str, Any]) -> None:
        super().__init__(error.message)
        self.error = error
        self.report = report


class AgyRunner:
    def __init__(self, root: ProjectRoot, settings: Settings,
                 *, backend: ProcessBackend | None = None,
                 repository_root: ProjectRoot | None = None) -> None:
        self.root, self.settings = root, settings
        self.stage_root = repository_root or root
        self.stage_created_for: str | None = None
        sensitive_names = tuple(settings.credentials.values())
        self.backend = backend or SubprocessBackend(sensitive_names)
        self._media_process = SubprocessBackend(sensitive_names)
    def run(self, snapshot: dict[str, Any], *, audio_review_id: str,
            source_path: Path, cancel: Callable[[], bool] | None = None,
            stage_owner_id: str | None = None) -> dict[str, Any]:
        self.stage_created_for = None
        agy_settings = self.settings.agy_review
        if agy_settings.upload_consent is not True:
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "agy upload consent is not enabled; no review media was uploaded")
        executable = resolve_agy_executable(agy_settings.executable)
        if executable is None:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"configured agy executable cannot be resolved: {agy_settings.executable!r}")
        interval = _finite(snapshot.get("duration_sec"), "duration_sec")
        start_sec = _finite(snapshot.get("start_sec"), "start_sec")
        if interval <= 0 or interval > MAX_AGY_INTERVAL_SECONDS:
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           f"audio review interval exceeds agy configured limit of {MAX_AGY_INTERVAL_SECONDS:g} seconds")
        if start_sec < 0:
            raise JobError(JobErrorKind.INVALID_MANIFEST, "agy review start_sec must be nonnegative")
        if not re_full_id(audio_review_id):
            raise JobError(JobErrorKind.INVALID_MANIFEST, "audio_review_id is not a safe identifier")
        stage_rel = f"_work/qwen_review_inputs/{audio_review_id}"
        stage_path = self.stage_root.resolve(stage_rel)
        if stage_path.exists():
            raise JobError(JobErrorKind.INTERNAL,
                           f"refusing to reuse existing agy staging directory {stage_rel!r}")
        self.stage_root.make_dir(stage_rel)
        self.stage_created_for = stage_owner_id or audio_review_id
        report: dict[str, Any] = {
            "backend": "agy", "status": "failed",
            "comparison": None, "comparison_reason": None,
            "comparison_guidance": AGY_COMPARISON_GUIDANCE,
            "policy": AGY_POLICY,
            "reliability": dict(AGY_RELIABILITY),
            "on_screen_text_note": AGY_TEXT_NOTE,
            "agy_provenance": {
                "executable_path": str(executable), "model": agy_settings.model,
                "exit_code": None, "duration_seconds": 0.0,
                "staged_audio_duration_seconds": None,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
                "prompt_sha256": None, "staged_audio_sha256": None,
                "frames": [], "staged_input_coverage": {
                    "source_audio": None, "frames": None,
                },
                "raw_stdout": "", "raw_stderr": "",
            },
            "errors": [], "limitations": list(AGY_LIMITATIONS),
            "input_coverage": {
                "requested_interval": [start_sec, start_sec + interval],
                "completed_intervals": [],
                "uncovered_intervals": [[start_sec, start_sec + interval]],
            },
            "windows": [], "batches": [], "has_truncated_responses": False,
        }
        if snapshot["mode"] == "joint":
            requested_frame_times = plan_frame_times(interval)
            report["input_coverage"]["frame_coverage"] = _frame_coverage(
                start_sec, interval, requested_frame_times, [],
            )
        try:
            result = self._stage_and_run(snapshot, source_path, stage_rel, executable,
                                         interval, start_sec, report, cancel)
            return result
        except AgyRunFailure:
            raise
        except JobError as exc:
            if exc.kind is JobErrorKind.CANCELLED:
                report["status"] = "cancelled"
            error_record = _job_error_record(exc)
            report["errors"] = [error_record]
            raise AgyRunFailure(exc, report) from exc
        except Exception as exc:  # noqa: BLE001 - classify unknown adapter failures at job boundary.
            mapped = JobError.from_exception(exc, origin="adapter")
            report["errors"] = [_job_error_record(mapped)]
            raise AgyRunFailure(mapped, report) from exc

    def _stage_and_run(self, snapshot: dict[str, Any], source_path: Path, stage_rel: str,
                       executable: Path, interval: float, start_sec: float,
                       report: dict[str, Any], cancel: Callable[[], bool] | None) -> dict[str, Any]:
        media_info = self._probe_media(
            source_path, demuxer=snapshot["target"]["demuxer"],
            ffmpeg_exe=self.settings.binaries.ffmpeg_exe, cancel=cancel,
        )
        audio = media_info.get("audio")
        if not isinstance(audio, dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "audio review source no longer has an audio stream")
        sample_rate = _positive_int(audio.get("sample_rate"), "source sample rate")
        channels = _positive_int(audio.get("channels"), "source channel count")
        output_rate = min(sample_rate, 48000)
        # FFprobe reports absolute PTS; review offsets are relative to the media origin.
        presentation_start = _finite(
            media_info.get("presentation_start_sec", 0.0), "media presentation start",
        )
        audio_start_abs, audio_end_abs = _audio_bounds(audio, default_start=presentation_start)
        audio_start = audio_start_abs - presentation_start
        audio_end = audio_end_abs - presentation_start
        requested_end = start_sec + interval
        overlap_start = max(start_sec, audio_start)
        overlap_end = min(requested_end, audio_end)
        report["agy_provenance"]["staged_input_coverage"]["source_audio"] = _audio_coverage(
            start_sec, interval, audio_start, audio_end,
        )
        if overlap_end <= overlap_start:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                "requested interval does not overlap the source audio stream",
            )
        padding_spans: list[tuple[float, float]] = []
        leading_padding = overlap_start - start_sec
        trailing_padding = requested_end - overlap_end
        if leading_padding > 0:
            padding_spans.append((0.0, leading_padding))
        if trailing_padding > 0:
            padding_spans.append((overlap_end - start_sec, interval))
        overlap_duration = overlap_end - overlap_start

        demuxer = snapshot["target"]["demuxer"]
        ffmpeg = _resolve_binary(self.settings.binaries.ffmpeg_exe, "ffmpeg")
        if ffmpeg is None:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "configured FFmpeg executable cannot be resolved")
        frame_times = plan_frame_times(interval) if snapshot["mode"] == "joint" else []
        audio_rel = f"{stage_rel}/audio.wav"
        audio_filters = [
            f"atrim=duration={overlap_duration:.9f}",
            "asetpts=PTS-STARTPTS",
        ]
        if leading_padding > 0:
            audio_filters.append(f"adelay=delays={leading_padding * 1000:.6f}ms:all=1")
        audio_filters.extend([
            f"apad=whole_dur={interval:.9f}",
            f"atrim=duration={interval:.9f}",
            "asetpts=N/SR/TB",
        ])
        audio_filter = ",".join(audio_filters)
        audio_command = [
            str(ffmpeg), "-hide_banner", "-nostdin", "-loglevel", "error",
            "-ss", f"{overlap_start:.6f}",
            "-protocol_whitelist", "file,pipe", "-f", str(demuxer), "-i", str(source_path),
            "-t", f"{interval:.6f}", "-map", f"0:{audio['index']}", "-af", audio_filter,
            "-vn", "-c:a", "pcm_s16le", "-ar", str(output_rate), "-ac", str(channels),
            "-f", "wav",
        ]
        audio_output = self.stage_root.write_with(
            audio_rel,
            lambda output: self._run_media([*audio_command, str(output)], cancel=cancel),
        )
        try:
            staged_audio_info = self._probe_media(
                audio_output, demuxer="wav", ffmpeg_exe=self.settings.binaries.ffmpeg_exe,
                cancel=cancel,
            )
        except JobError as exc:
            if exc.kind is JobErrorKind.CORRUPT_ARTIFACT:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "FFmpeg produced no usable staged audio samples for the requested interval",
                    cause=exc,
                ) from exc
            raise
        if not isinstance(staged_audio_info.get("audio"), dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "FFmpeg produced a staged WAV with no audio stream")
        staged_audio_duration = _finite(staged_audio_info.get("duration_sec"), "staged WAV duration")
        if (staged_audio_duration <= 0
                or abs(staged_audio_duration - interval) > _AUDIO_COVERAGE_TOLERANCE_SECONDS):
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                "FFmpeg produced a staged WAV that does not span the full requested interval",
            )
        report["agy_provenance"]["staged_audio_duration_seconds"] = staged_audio_duration
        report["agy_provenance"]["source_audio_bounds_seconds"] = [audio_start, audio_end]
        report["agy_provenance"]["staged_audio_padding_spans_clip_seconds"] = [
            [span_start, span_end] for span_start, span_end in padding_spans
        ]
        audio_hash = _sha256(audio_output)
        report["agy_provenance"]["staged_audio_sha256"] = audio_hash
        frames = []
        frame_times = []
        if snapshot["mode"] == "joint":
            video = media_info.get("video")
            if not isinstance(video, dict):
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               "joint review source no longer has a video stream")
            width = _positive_int(video.get("width"), "source video width")
            _positive_int(video.get("height"), "source video height")
            video_index = video.get("index")
            if type(video_index) is not int or video_index < 0:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "source video stream index is invalid")
            requested_frame_times = plan_frame_times(interval)
            video_start_abs, video_end_abs, video_duration_known = _video_bounds(
                video, presentation_start + media_info["duration_sec"],
                default_start=presentation_start,
            )
            video_start = video_start_abs - presentation_start
            video_end = video_end_abs - presentation_start
            frame_times = [
                clip_time for clip_time in requested_frame_times
                if video_start <= start_sec + clip_time
                and (not video_duration_known or start_sec + clip_time < video_end)
            ]
            source_video_end = video_end if video_duration_known else None
            report["agy_provenance"]["staged_input_coverage"]["frames"] = _frame_coverage(
                start_sec, interval, requested_frame_times, [],
                source_start=video_start, source_end=source_video_end,
            )
            for clip_time in frame_times:
                frame_name = f"frame_t{clip_time:06.1f}s.png"
                frame_rel = f"{stage_rel}/{frame_name}"
                command = [
                    str(ffmpeg), "-hide_banner", "-nostdin", "-loglevel", "error",
                    "-protocol_whitelist", "file,pipe", "-f", str(demuxer), "-i", str(source_path),
                    "-ss", f"{start_sec + clip_time:.6f}", "-map", f"0:{video_index}",
                ]
                if width > 640:
                    command.extend(["-vf", "scale=640:-2"])
                command.extend(["-frames:v", "1", "-an", "-sn", "-dn", "-f", "image2"])
                output = self.stage_root.write_with(
                    frame_rel,
                    lambda path, args=command: self._run_media([*args, str(path)], cancel=cancel),
                )
                if not output.is_file() or output.stat().st_size < 8:
                    self.stage_root.resolve(frame_rel).unlink(missing_ok=True)
                    report["agy_provenance"]["staged_input_coverage"]["frames"] = _frame_coverage(
                        start_sec, interval, requested_frame_times,
                        [row["time_clip_seconds"] for row in frames],
                        source_start=video_start, source_end=source_video_end,
                    )
                    continue
                with output.open("rb") as image_stream:
                    if image_stream.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                                       f"FFmpeg produced an invalid PNG for requested frame at {clip_time:g}s")
                frames.append({
                    "path": frame_name, "time_clip_seconds": clip_time,
                    "time_target_seconds": start_sec + clip_time,
                    "sha256": _sha256(output),
                })
                report["agy_provenance"]["staged_input_coverage"]["frames"] = _frame_coverage(
                    start_sec, interval, requested_frame_times,
                    [row["time_clip_seconds"] for row in frames],
                    source_start=video_start, source_end=source_video_end,
                )
            report["agy_provenance"]["frames"] = [
                {"filename": row["path"], "time_s": row["time_clip_seconds"], "sha256": row["sha256"]}
                for row in frames
            ]
            frame_times = [row["time_clip_seconds"] for row in frames]
            if not frames:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "joint review could not stage any picture frames for the requested interval",
                )

        prompt = build_prompt(
            mode=snapshot["mode"], duration_seconds=interval,
            brief=snapshot["brief"], frame_times=frame_times,
            padding_spans=padding_spans,
        )
        prompt_rel = f"{stage_rel}/prompt.md"
        self.stage_root.write_text(prompt_rel, prompt)
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        log_rel = f"{stage_rel}/agy.log"
        self.stage_root.write_with(log_rel, lambda path: path.open("xb").close())
        log_path = self.stage_root.resolve(log_rel)
        report["agy_provenance"]["prompt_sha256"] = prompt_hash
        # Rehash immediately before upload; the verified source must remain stable while staging.
        if _sha256(source_path) != snapshot["target"]["sha256"]:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "audio review source changed while agy media was being staged")
        command = [
            str(executable), "--model", self.settings.agy_review.model,
            "--sandbox", "--disable-slash-commands", "--log-file", str(log_path),
        ]
        outcome = self.backend.run(
            command, cwd=self.stage_root.resolve(stage_rel), stdin_text=prompt,
            timeout_sec=self.settings.agy_review.timeout_sec, cancel=cancel,
        )
        if (not isinstance(outcome, CommandOutcome)
                or (outcome.exit_code is not None and type(outcome.exit_code) is not int)
                or not isinstance(outcome.stdout, str) or not isinstance(outcome.stderr, str)
                or not isinstance(outcome.timed_out, bool) or not isinstance(outcome.cancelled, bool)
                or (outcome.stdin_write_error is not None
                    and not isinstance(outcome.stdin_write_error, str))
                or not isinstance(outcome.stdin_write_broken_pipe, bool)):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "agy process backend returned an invalid outcome")
        duration_seconds = _finite(outcome.duration_seconds, "duration_seconds")
        if duration_seconds < 0:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "agy process backend returned a negative duration")
        report["agy_provenance"]["exit_code"] = outcome.exit_code
        report["agy_provenance"]["duration_seconds"] = duration_seconds
        report["agy_provenance"]["raw_stdout"] = _bounded_text(outcome.stdout)
        report["agy_provenance"]["raw_stderr"] = _bounded_text(outcome.stderr)
        if outcome.timed_out:
            error = JobError(JobErrorKind.BUDGET_EXCEEDED,
                             f"agy audio review exceeded timeout_sec={self.settings.agy_review.timeout_sec}")
            report["errors"] = [_job_error_record(error)]
            raise AgyRunFailure(error, report)
        if outcome.cancelled:
            error = JobError(JobErrorKind.CANCELLED, "agy audio review was cancelled")
            report["status"] = "cancelled"
            report["errors"] = [_job_error_record(error)]
            raise AgyRunFailure(error, report)
        stdout = report["agy_provenance"]["raw_stdout"]
        if outcome.stdin_write_error is not None and (
                not outcome.stdin_write_broken_pipe or outcome.exit_code == 0):
            message = (
                f"could not send the complete agy prompt on stdin "
                f"(exit code {outcome.exit_code}): {outcome.stdin_write_error}"
            )
            stderr_tail = report["agy_provenance"]["raw_stderr"].strip()
            if stderr_tail:
                message += f"; stderr tail: {stderr_tail}"
            error = JobError(JobErrorKind.INTERNAL, message)
            report["status"] = "failed"
            report["errors"] = [_job_error_record(error)]
            raise AgyRunFailure(error, report)
        quota_message = _quota_message(report["agy_provenance"]["raw_stderr"])
        if quota_message is not None:
            quota_message = _bounded_text(quota_message, 4096)
            message = f"review_backend_quota_exhausted: {quota_message}"
            error = JobError(JobErrorKind.PROVIDER_RATE_LIMIT, message)
            report["agy_provenance"]["raw_stdout"] = stdout
            report["status"] = "failed"
            report["errors"] = [{
                **_job_error_record(error), "code": "review_backend_quota_exhausted",
                "retryable": True, "reset_message": _bounded_text(_quota_reset_text(report["agy_provenance"]["raw_stderr"]) or quota_message, 1024),
            }]
            raise AgyRunFailure(error, report)
        if outcome.exit_code != 0:
            message = f"agy review process exited with code {outcome.exit_code}"
            if report["agy_provenance"]["raw_stderr"].strip():
                message += f": {report['agy_provenance']['raw_stderr']}"
            error = JobError(JobErrorKind.PROVIDER_HTTP_4XX if _provider_rejection(outcome.stderr)
                             else JobErrorKind.INTERNAL, message)
            report["agy_provenance"]["raw_stdout"] = stdout
            report["status"] = "failed"
            report["errors"] = [_job_error_record(error)]
            raise AgyRunFailure(error, report)

        parsed = extract_json_object(stdout)
        if parsed is None:
            report["status"] = "unparsed"
            report["agy_provenance"]["raw_stdout"] = stdout
            report["comparison_reason"] = _comparison_note(snapshot, backend="agy")
            report["errors"] = []
            return report
        try:
            result = validate_result(parsed, mode=snapshot["mode"])
        except AgyResultError:
            report["status"] = "unparsed"
            report["agy_provenance"]["raw_stdout"] = stdout
            report["comparison_reason"] = _comparison_note(snapshot, backend="agy")
            report["errors"] = []
            return report
        translated = translate_times(result, start_sec=start_sec, duration_sec=interval)
        expected = snapshot.get("expected_events")
        try:
            comparison = compare_expected_events(
                translated.get("sound_events", []), expected, cancel=cancel,
            )
        except AgyComparisonCancelled as exc:
            error = JobError(
                JobErrorKind.CANCELLED,
                "agy audio review was cancelled during expected-event comparison",
            )
            report["status"] = "cancelled"
            report["errors"] = [_job_error_record(error)]
            raise AgyRunFailure(error, report) from exc
        report.update({
            **translated,
            "status": "completed", "comparison": comparison,
            "comparison_reason": _comparison_note(snapshot, backend="agy") if comparison is None else None,
            "errors": [],
        })
        _mark_reviewed_coverage(report)
        return report

    def _probe_media(self, source_path: Path, *, demuxer: str, ffmpeg_exe: str | Path,
                     cancel: Callable[[], bool] | None) -> dict[str, Any]:
        ffmpeg = _resolve_binary(ffmpeg_exe, "ffmpeg")
        if ffmpeg is None:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "configured FFmpeg executable cannot be resolved")
        ffprobe = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
        if not ffprobe.is_file():
            found = shutil.which("ffprobe")
            if found is None:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ffprobe was not found beside FFmpeg or on PATH")
            ffprobe = Path(found).resolve(strict=False)
        command = [
            str(ffprobe), "-hide_banner", "-v", "error", "-protocol_whitelist", "file",
            "-f", demuxer, "-show_entries",
            "format=format_name,duration,start_time:stream=index,codec_type,width,height,sample_rate,channels,duration,duration_ts,time_base,start_time:stream_disposition=attached_pic",
            "-of", "json", str(source_path),
        ]
        outcome = self._media_process.run(
            command, cwd=self.stage_root.path, stdin_text="", timeout_sec=_MEDIA_TIMEOUT_SECONDS,
            cancel=cancel,
        )
        if outcome.cancelled:
            raise JobError(JobErrorKind.CANCELLED, "agy review was cancelled during media probing")
        if outcome.timed_out:
            raise JobError(JobErrorKind.BUDGET_EXCEEDED, "ffprobe exceeded the media probing timeout")
        if outcome.exit_code != 0:
            detail = _bounded_text(outcome.stderr) or f"exit status {outcome.exit_code}"
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"ffprobe failed during agy review: {detail}")
        try:
            payload = json.loads(outcome.stdout)
            format_data = payload["format"]
            streams = payload["streams"]
            if not isinstance(format_data, dict) or not isinstance(streams, list):
                raise ValueError("format and streams must be objects and a list")
            format_start = _stream_start_seconds(format_data, "format start_time")
            presentation_start = format_start if format_start is not None else 0.0
            audio = next((row for row in streams if isinstance(row, dict)
                          and row.get("codec_type") == "audio"), None)
            video = next((row for row in streams if isinstance(row, dict)
                          and row.get("codec_type") == "video"
                          and not (isinstance(row.get("disposition"), dict) and row["disposition"].get("attached_pic"))), None)
            if audio is not None and _audio_metadata_bounds(
                audio, default_start=presentation_start,
            ) is None:
                packet_start, packet_end = self._probe_audio_packet_bounds(
                    ffprobe, source_path, demuxer=demuxer,
                    need_start=_audio_stream_start(audio) is None,
                    cancel=cancel,
                )
                audio = dict(audio)
                audio["packet_start_time"] = packet_start
                audio["packet_end_time"] = packet_end

            format_duration = _positive_media_seconds(format_data.get("duration"))
            duration_ends = [format_duration] if format_duration is not None else []
            for stream in streams:
                if not isinstance(stream, dict) or stream.get("codec_type") not in {"audio", "video"}:
                    continue
                bounds = _stream_metadata_bounds(
                    stream, f"{stream.get('codec_type')} stream",
                    default_start=presentation_start,
                )
                if bounds is not None:
                    duration_ends.append(bounds[1] - presentation_start)
            if audio is not None:
                duration_ends.append(
                    _audio_bounds(audio, default_start=presentation_start)[1] - presentation_start
                )
            duration = max(duration_ends, default=None)
            if duration is None or not math.isfinite(duration) or duration <= 0:
                raise ValueError("ffprobe returned no usable container, stream, or packet duration")
            return {
                "duration_sec": duration, "presentation_start_sec": presentation_start,
                "audio": audio, "video": video,
                "format": str(format_data.get("format_name", "unknown")),
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"ffprobe returned invalid media metadata: {exc}", cause=exc) from exc

    def _probe_audio_packet_bounds(self, ffprobe: Path, source_path: Path, *, demuxer: str,
                                   need_start: bool,
                                   cancel: Callable[[], bool] | None) -> tuple[float, float]:
        """Recover stream bounds from packet timestamps when stream duration is absent."""
        common = [
            str(ffprobe), "-hide_banner", "-v", "error", "-protocol_whitelist", "file",
            "-f", demuxer, "-select_streams", "a:0", "-show_packets", "-show_streams",
            "-show_format", "-count_packets", "-show_entries",
            "packet=pts_time,duration_time:stream=nb_read_packets:format=duration",
            "-of", "compact",
        ]
        packet_start: float | None = None
        if need_start:
            first = self._media_process.run(
                [*common, "-read_intervals", "%+#1", str(source_path)],
                cwd=self.stage_root.path, stdin_text="", timeout_sec=_MEDIA_TIMEOUT_SECONDS,
                cancel=cancel,
            )
            if first.cancelled:
                raise JobError(JobErrorKind.CANCELLED,
                               "agy review was cancelled during audio packet probing")
            if first.timed_out:
                raise JobError(JobErrorKind.BUDGET_EXCEEDED,
                               "ffprobe exceeded the audio packet probing timeout")
            if first.exit_code != 0:
                detail = _bounded_text(first.stderr) or f"exit status {first.exit_code}"
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               f"ffprobe could not determine the audio stream start: {detail}")
            packet_start = _first_packet_pts(first.stdout)
            if packet_start is None:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               "ffprobe returned no reliable first audio packet timestamp")

        # Limit packet work and retain a completion marker after the packet list. The
        # bounded stdout tail contains the final packet and stream summary; the summary
        # must report fewer than the cap, followed by the format trailer, to prove the
        # scan reached EOF instead of stopping at the packet bound.
        last = self._media_process.run(
            [*common, "-read_intervals", f"%+#{_MAX_AUDIO_PACKET_PROBE_PACKETS}",
             str(source_path)],
            cwd=self.stage_root.path, stdin_text="", timeout_sec=_MEDIA_TIMEOUT_SECONDS,
            cancel=cancel,
        )
        if last.cancelled:
            raise JobError(JobErrorKind.CANCELLED,
                           "agy review was cancelled during audio packet probing")
        if last.timed_out:
            raise JobError(JobErrorKind.BUDGET_EXCEEDED,
                           "ffprobe exceeded the audio packet probing timeout")
        if last.exit_code != 0:
            detail = _bounded_text(last.stderr) or f"exit status {last.exit_code}"
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           f"ffprobe could not determine the audio stream end: {detail}")
        packet_summary = _last_packet_summary(last.stdout)
        if packet_summary is None:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "ffprobe returned no complete audio packet scan")
        packet_end, packet_count = packet_summary
        if packet_count >= _MAX_AUDIO_PACKET_PROBE_PACKETS:
            raise JobError(
                JobErrorKind.BUDGET_EXCEEDED,
                "audio packet bound scan reached its packet limit before proving the stream end",
            )
        if packet_start is None:
            packet_start = 0.0
        if packet_end <= packet_start:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "ffprobe returned inconsistent audio packet bounds")
        return packet_start, packet_end

    def _run_media(self, command: Sequence[str], *, cancel: Callable[[], bool] | None) -> None:
        outcome = self._media_process.run(
            command, cwd=self.stage_root.path, stdin_text="", timeout_sec=_MEDIA_TIMEOUT_SECONDS,
            cancel=cancel,
        )
        if outcome.cancelled:
            raise JobError(JobErrorKind.CANCELLED, "agy review was cancelled during local media staging")
        if outcome.timed_out:
            raise JobError(JobErrorKind.BUDGET_EXCEEDED, "FFmpeg exceeded the media staging timeout")
        if outcome.exit_code != 0:
            detail = _bounded_text(outcome.stderr) or f"exit status {outcome.exit_code}"
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"FFmpeg failed during agy review staging: {detail}")


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JobError(JobErrorKind.INVALID_MANIFEST, f"{label} must be a finite number")
    try:
        converted = float(value)
    except (OverflowError, ValueError) as exc:
        raise JobError(JobErrorKind.INVALID_MANIFEST, f"{label} must be a finite number", cause=exc) from exc
    if not math.isfinite(converted):
        raise JobError(JobErrorKind.INVALID_MANIFEST, f"{label} must be a finite number")
    return converted


def _positive_int(value: object, label: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"{label} is invalid", cause=exc) from exc
    if isinstance(value, bool) or result <= 0 or str(result) != str(value):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"{label} is invalid")
    return result


def _resolve_binary(configured: object, name: str) -> Path | None:
    import shutil
    if isinstance(configured, (str, Path)):
        found = shutil.which(str(configured))
        if found:
            return Path(found).resolve(strict=False)
        try:
            path = Path(configured).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return None
        return path if path.is_file() else None
    found = shutil.which(name)
    return Path(found).resolve(strict=False) if found else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                       f"could not hash staged agy input {path.name!r}: {exc}", cause=exc) from exc
    return digest.hexdigest()


def _bounded_text(value: object, limit: int = _MAX_CAPTURE_BYTES) -> str:
    if not isinstance(value, str):
        return ""
    if len(value) <= limit:
        return value
    return "...[TRUNCATED]..." + value[-(limit - 18):]


def _quota_reset_text(stderr: str) -> str | None:
    import re

    match = re.search(r"Resets? in[^\r\n]*", stderr, re.IGNORECASE)
    return match.group(0).strip() if match else None


def _quota_message(stderr: str) -> str | None:
    import json
    import re

    reset_match = re.search(r"Resets? in[^\r\n]*", stderr, re.IGNORECASE)
    reset_line = reset_match.group(0).strip() if reset_match else None
    payload_message = None
    for line in stderr.splitlines():
        marker = "AGY_ERROR:"
        if marker not in line:
            continue
        payload_text = line.split(marker, 1)[1].strip()
        try:
            payload = json.loads(payload_text)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("status") != "RESOURCE_EXHAUSTED":
            continue
        for key in ("reset_message", "message", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                payload_message = value.strip()
                break
        break
    if payload_message is None and "RESOURCE_EXHAUSTED" not in stderr:
        return None
    parts = []
    for value in (payload_message, reset_line):
        if value and value not in parts:
            parts.append(value)
    if parts:
        return " | ".join(parts)
    return "agy reported RESOURCE_EXHAUSTED; reset time unavailable"
def _provider_rejection(stderr: str) -> bool:
    text = stderr.casefold()
    markers = (
        "invalid_argument", "unauthorized", "unauthenticated", "permission_denied",
        "authentication failed", "authentication error", "authentication required",
        "invalid api key", "invalid_api_key", "api key is invalid", "api_key_invalid",
        "invalid credential", "invalid credentials", "missing credentials",
        "http 401", "http 403", "status 401", "status 403",
    )
    return any(marker in text for marker in markers)


def clear_review_coverage(report: dict[str, Any]) -> None:
    """Mark a report wholly uncovered whenever no parsed review is being persisted."""
    coverage = report.get("input_coverage")
    if not isinstance(coverage, dict):
        return
    requested = coverage.get("requested_interval")
    if (not isinstance(requested, list) or len(requested) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(float(value)) for value in requested)):
        return
    start, end = float(requested[0]), float(requested[1])
    coverage["completed_intervals"] = []
    coverage["uncovered_intervals"] = [[start, end]] if end > start else []
    frame_coverage = coverage.get("frame_coverage")
    if isinstance(frame_coverage, dict):
        frame_requested = frame_coverage.get("requested_interval")
        if (isinstance(frame_requested, list) and len(frame_requested) == 2
                and all(not isinstance(value, bool) and isinstance(value, (int, float))
                        and math.isfinite(float(value)) for value in frame_requested)):
            frame_start, frame_end = float(frame_requested[0]), float(frame_requested[1])
            frame_coverage["completed_intervals"] = []
            frame_coverage["uncovered_intervals"] = (
                [[frame_start, frame_end]] if frame_end > frame_start else []
            )
        requested_times = frame_coverage.get("requested_frame_times_clip_seconds")
        if isinstance(requested_times, list):
            frame_coverage["completed_frame_times_clip_seconds"] = []
            frame_coverage["uncovered_frame_times_clip_seconds"] = list(requested_times)


def _mark_reviewed_coverage(report: dict[str, Any]) -> None:
    """Promote staged coverage only after agy returned a schema-valid review."""
    coverage = report.get("input_coverage")
    if not isinstance(coverage, dict):
        return
    requested = coverage.get("requested_interval")
    if not isinstance(requested, list) or len(requested) != 2:
        return
    start, end = float(requested[0]), float(requested[1])
    coverage["completed_intervals"] = [[start, end]] if end > start else []
    coverage["uncovered_intervals"] = []
    provenance = report.get("agy_provenance")
    staged = provenance.get("staged_input_coverage") if isinstance(provenance, dict) else None
    staged_frames = staged.get("frames") if isinstance(staged, dict) else None
    if isinstance(coverage.get("frame_coverage"), dict) and isinstance(staged_frames, dict):
        coverage["frame_coverage"] = copy.deepcopy(staged_frames)


def _audio_coverage(start_sec: float, requested_duration: float,
                    audio_start: float, audio_end: float) -> dict[str, Any]:
    requested_end = start_sec + requested_duration
    covered_start = max(start_sec, audio_start)
    covered_end = min(requested_end, audio_end)
    completed = [[covered_start, covered_end]] if covered_end > covered_start else []
    uncovered = _interval_complement(
        start_sec, requested_end, completed,
    )
    return {
        "requested_interval": [start_sec, requested_end],
        "completed_intervals": completed,
        "uncovered_intervals": uncovered,
    }


def _frame_coverage(start_sec: float, requested_duration: float,
                    requested_frame_times: Sequence[float],
                    completed_frame_times: Sequence[float], *,
                    source_start: float | None = None,
                    source_end: float | None = None) -> dict[str, Any]:
    requested_start, requested_end = start_sec, start_sec + requested_duration
    requested = [float(value) for value in requested_frame_times]
    completed = sorted(set(float(value) for value in completed_frame_times))
    bucket_width = (
        requested_duration / len(requested)
        if requested_duration > 120.0 and requested else 1.0
    )
    sample_intervals = []
    for value in completed:
        if not requested:
            continue
        index = min(range(len(requested)), key=lambda candidate: abs(requested[candidate] - value))
        if abs(requested[index] - value) > 1e-6:
            continue
        bucket_start = max(requested_start + index * bucket_width,
                           source_start if source_start is not None else requested_start)
        bucket_end = min(requested_start + min(requested_duration, (index + 1) * bucket_width),
                         source_end if source_end is not None else requested_end)
        if bucket_end > bucket_start:
            sample_intervals.append([bucket_start, bucket_end])
    completed_intervals = _merge_intervals(sample_intervals)
    uncovered_intervals = _interval_complement(
        requested_start, requested_end, completed_intervals,
    )
    completed_set = set(completed)
    return {
        "requested_interval": [requested_start, requested_end],
        "completed_intervals": completed_intervals,
        "uncovered_intervals": uncovered_intervals,
        "intervals_are_sample_envelope": False,
        "requested_frame_times_clip_seconds": requested,
        "completed_frame_times_clip_seconds": completed,
        "uncovered_frame_times_clip_seconds": [
            value for value in requested if value not in completed_set
        ],
    }


def _merge_intervals(intervals: Sequence[Sequence[float]]) -> list[list[float]]:
    merged: list[list[float]] = []
    for start, end in sorted((float(pair[0]), float(pair[1])) for pair in intervals):
        if not merged or start > merged[-1][1] + 1e-9:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def _interval_complement(start: float, end: float,
                         completed_intervals: Sequence[Sequence[float]]) -> list[list[float]]:
    result: list[list[float]] = []
    cursor = start
    for covered_start, covered_end in _merge_intervals(completed_intervals):
        if covered_start > cursor:
            result.append([cursor, min(covered_start, end)])
        cursor = max(cursor, covered_end)
        if cursor >= end:
            break
    if cursor < end:
        result.append([cursor, end])
    return result


def _positive_media_seconds(value: object) -> float | None:
    if value in (None, "N/A") or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _stream_start_seconds(stream: dict[str, Any], label: str) -> float | None:
    try:
        return _optional_seconds(stream.get("start_time"), label, default=None)
    except JobError:
        return None


def _audio_stream_start(audio: dict[str, Any]) -> float | None:
    return _stream_start_seconds(audio, "audio start_time")


def _stream_metadata_bounds(stream: dict[str, Any], label: str, *,
                            default_start: float = 0.0) -> tuple[float, float] | None:
    from fractions import Fraction

    start = _optional_seconds(stream.get("start_time"), f"{label} start_time", default=default_start)
    duration = _positive_media_seconds(stream.get("duration"))
    if duration is not None:
        return start, start + duration

    duration_ts = _positive_media_seconds(stream.get("duration_ts"))
    time_base = stream.get("time_base")
    if duration_ts is None or not isinstance(time_base, str):
        return None
    try:
        time_base_seconds = float(Fraction(time_base))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if not math.isfinite(time_base_seconds) or time_base_seconds <= 0:
        return None
    duration = duration_ts * time_base_seconds
    return (start, start + duration) if math.isfinite(duration) and duration > 0 else None


def _audio_metadata_bounds(audio: dict[str, Any], *,
                           default_start: float = 0.0) -> tuple[float, float] | None:
    return _stream_metadata_bounds(audio, "audio", default_start=default_start)


def _audio_bounds(audio: dict[str, Any], *, default_start: float = 0.0) -> tuple[float, float]:
    metadata_bounds = _audio_metadata_bounds(audio, default_start=default_start)
    if metadata_bounds is not None:
        return metadata_bounds

    start = _audio_stream_start(audio)
    if start is None:
        start = _optional_seconds(audio.get("packet_start_time"), "audio packet start_time", default=None)
    if start is None:
        start = default_start
    end = _optional_seconds(audio.get("packet_end_time"), "audio packet end_time", default=None)
    if end is None or end <= start:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            "source audio stream has no reliable duration for interval alignment",
        )
    return start, end


def _compact_fields(line: str, section: str) -> dict[str, str] | None:
    parts = line.strip().split("|")
    if not parts or parts[0] != section:
        return None
    fields: dict[str, str] = {}
    for part in parts[1:]:
        key, separator, value = part.partition("=")
        if separator:
            fields[key] = value
    return fields


def _first_packet_pts(stdout: str) -> float | None:
    for line in stdout.splitlines():
        fields = _compact_fields(line, "packet")
        if fields is None:
            continue
        try:
            timestamp = float(fields["pts_time"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(timestamp):
            return timestamp
    return None


def _last_packet_summary(stdout: str) -> tuple[float, int] | None:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    packet_positions = [index for index, line in enumerate(lines) if line.startswith("packet|")]
    stream_positions = [index for index, line in enumerate(lines) if line.startswith("stream|")]
    format_positions = [index for index, line in enumerate(lines) if line.startswith("format|")]
    if not packet_positions or not stream_positions or not format_positions:
        return None
    packet_position = packet_positions[-1]
    stream_position = stream_positions[-1]
    format_position = format_positions[-1]
    if not packet_position < stream_position < format_position:
        return None

    packet_fields = _compact_fields(lines[packet_position], "packet")
    stream_fields = _compact_fields(lines[stream_position], "stream")
    format_fields = _compact_fields(lines[format_position], "format")
    if packet_fields is None or stream_fields is None or format_fields is None:
        return None
    try:
        timestamp = float(packet_fields["pts_time"])
        duration = float(packet_fields["duration_time"])
        packet_count = int(stream_fields["nb_read_packets"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    end = timestamp + duration
    if (not math.isfinite(timestamp) or not math.isfinite(duration) or duration <= 0
            or not math.isfinite(end) or packet_count <= 0):
        return None
    return end, packet_count


def _video_bounds(video: dict[str, Any], fallback_end: float, *,
                  default_start: float = 0.0) -> tuple[float, float, bool]:
    from fractions import Fraction

    start = _optional_seconds(video.get("start_time"), "video start_time", default=default_start)
    duration = _optional_seconds(video.get("duration"), "video duration", default=None)
    if duration is None:
        duration_ts = _optional_seconds(video.get("duration_ts"), "video duration_ts", default=None)
        time_base = video.get("time_base")
        if duration_ts is not None and isinstance(time_base, str):
            try:
                time_base_seconds = float(Fraction(time_base))
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               "source video time_base is invalid", cause=exc) from exc
            if not math.isfinite(time_base_seconds) or time_base_seconds <= 0:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "source video time_base is invalid")
            duration = duration_ts * time_base_seconds
    if duration is None:
        return start, max(start, fallback_end), False
    if duration < 0:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "source video duration is negative")
    return start, start + duration, True


def _optional_seconds(value: object, label: str, *, default: float | None) -> float | None:
    if value in (None, "N/A"):
        return default
    if isinstance(value, bool):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"{label} is invalid")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"{label} is invalid", cause=exc) from exc
    if not math.isfinite(result):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"{label} is invalid")
    return result


def _comparison_note(snapshot: dict[str, Any], *, backend: str) -> str:
    expected = snapshot.get("expected_events")
    if backend != "agy":
        return "Expected-event comparison is supported only for agy records."
    if not expected:
        return "No expected events were supplied."
    return "Expected-event comparison was unavailable because no parsed agy result was produced."


def _job_error_record(error: JobError) -> dict[str, Any]:
    return {
        "family": "job", "kind": error.kind.value, "message": error.message,
        "retryable": error.retryable, "remediation": error.remediation,
    }


def re_full_id(value: object) -> bool:
    import re
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) is not None


AGY_COMPARISON_GUIDANCE = (
    "Events longer than 2 s are sustained. A sustained expected cue matches an onset within "
    "1 s or a sustained heard event contained within it with 0.25 s tolerance; point-like cues "
    "match onsets within 0.35 s, and two point-like events may also match by span overlap "
    "within 0.25 s. Boundaries are inclusive; each expected cue keeps its closest-onset heard "
    "event, voice-like claims need a matching voice-like cue, and missing cues require measurement."
)
AGY_POLICY = (
    "Trust agy for sound timing and its realism critique; verify sound identity and every "
    "picture claim, especially on-screen text and numbers, because a misread can change the story."
)
AGY_TEXT_NOTE = "Check on-screen text and numbers first; a misread can change the story."
AGY_RELIABILITY = {
    "sound_events": {"timing": "high", "identity": "verify"},
    "artificial_sounds": "high",
    "picture": "verify",
    "on_screen_text": "verify",
    "sound_picture_links": "verify",
}
AGY_LIMITATIONS = [
    "Advisory agy output; results are not reproducible and never grant approval.",
    "Review audio and joint-mode still frames are uploaded to Google through the creator's agy sign-in.",
    "Setup does not verify agy sign-in or quota; quota exhaustion requires an explicit resubmission decision.",
]
