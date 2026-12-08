"""Piper (CPU) speech synthesis for processed-source voices.

One subprocess per take. The text goes in on stdin, the interpreter is the Piper venv
under `spikes/05_voice/_work`, and nothing here installs, downloads or modifies that tree.
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestrator.domain.entities import Job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings

from .core import (
    PIPER_PYTHON,
    PIPER_SITE_PACKAGES,
    WORK_DIRECTORY,
    PiperRequest,
    PiperVoice,
    RunFiles,
    RuntimeFileCheck,
    TtsRequestError,
    TtsResult,
    TtsSetupError,
    inspect_runtime_directory,
    inspect_runtime_file,
    inspect_wav,
    job_error,
    last_lines,
    load_piper_catalog,
    repository_root,
    sha256_file,
)

_POLL_SECONDS = 0.2
_SETTINGS_HINT = "set enabled = true under [piper] in settings.toml"


@dataclass(frozen=True)
class PiperRuntimeStatus:
    """Read-only completeness inspection for the local Piper runtime and voice catalog."""

    python_present: bool
    partial_present: bool
    valid_voices: tuple[str, ...]
    missing_files: tuple[str, ...]
    size_mismatches: tuple[str, ...]
    hash_mismatches: tuple[str, ...]
    invalid_paths: tuple[str, ...]
    python_issue: str | None = None

    @property
    def complete(self) -> bool:
        return self.python_present and bool(self.valid_voices)

    @property
    def voice_issues(self) -> tuple[str, ...]:
        """Issues recorded on catalog voice files (warnings when another voice is complete)."""
        items: list[str] = []
        items.extend(f"missing {name}" for name in self.missing_files)
        items.extend(self.size_mismatches)
        items.extend(self.hash_mismatches)
        items.extend(self.invalid_paths)
        return tuple(items)

    @property
    def issues(self) -> tuple[str, ...]:
        items: list[str] = []
        if self.python_issue is not None:
            items.append(self.python_issue)
        elif not self.python_present:
            items.append(f"missing {PIPER_PYTHON}")
        items.extend(self.voice_issues)
        return tuple(items)


def _piper_file_error_message(relative: str, check: RuntimeFileCheck) -> str:
    if check.kind == "invalid_path":
        return f"Piper runtime path is not contained: {relative}"
    if check.kind == "link":
        return (
            f"Piper runtime path contains a symlink or junction ({check.link_path}); "
            f"expected a regular file: {relative}"
        )
    return f"Piper runtime file is missing: {check.path or relative}"


def _check_piper_python(
    repo_root: Path,
    *,
    project_root: ProjectRoot | None = None,
    job: Job | None = None,
    fail_fast: bool = False,
) -> tuple[bool, bool, str | None]:
    check = inspect_runtime_file(repo_root, PIPER_PYTHON, PIPER_PYTHON, project_root=project_root)
    if check.kind == "ok":
        return True, True, None
    if fail_fast:
        raise job_error(
            JobErrorKind.MISSING_MODEL_ARTIFACT,
            _piper_file_error_message(PIPER_PYTHON, check),
            job,
            check.cause,
        )
    return False, check.kind != "missing", check.issue


def _verify_piper_voice_files(
    repo_root: Path,
    voice: PiperVoice,
    *,
    project_root: ProjectRoot | None = None,
    verify_hashes: bool = False,
    hash_fn: Callable[[Path], str] = sha256_file,
    job: Job | None = None,
    fail_fast: bool = False,
) -> tuple[bool, bool, list[str], list[str], list[str], list[str]]:
    """Verify one catalog voice's ``.onnx`` and ``.onnx.json`` files.

    Returns ``(absent, ok, missing_files, size_mismatches, hash_mismatches, invalid_paths)``.
    """
    onnx_rel = voice.onnx_relative
    cfg_rel = voice.config_relative
    onnx_name = Path(onnx_rel).name
    cfg_name = Path(cfg_rel).name

    onnx_check = inspect_runtime_file(
        repo_root,
        onnx_rel,
        onnx_name,
        project_root=project_root,
        expected_size=voice.onnx_bytes,
    )
    cfg_check = inspect_runtime_file(
        repo_root,
        cfg_rel,
        cfg_name,
        project_root=project_root,
    )
    if not fail_fast and onnx_check.kind == "missing" and cfg_check.kind == "missing":
        return True, False, [], [], [], []

    missing_files: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    invalid_paths: list[str] = []
    voice_ok = True
    entries = (
        (onnx_rel, onnx_name, onnx_check, voice.onnx_sha256),
        (cfg_rel, cfg_name, cfg_check, voice.config_sha256),
    )

    for relative, label, check, _expected_sha256 in entries:
        if check.kind in ("ok", "size_mismatch"):
            continue
        voice_ok = False
        if fail_fast:
            raise job_error(
                JobErrorKind.MISSING_MODEL_ARTIFACT,
                _piper_file_error_message(relative, check),
                job,
                check.cause,
            )
        if check.issue is None:
            raise RuntimeError(f"RuntimeFileCheck({check.kind!r}) for {relative} missing issue text")
        if check.kind == "missing":
            missing_files.append(label)
        else:
            invalid_paths.append(check.issue)

    for relative, _label, check, _expected_sha256 in entries:
        if check.kind != "size_mismatch":
            continue
        voice_ok = False
        if fail_fast:
            if check.file_stat is None:
                raise RuntimeError(f"RuntimeFileCheck('size_mismatch') for {relative} missing stat")
            raise job_error(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"{check.path} is {check.file_stat.st_size} bytes; the catalog says {voice.onnx_bytes}",
                job,
            )
        if check.issue is None:
            raise RuntimeError(f"RuntimeFileCheck('size_mismatch') for {relative} missing issue text")
        size_mismatches.append(check.issue)

    if verify_hashes and voice_ok:
        for relative, label, check, expected_sha256 in entries:
            if check.path is None:
                raise RuntimeError(f"RuntimeFileCheck('ok') for {relative} missing path")
            try:
                digest = hash_fn(check.path).lower()
            except OSError as exc:
                voice_ok = False
                if fail_fast:
                    raise job_error(
                        JobErrorKind.MISSING_MODEL_ARTIFACT,
                        f"Piper runtime file could not be hashed: {check.path}",
                        job,
                        exc,
                    ) from exc
                detail = exc.strerror or str(exc)
                invalid_paths.append(f"unreadable {label}: {detail}")
                continue
            if digest != expected_sha256.lower():
                voice_ok = False
                if fail_fast:
                    raise job_error(
                        JobErrorKind.CORRUPT_ARTIFACT,
                        f"{check.path} does not match the catalog SHA-256 for {voice.voice_id}",
                        job,
                    )
                hash_mismatches.append(f"{label} (SHA-256 mismatch)")

    return False, voice_ok, missing_files, size_mismatches, hash_mismatches, invalid_paths


def inspect_piper_runtime(
    repo_root: Path,
    *,
    verify_hashes: bool = False,
    hasher: Callable[[Path], str] | None = None,
) -> PiperRuntimeStatus:
    """Inspect Piper interpreter and catalog voices without running subprocesses.

    Requires the Piper interpreter and at least one complete, verified catalog voice.
    Problems with other partially present catalog voices are recorded in the status
    issue fields as warnings rather than failing stage readiness. When ``verify_hashes``
    is false, only regular file presence and pinned ``onnx_bytes`` size are checked.
    """
    voices = tuple(load_piper_catalog().values())
    python_present, py_partial, python_issue = _check_piper_python(repo_root, fail_fast=False)
    piper_env_rel = f"{WORK_DIRECTORY}/piper_env"
    env_present, env_issue, _ = inspect_runtime_directory(repo_root / piper_env_rel, piper_env_rel)
    partial_present = py_partial or env_present
    if env_issue is not None and python_issue is None:
        python_present = False
        python_issue = env_issue

    missing_files: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    invalid_paths: list[str] = []
    valid_voices: list[str] = []
    absent_voice_files: list[str] = []
    hash_fn = hasher or sha256_file

    for voice in voices:
        absent, voice_ok, v_missing, v_sizes, v_hashes, v_invalid = _verify_piper_voice_files(
            repo_root,
            voice,
            verify_hashes=verify_hashes,
            hash_fn=hash_fn,
            fail_fast=False,
        )
        if absent:
            absent_voice_files.extend((Path(voice.onnx_relative).name, Path(voice.config_relative).name))
            continue
        partial_present = True
        missing_files.extend(v_missing)
        size_mismatches.extend(v_sizes)
        hash_mismatches.extend(v_hashes)
        invalid_paths.extend(v_invalid)
        if voice_ok:
            valid_voices.append(voice.voice_id)

    if not valid_voices and not missing_files and not size_mismatches and not hash_mismatches and not invalid_paths:
        missing_files.extend(absent_voice_files)

    return PiperRuntimeStatus(
        python_present=python_present,
        partial_present=partial_present,
        valid_voices=tuple(valid_voices),
        missing_files=tuple(missing_files),
        size_mismatches=tuple(size_mismatches),
        hash_mismatches=tuple(hash_mismatches),
        invalid_paths=tuple(invalid_paths),
        python_issue=python_issue,
    )


class PiperAdapter:
    def __init__(self, root: ProjectRoot, settings: Settings, *,
                 popen: Callable[..., Any] = subprocess.Popen,
                 repository: ProjectRoot | None = None) -> None:
        self.root, self.settings, self.popen = root, settings, popen
        self.repository = repository or repository_root()
        self._catalog = load_piper_catalog()

    def voice(self, voice_id: str) -> PiperVoice:
        try:
            return self._catalog[voice_id]
        except KeyError:
            raise TtsRequestError(
                f"voice_id {voice_id!r} is not in the Piper voice catalog; "
                f"allowed: {sorted(self._catalog)}"
            ) from None

    def require_ready(self, voice_id: str) -> PiperVoice:
        """Cheap pre-submission checks: enabled, a catalog voice, files present."""
        if not self.settings.piper.enabled:
            raise TtsSetupError(f"Piper is disabled; {_SETTINGS_HINT}")
        voice = self.voice(voice_id)
        for relative in (PIPER_PYTHON, voice.onnx_relative, voice.config_relative):
            if not self.repository.resolve(relative).is_file():
                raise TtsSetupError(f"Piper runtime file is missing: {relative}")
        return voice

    # -- synthesis ---------------------------------------------------------------------

    def invoke(self, request: Any, job: Job, *, queue: Any = None,
               cancel: Callable[[], bool] | None = None) -> Any:
        """The job runner's `Adapter` protocol: an `AdapterRequest` carrying a PiperRequest."""
        from orchestrator.service.runner import AdapterResult

        result = self.synthesize(request.payload["request"], job, queue=queue,
                                 cancel=cancel or request.payload.get("cancel_check"))
        return AdapterResult(artifact_path=result.take_path, value=result)

    def synthesize(self, request: PiperRequest, job: Job, *, queue: Any = None,
                   cancel: Callable[[], bool] | None = None) -> TtsResult:
        request = PiperRequest.model_validate(request.model_dump(mode="python"))
        if not self.settings.piper.enabled:
            raise TtsSetupError(f"Piper is disabled; {_SETTINGS_HINT}")
        files = RunFiles(self.root, request)
        files.prepare(request.text)
        started = time.monotonic()
        report: dict[str, Any] = {
            "engine": "piper", "status": "running", "run_id": request.run_id,
            "shot_id": request.shot_id, "shot_version": request.shot_version,
            "settings": request.settings_record, "text_sha256": request.text_sha256,
            "text_bytes": len(request.text.encode("utf-8")),
        }
        try:
            voice = self._verified_voice(request.voice_id, job)
            report["engine_version"] = self._piper_version()
            report["voice"] = voice.model_dump(mode="json") | {"verified": True}
            stderr = self._run_piper(request, voice, files, job, cancel)
            self.root.write_bytes(files.stderr, stderr)
            facts = inspect_wav(self.root.resolve(files.temporary_take), job=job)
            files.publish_take()
            take_sha256 = sha256_file(self.root.resolve(files.take))
            report.update(
                status="completed", sha256=take_sha256, sample_rate=facts.sample_rate,
                channels=facts.channels, frames=facts.frames,
                duration_seconds=facts.duration_seconds,
                timings={"wall_seconds": time.monotonic() - started},
            )
            report_sha256 = files.write_report(report)
        except BaseException as exc:
            self._record_failure(files, report, exc, started)
            raise
        return TtsResult(
            engine="piper", run_id=request.run_id, tool_version=report["engine_version"],
            take_path=files.take, take_sha256=take_sha256, text_path=files.text,
            text_sha256=request.text_sha256, report_path=files.report,
            report_sha256=report_sha256, log_path=files.stderr, sample_rate=facts.sample_rate,
            channels=facts.channels, duration_seconds=facts.duration_seconds,
        )

    def _verified_voice(self, voice_id: str, job: Job) -> PiperVoice:
        """Refuse any voice whose bytes differ from the catalog (model weights are code)."""
        voice = self.voice(voice_id)
        _check_piper_python(self.repository.path, project_root=self.repository, job=job, fail_fast=True)
        _verify_piper_voice_files(
            self.repository.path,
            voice,
            project_root=self.repository,
            verify_hashes=True,
            hash_fn=sha256_file,
            job=job,
            fail_fast=True,
        )
        return voice

    def _piper_version(self) -> str:
        """The `piper-tts` distribution version, read from its metadata (no process)."""
        site = self.repository.resolve(PIPER_SITE_PACKAGES)
        for metadata in sorted(site.glob("piper_tts-*.dist-info/METADATA")):
            match = re.search(r"^Version:\s*(\S+)", metadata.read_text(encoding="utf-8"), re.MULTILINE)
            if match:
                return match.group(1)
        return "unknown"

    def _run_piper(self, request: PiperRequest, voice: PiperVoice, files: RunFiles, job: Job,
                   cancel: Callable[[], bool] | None) -> bytes:
        argv = [str(self.repository.resolve(PIPER_PYTHON)), "-I", "-m", "piper",
                "-m", str(self.repository.resolve(voice.onnx_relative)),
                "-c", str(self.repository.resolve(voice.config_relative)),
                "-f", str(self.root.resolve(files.temporary_take))]
        if request.length_scale is not None:
            argv += ["--length-scale", repr(request.length_scale)]
        if request.sentence_silence_seconds is not None:
            argv += ["--sentence-silence", repr(request.sentence_silence_seconds)]
        timeout = self.settings.piper.timeout_seconds
        try:
            process = self.popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, shell=False, cwd=self.root.path)
        except OSError as exc:
            raise job_error(JobErrorKind.WORKER_UNREACHABLE, f"Piper launch failed: {exc}", job, exc) from exc
        cancelled = threading.Event()
        finished = threading.Event()

        def watch_for_cancellation() -> None:
            # `communicate` blocks for the whole timeout, so a cancel is delivered by a
            # watcher that kills the process out from under it.
            while not finished.wait(_POLL_SECONDS):
                if cancel():
                    cancelled.set()
                    process.kill()
                    return

        watcher = None
        if cancel is not None:
            watcher = threading.Thread(target=watch_for_cancellation, daemon=True,
                                       name=f"piper-cancel-{request.run_id}")
            watcher.start()
        try:
            _, stderr = process.communicate(input=request.text.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            captured = self._kill(process)
            raise self._stopped_error(JobErrorKind.BUDGET_EXCEEDED, files, captured, job,
                                      f"Piper exceeded its {timeout:g} s timeout ([piper].timeout_seconds)") from None
        finally:
            finished.set()
            if watcher is not None:
                watcher.join()
        # The watcher may not have polled yet when something else (the runner, a lease
        # forced unload) ended the process; a cancel is a cancel whoever delivered it.
        if cancelled.is_set() or (cancel is not None and cancel()):
            raise self._stopped_error(JobErrorKind.CANCELLED, files, stderr or b"", job,
                                      "Piper synthesis cancelled")
        stderr = stderr or b""
        if process.returncode != 0:
            self.root.write_bytes(files.stderr, stderr)
            tail = last_lines(stderr)
            kind = (JobErrorKind.DISK_EXHAUSTED if "no space left" in tail.lower()
                    else JobErrorKind.INTERNAL)
            raise job_error(kind, f"Piper exited with status {process.returncode}: {tail}", job)
        return stderr

    @staticmethod
    def _kill(process: Any) -> bytes:
        """Kill the process and return whatever stderr it had produced."""
        process.kill()
        try:
            _, stderr = process.communicate(timeout=5)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            return b""
        return stderr or b""

    def _stopped_error(self, kind: JobErrorKind, files: RunFiles, stderr: bytes, job: Job,
                       message: str) -> JobError:
        """Persist the captured stderr and carry its last lines in the error."""
        self.root.write_bytes(files.stderr, stderr)
        tail = last_lines(stderr)
        return job_error(kind, f"{message}: {tail}" if tail else message, job)

    def _record_failure(self, files: RunFiles, report: dict[str, Any], error: BaseException,
                        started: float) -> None:
        """Leave a failure report and no take. A secondary failure annotates the primary."""
        status = ("cancelled" if isinstance(error, JobError) and error.kind is JobErrorKind.CANCELLED
                  else "failed")
        report.update(status=status, error={
            "type": type(error).__name__, "message": str(error),
            "kind": error.kind.value if isinstance(error, JobError) else None,
        }, timings={"wall_seconds": time.monotonic() - started})
        try:
            files.discard_partial_take()
            self.root.resolve(files.take).unlink(missing_ok=True)
            files.write_report(report)
        except Exception as secondary:  # noqa: BLE001 - never mask the run's own failure.
            error.add_note(f"Piper failure report could not be written: {type(secondary).__name__}: {secondary}")

    def close(self) -> None:
        return None
