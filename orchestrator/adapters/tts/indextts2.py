"""IndexTTS-2 (GPU) diegetic speech synthesis, supervised per job.

IndexTTS-2 is not a resident server: each job spawns one `indextts2_worker.py` process,
which loads the models, makes one take and exits. The GPU lease, though, wants a stable
worker identity that exists before the job starts and can be terminated by the watchdog.
`IndexTTS2WorkerControl` bridges the two: its pid is this process (as for H3), and its
`terminate()` kills whichever worker process the current attempt has launched.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestrator.adapters.worker_supervision import (
    PerJobWorkerControl,
    WorkerAttempt,
    kill_process_tree,
    read_json_result,
    wait_for_worker,
    write_json_request,
)
from orchestrator.domain.entities import Asset, Job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.runtime_locations import resolve_runtime_directory
from orchestrator.platform.settings import Settings
from orchestrator.platform.worker_env import scrub_worker_environment
from orchestrator.store.json_store import ProjectStore, RecordNotFound

from .core import (
    INDEXTTS2_AUXILIARY_FILES,
    INDEXTTS2_CHECKPOINTS,
    INDEXTTS2_COMMIT,
    INDEXTTS2_CONFIG,
    INDEXTTS2_CONFIG_SHA256,
    INDEXTTS2_PYTHON,
    INDEXTTS2_WEIGHT_PINS,
    EmotionReference,
    EmotionText,
    EmotionVector,
    IndexTTS2WeightPin,
    IndexTts2Request,
    RunFiles,
    RuntimeFileCheck,
    TtsResult,
    TtsSetupError,
    inspect_runtime_directory,
    inspect_runtime_file,
    inspect_runtime_interpreter,
    inspect_wav,
    job_error,
    last_lines,
    require_cancel_clear,
    sha256_file,
)

WORKER_SCRIPT = Path(__file__).with_name("indextts2_worker.py")
_POLL_SECONDS = 0.2
#: What the worker's result file holds once a take is complete.
_RESULT_KEYS = frozenset({
    "load_seconds", "generation_seconds", "max_memory_allocated_bytes", "max_memory_reserved_bytes",
})
_SETTINGS_HINT = "set enabled = true and explicit reservations under [indextts2] in settings.toml"
_VERIFIED_WEIGHT_FILES: set[tuple[Path, int, int, str]] = set()
_VERIFICATION_CACHE_LOCK = threading.Lock()

#: Worker error codes (see indextts2_worker.py) mapped onto the closed FR-27 taxonomy.
_WORKER_ERROR_KINDS = {
    "missing_model_file": JobErrorKind.MISSING_MODEL_ARTIFACT,
    "cuda_unavailable": JobErrorKind.WORKER_UNREACHABLE,
    "out_of_memory": JobErrorKind.OUT_OF_MEMORY,
    "no_audio": JobErrorKind.CORRUPT_ARTIFACT,
    "download_forbidden": JobErrorKind.MISSING_MODEL_ARTIFACT,
}


_Attempt = WorkerAttempt
_kill_process_tree = kill_process_tree


@dataclass(frozen=True)
class IndexTTS2RuntimeStatus:
    """Read-only completeness inspection for the local IndexTTS-2 runtime and pins."""

    python_present: bool
    partial_present: bool
    missing_files: tuple[str, ...]
    size_mismatches: tuple[str, ...]
    hash_mismatches: tuple[str, ...]
    invalid_paths: tuple[str, ...]
    python_issue: str | None = None
    commit_issue: str | None = None

    @property
    def complete(self) -> bool:
        return (
            self.python_present
            and not self.missing_files
            and not self.size_mismatches
            and not self.hash_mismatches
            and not self.invalid_paths
            and self.commit_issue is None
        )

    @property
    def issues(self) -> tuple[str, ...]:
        items: list[str] = []
        if self.python_issue is not None:
            items.append(self.python_issue)
        elif not self.python_present:
            items.append(f"missing {INDEXTTS2_PYTHON}")
        items.extend(f"missing {name}" for name in self.missing_files)
        items.extend(self.size_mismatches)
        items.extend(self.hash_mismatches)
        items.extend(self.invalid_paths)
        if self.commit_issue is not None:
            items.append(self.commit_issue)
        return tuple(items)


@dataclass(frozen=True)
class _IndexTTS2RuntimeEvaluation:
    status: IndexTTS2RuntimeStatus
    commit: str | None = None
    config_sha256: str | None = None
    weights_digest: str | None = None


def _runtime_file_error_message(relative: str, check: RuntimeFileCheck) -> str:
    if check.kind == "invalid_path":
        return f"IndexTTS-2 runtime path is not contained: {relative}"
    if check.kind == "link":
        return (
            f"IndexTTS-2 runtime path contains a symlink or junction ({check.link_path}); "
            f"expected a regular file: {relative}"
        )
    return f"IndexTTS-2 file is missing and will not be downloaded: {relative}"


def _pinned_file_error_message(relative: str, pin: IndexTTS2WeightPin, check: RuntimeFileCheck) -> str:
    if check.kind == "invalid_path":
        return f"IndexTTS-2 pinned path is not contained: {relative}"
    if check.kind == "link":
        return (
            f"IndexTTS-2 pinned path contains a symlink or junction ({check.link_path}); "
            f"expected a regular file: {relative}"
        )
    if check.kind == "not_regular":
        return f"IndexTTS-2 pinned path is not a regular file: {relative}"
    if check.kind == "size_mismatch" and check.file_stat is not None:
        return (
            f"IndexTTS-2 pinned file {relative} has byte size {check.file_stat.st_size}; "
            f"expected {pin.size}"
        )
    return f"IndexTTS-2 pinned file is missing or unreadable: {relative}"


def _evaluate_indextts2_runtime(
    runtime_dir: Path,
    *,
    verify_weight_hashes: bool = False,
    hasher: Callable[[Path], str] | None = None,
    cancel: Callable[[], bool] | None = None,
    job: Job | None = None,
    use_cache: bool = False,
    fail_fast: bool = False,
) -> _IndexTTS2RuntimeEvaluation:
    """Single source of truth for IndexTTS-2 runtime, config, pin, link, and commit checks."""
    pins: tuple[IndexTTS2WeightPin, ...] = tuple(INDEXTTS2_WEIGHT_PINS)
    auxiliaries = tuple(INDEXTTS2_AUXILIARY_FILES)
    checkpoints_rel = INDEXTTS2_CHECKPOINTS
    config_rel = INDEXTTS2_CONFIG
    config_label = config_rel.removeprefix(f"{checkpoints_rel}/")
    python_rel = INDEXTTS2_PYTHON
    expected_config_sha256 = INDEXTTS2_CONFIG_SHA256
    expected_commit = INDEXTTS2_COMMIT
    runtime_dir = runtime_dir.expanduser().resolve(strict=False)
    base_root = runtime_dir

    def hash_file(path: Path, cancel_message: str) -> str:
        if hasher is not None:
            return hasher(path).lower()
        if cancel is None:
            return sha256_file(path).lower()
        return sha256_file(
            path,
            on_chunk=lambda: require_cancel_clear(cancel, job, cancel_message),
        ).lower()

    partial_present = False
    missing_files: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    invalid_paths: list[str] = []
    failed_paths: set[str] = set()
    saw_unreadable_under_checkpoints = False

    def raise_if_fail_fast(
        kind: JobErrorKind, message: str, cause: BaseException | None = None
    ) -> None:
        if fail_fast:
            raise job_error(kind, message, job, cause)

    python_present = False
    python_issue: str | None = None
    py_check = inspect_runtime_interpreter(
        runtime_dir, python_rel, str(runtime_dir / python_rel)
    )
    if py_check.kind == "ok":
        partial_present = True
        python_present = True
    else:
        if py_check.kind != "missing":
            partial_present = True
        python_issue = py_check.issue
        raise_if_fail_fast(
            JobErrorKind.MISSING_MODEL_ARTIFACT,
            _runtime_file_error_message(str(runtime_dir / python_rel), py_check),
            py_check.cause,
        )

    repo_dir_present, repo_dir_issue, repo_dir_err = inspect_runtime_directory(
        runtime_dir, str(runtime_dir)
    )
    if repo_dir_present:
        partial_present = True
    if repo_dir_issue is not None:
        raise_if_fail_fast(
            JobErrorKind.MISSING_MODEL_ARTIFACT,
            f"IndexTTS-2 runtime directory is unreadable: {runtime_dir}",
            repo_dir_err,
        )
        if python_issue is None:
            python_present = False
            python_issue = repo_dir_issue

    config_path: Path | None = None
    runtime_entries: list[tuple[str, str]] = [
        (config_rel, str(runtime_dir / config_rel))
    ]
    runtime_entries.extend(
        (f"{checkpoints_rel}/{aux}", str(runtime_dir / checkpoints_rel / aux))
        for aux in auxiliaries
    )
    for relative, label in runtime_entries:
        check = inspect_runtime_file(runtime_dir, relative, label)
        if check.kind == "ok":
            partial_present = True
            if relative == config_rel:
                config_path = check.path
            continue
        failed_paths.add(relative)
        if check.kind != "missing":
            partial_present = True
        if check.kind == "unreadable":
            saw_unreadable_under_checkpoints = True
        raise_if_fail_fast(
            JobErrorKind.MISSING_MODEL_ARTIFACT,
            _runtime_file_error_message(label, check),
            check.cause,
        )
        if check.issue is None:
            raise RuntimeError(f"RuntimeFileCheck({check.kind!r}) for {relative} missing issue text")
        if check.kind == "missing":
            missing_files.append(label)
        else:
            invalid_paths.append(check.issue)

    pinned_files: list[tuple[IndexTTS2WeightPin, str, Path, os.stat_result]] = []
    for pin in pins:
        relative = f"{checkpoints_rel}/{pin.path}"
        if relative in failed_paths:
            continue
        check = inspect_runtime_file(
            runtime_dir,
            relative,
            str(runtime_dir / relative),
            expected_size=pin.size,
        )
        if check.kind == "ok":
            partial_present = True
            if check.path is None or check.file_stat is None:
                raise RuntimeError(f"RuntimeFileCheck('ok') for {relative} missing path or stat")
            pinned_files.append((pin, relative, check.path, check.file_stat))
            continue
        failed_paths.add(relative)
        if check.kind != "missing":
            partial_present = True
        if check.kind == "unreadable":
            saw_unreadable_under_checkpoints = True
        raise_if_fail_fast(
            JobErrorKind.MISSING_MODEL_ARTIFACT,
            _pinned_file_error_message(str(runtime_dir / relative), pin, check),
            check.cause,
        )
        if check.issue is None:
            raise RuntimeError(f"RuntimeFileCheck({check.kind!r}) for {relative} missing issue text")
        if check.kind == "missing":
            missing_files.append(str(runtime_dir / relative))
        elif check.kind == "size_mismatch":
            size_mismatches.append(check.issue)
        else:
            invalid_paths.append(check.issue)

    ckpt_dir_present, ckpt_dir_issue, ckpt_dir_err = inspect_runtime_directory(
        base_root / checkpoints_rel, str(runtime_dir / checkpoints_rel)
    )
    if ckpt_dir_present:
        partial_present = True
    if ckpt_dir_issue is not None:
        raise_if_fail_fast(
            JobErrorKind.MISSING_MODEL_ARTIFACT,
            f"IndexTTS-2 checkpoints directory is unreadable: {runtime_dir / checkpoints_rel}",
            ckpt_dir_err,
        )
        if not saw_unreadable_under_checkpoints:
            invalid_paths.append(ckpt_dir_issue)

    config_sha256: str | None = None
    if config_rel not in failed_paths and config_path is not None:
        if fail_fast:
            require_cancel_clear(cancel, job, "IndexTTS-2 weight verification cancelled")
        try:
            config_sha256 = hash_file(config_path, "IndexTTS-2 weight verification cancelled")
        except OSError as exc:
            failed_paths.add(config_rel)
            raise_if_fail_fast(
                JobErrorKind.MISSING_MODEL_ARTIFACT,
                f"IndexTTS-2 config file is unreadable: {runtime_dir / config_rel}",
                exc,
            )
            detail = exc.strerror or str(exc)
            invalid_paths.append(f"unreadable {config_label}: {detail}")
        else:
            if config_sha256 != expected_config_sha256.lower():
                failed_paths.add(config_rel)
                raise_if_fail_fast(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"{runtime_dir / config_rel} does not match the pinned SHA-256: expected "
                    f"{expected_config_sha256}, observed {config_sha256}",
                )
                hash_mismatches.append(f"{config_label} (SHA-256 mismatch)")

    if verify_weight_hashes:
        for pin, relative, path, file_stat in pinned_files:
            if relative in failed_paths:
                continue
            cache_key = (path, file_stat.st_size, file_stat.st_mtime_ns, pin.sha256)
            if use_cache:
                with _VERIFICATION_CACHE_LOCK:
                    if cache_key in _VERIFIED_WEIGHT_FILES:
                        continue
            if fail_fast:
                require_cancel_clear(
                    cancel, job, f"IndexTTS-2 weight verification cancelled: {runtime_dir / relative}"
                )
            try:
                observed_sha256 = hash_file(
                    path, f"IndexTTS-2 weight verification cancelled: {runtime_dir / relative}"
                )
            except OSError as exc:
                raise_if_fail_fast(
                    JobErrorKind.MISSING_MODEL_ARTIFACT,
                    f"IndexTTS-2 pinned file could not be hashed: {relative}",
                    exc,
                )
                detail = exc.strerror or str(exc)
                invalid_paths.append(f"unreadable {pin.path}: {detail}")
                continue
            if observed_sha256 != pin.sha256.lower():
                raise_if_fail_fast(
                    JobErrorKind.MISSING_MODEL_ARTIFACT,
                    f"IndexTTS-2 pinned file {runtime_dir / relative} SHA-256 mismatch: expected "
                    f"{pin.sha256}, observed {observed_sha256}",
                )
                hash_mismatches.append(f"{runtime_dir / relative} (SHA-256 mismatch)")
                continue
            if use_cache:
                with _VERIFICATION_CACHE_LOCK:
                    _VERIFIED_WEIGHT_FILES.add(cache_key)

    commit_issue: str | None = None
    try:
        commit = _git_head(runtime_dir)
    except OSError:
        commit = None
    if commit != expected_commit:
        commit_message = (
            f"{runtime_dir} is at {commit or 'an unreadable commit'}, "
            f"not the pinned {expected_commit}"
        )
        raise_if_fail_fast(JobErrorKind.CORRUPT_ARTIFACT, commit_message)
        commit_issue = commit_message

    weights_digest = hashlib.sha256(
        "\n".join(sorted(f"{pin.path}:{pin.sha256}" for pin in pins)).encode("utf-8")
    ).hexdigest()
    return _IndexTTS2RuntimeEvaluation(
        status=IndexTTS2RuntimeStatus(
            python_present=python_present,
            partial_present=partial_present,
            missing_files=tuple(missing_files),
            size_mismatches=tuple(size_mismatches),
            hash_mismatches=tuple(hash_mismatches),
            invalid_paths=tuple(invalid_paths),
            python_issue=python_issue,
            commit_issue=commit_issue,
        ),
        commit=commit,
        config_sha256=config_sha256,
        weights_digest=weights_digest,
    )


def inspect_indextts2_runtime(
    runtime_dir: Path,
    *,
    verify_hashes: bool = False,
    hasher: Callable[[Path], str] | None = None,
) -> IndexTTS2RuntimeStatus:
    """Inspect IndexTTS-2 interpreter, config.yaml, auxiliaries, pinned weights, and commit.

    When ``verify_hashes`` is false (used by ``setup_status``), large pinned weights are
    checked for regular-file presence and pinned byte sizes without hashing; ``config.yaml``
    SHA-256 and `.git` commit checks still run because both are cheap and read-only.
    """
    return _evaluate_indextts2_runtime(
        runtime_dir,
        verify_weight_hashes=verify_hashes,
        hasher=hasher,
        fail_fast=False,
    ).status


class IndexTTS2WorkerControl(PerJobWorkerControl):
    """Lease-facing control for the IndexTTS-2 per-job subprocess."""

    def __init__(self) -> None:
        super().__init__("IndexTTS-2")


class IndexTTS2Adapter:
    def __init__(self, root: ProjectRoot, settings: Settings, *,
                 popen: Callable[..., Any] = subprocess.Popen,
                 repository: ProjectRoot | None = None) -> None:
        self.root, self.settings, self.popen = root, settings, popen
        self.runtime_directory = (
            repository.path
            if repository is not None
            else resolve_runtime_directory(
                "indextts2", getattr(settings.indextts2, "runtime_dir", None)
            )
        ).expanduser().resolve(strict=False)
        self._worker = IndexTTS2WorkerControl()

    @property
    def worker(self) -> IndexTTS2WorkerControl:
        return self._worker

    # -- readiness ---------------------------------------------------------------------

    def require_ready(self) -> None:
        """Cheap pre-submission checks: enabled and the runtime files present."""
        if not self.settings.indextts2.enabled:
            raise TtsSetupError(f"IndexTTS-2 is disabled; {_SETTINGS_HINT}")
        for relative in (INDEXTTS2_PYTHON, INDEXTTS2_CONFIG):
            path = self.runtime_directory / relative
            if not path.is_file():
                raise TtsSetupError(f"IndexTTS-2 runtime file is missing: {path}")
        if not WORKER_SCRIPT.is_file():
            raise TtsSetupError(f"IndexTTS-2 worker script is missing: {WORKER_SCRIPT}")

    # -- synthesis ---------------------------------------------------------------------

    def invoke(self, request: Any, job: Job, *, queue: Any,
               cancel: Callable[[], bool] | None = None) -> Any:
        """The job runner's `Adapter` protocol: an `AdapterRequest` carrying an IndexTts2Request."""
        from orchestrator.service.runner import AdapterResult

        result = self.synthesize_managed(request.payload["request"], job, queue=queue,
                                         cancel=cancel or request.payload.get("cancel_check"))
        return AdapterResult(artifact_path=result.take_path, value=result)

    def synthesize_managed(self, request: IndexTts2Request, job: Job, *, queue: Any,
                           cancel: Callable[[], bool] | None = None) -> TtsResult:
        request = IndexTts2Request.model_validate(request.model_dump(mode="python"))
        # Read before the lease check: any stop from here on (a watchdog unload while this
        # job is still checking readiness or preparing) refuses the launch.
        stops_seen = self._worker.stop_count()
        if not queue.lease._owned:
            raise ValueError("synthesize_managed requires an owned GPU lease")
        if job.shot_id != request.shot_id or job.run_id != request.run_id:
            raise ValueError("job shot_id/run_id must match the IndexTTS-2 request")
        self.require_ready()
        files = RunFiles(self.root, request)
        started = time.monotonic()
        report: dict[str, Any] = {
            "engine": "indextts2", "status": "running", "run_id": request.run_id,
            "shot_id": request.shot_id, "shot_version": request.shot_version,
            "settings": request.settings_record, "text_sha256": request.text_sha256,
            "text_bytes": len(request.text.encode("utf-8")), "deterministic": False,
            "use_fp16": self.settings.indextts2.use_fp16,
        }
        # Begun first: from here on a terminate()/unload() for this job is sticky, however
        # long the preparation below takes.
        attempt = self._worker.begin(stops_seen)
        try:
            files.prepare(request.text)
            commit, config_sha256, weights_digest = self._verify_runtime(request, job, cancel)
            identity = (
                f"indextts2 {commit} config.yaml sha256 {config_sha256} "
                f"weights sha256 {weights_digest}"
            )
            report["engine_version"] = identity
            report["runtime"] = {
                "git_commit": commit, "config_sha256": config_sha256,
                "weights_sha256": weights_digest,
                "weights_identity": f"weights sha256 {weights_digest}",
            }
            speaker_copy = self._stage_speaker(request, files, job)
            report["speaker"] = {
                "speaker_asset_id": request.speaker_asset_id, "path": request.speaker_path,
                "sha256": request.speaker_sha256, "voice_consent": request.speaker_consent,
                "voice_consent_basis": request.speaker_consent_basis,
                "copy_path": speaker_copy, "copy_sha256": request.speaker_sha256,
            }
            emotion_copy = self._stage_emotion(request, files, job)
            if emotion_copy is not None:
                binding = request.emotion_reference
                report["emotion_reference"] = {
                    "emotion_asset_id": binding.asset_id, "path": binding.path,
                    "sha256": binding.sha256, "voice_consent": binding.consent,
                    "voice_consent_basis": binding.consent_basis,
                    "reuse_scope": binding.reuse_scope, "strength": request.emotion.strength,
                    "seconds_used_at_most": 15.0,
                    "copy_path": emotion_copy, "copy_sha256": binding.sha256,
                }
            worker_result = self._run_worker(request, files, job, attempt, cancel, started,
                                             speaker_copy, queue, emotion_copy)
            facts = inspect_wav(self.root.resolve(files.temporary_take), job=job)
            files.publish_take()
            take_sha256 = sha256_file(self.root.resolve(files.take))
            report.update(
                status="completed", sha256=take_sha256, sample_rate=facts.sample_rate,
                channels=facts.channels, frames=facts.frames,
                duration_seconds=facts.duration_seconds,
                timings={"wall_seconds": time.monotonic() - started,
                         "load_seconds": worker_result["load_seconds"],
                         "generation_seconds": worker_result["generation_seconds"]},
                vram={"max_memory_allocated_bytes": worker_result["max_memory_allocated_bytes"],
                      "max_memory_reserved_bytes": worker_result["max_memory_reserved_bytes"]},
                device={"name": worker_result.get("cuda_device_name"), "torch": worker_result.get("torch")},
            )
            report_sha256 = files.write_report(report)
        except BaseException as exc:
            self._record_failure(files, report, exc, started)
            raise
        finally:
            self._cleanup_scratch(files)
            self._worker.finish(attempt)
        job.resource_metrics = {
            "indextts2_load_seconds": float(worker_result["load_seconds"]),
            "indextts2_generation_seconds": float(worker_result["generation_seconds"]),
            "cuda_max_memory_allocated_bytes": float(worker_result["max_memory_allocated_bytes"]),
            "cuda_max_memory_reserved_bytes": float(worker_result["max_memory_reserved_bytes"]),
        }
        job.progress = 1.0
        return TtsResult(
            engine="indextts2", run_id=request.run_id, tool_version=identity,
            take_path=files.take, take_sha256=take_sha256, text_path=files.text,
            text_sha256=request.text_sha256, report_path=files.report,
            report_sha256=report_sha256, log_path=files.stderr, sample_rate=facts.sample_rate,
            channels=facts.channels, duration_seconds=facts.duration_seconds,
        )

    def _verify_runtime(self, request: IndexTts2Request, job: Job,
                        cancel: Callable[[], bool] | None = None) -> tuple[str, str, str]:
        """Refuse an unpinned runtime or a changed speaker reference.

        Returns the verified (git commit, config.yaml SHA-256, weights digest).
        """
        result = _evaluate_indextts2_runtime(
            self.runtime_directory,
            verify_weight_hashes=True,
            cancel=cancel,
            job=job,
            use_cache=True,
            fail_fast=True,
        )
        if result.commit is None or result.config_sha256 is None or result.weights_digest is None:
            raise job_error(
                JobErrorKind.INTERNAL,
                "IndexTTS-2 runtime verification completed without commit, config, or weights identity",
                job,
            )
        return result.commit, result.config_sha256, result.weights_digest

    def _stage_speaker(self, request: IndexTts2Request, files: RunFiles, job: Job) -> str:
        """Re-verify the speaker Asset now, then hand the worker a private, hashed copy.

        The Asset record is reloaded, so consent withdrawn or a clip swapped since
        submission is refused. The bytes are read once, hashed, and written into the run
        directory; the worker never sees the registered file, so it cannot be substituted
        between this check and the model reading it.
        """
        try:
            asset = ProjectStore(self.root).load(Asset, request.speaker_asset_id)
        except RecordNotFound as exc:
            raise job_error(JobErrorKind.INVALID_MANIFEST,
                            f"speaker asset {request.speaker_asset_id!r} no longer exists", job, exc) from exc
        if (asset.type not in {"voice", "audio"} or asset.file_path != request.speaker_path
                or asset.checksum != request.speaker_sha256
                or asset.voice_consent != request.speaker_consent
                or asset.voice_consent_basis != request.speaker_consent_basis
                or (request.speaker_reuse_scope is not None
                    and asset.reuse_scope != request.speaker_reuse_scope)):
            raise job_error(JobErrorKind.INVALID_MANIFEST,
                            f"speaker asset {request.speaker_asset_id!r} changed (type, file, checksum "
                            "or voice consent) since the request was submitted; refusing", job)
        data = self.root.read_bytes(request.speaker_path)
        if hashlib.sha256(data).hexdigest() != request.speaker_sha256:
            raise job_error(JobErrorKind.CORRUPT_ARTIFACT,
                            f"speaker reference {request.speaker_path} no longer matches its "
                            "registered checksum", job)
        copy_rel = f"{request.run_directory}/input/speaker.wav"
        self.root.write_bytes(copy_rel, data)
        if sha256_file(self.root.resolve(copy_rel)) != request.speaker_sha256:
            raise job_error(JobErrorKind.CORRUPT_ARTIFACT,
                            "the staged speaker copy does not match the registered checksum", job)
        return copy_rel

    def _stage_emotion(self, request: IndexTts2Request, files: RunFiles, job: Job) -> str | None:
        """The emotion clip gets the speaker's treatment: re-verified now, used as a copy."""
        binding = request.emotion_reference
        if binding is None:
            return None
        try:
            asset = ProjectStore(self.root).load(Asset, binding.asset_id)
        except RecordNotFound as exc:
            raise job_error(JobErrorKind.INVALID_MANIFEST,
                            f"emotion asset {binding.asset_id!r} no longer exists", job, exc) from exc
        if (asset.type not in {"voice", "audio"} or asset.file_path != binding.path
                or asset.checksum != binding.sha256 or asset.voice_consent != binding.consent
                or asset.voice_consent_basis != binding.consent_basis
                or asset.reuse_scope != binding.reuse_scope):
            raise job_error(JobErrorKind.INVALID_MANIFEST,
                            f"emotion asset {binding.asset_id!r} changed (type, file, checksum, "
                            "voice consent or reuse scope) since the request was submitted; refusing", job)
        data = self.root.read_bytes(binding.path)
        if hashlib.sha256(data).hexdigest() != binding.sha256:
            raise job_error(JobErrorKind.CORRUPT_ARTIFACT,
                            f"emotion reference {binding.path} no longer matches its registered checksum", job)
        copy_rel = f"{request.run_directory}/input/emotion.wav"
        self.root.write_bytes(copy_rel, data)
        if sha256_file(self.root.resolve(copy_rel)) != binding.sha256:
            raise job_error(JobErrorKind.CORRUPT_ARTIFACT,
                            "the staged emotion copy does not match the registered checksum", job)
        return copy_rel

    def _run_worker(self, request: IndexTts2Request, files: RunFiles, job: Job, attempt: _Attempt,
                    cancel: Callable[[], bool] | None, started: float, speaker_rel: str,
                    queue: Any, emotion_rel: str | None = None) -> dict[str, Any]:
        cfg = self.settings.indextts2
        run = request.run_directory
        request_rel, result_rel = f"{run}/worker_request.json", f"{run}/worker_result.json"
        emotion = request.emotion
        emotion_record: dict[str, Any] = {"mode": emotion.mode}
        if isinstance(emotion, EmotionVector):
            emotion_record["emo_vector"] = emotion.as_list()
        elif isinstance(emotion, EmotionText):
            emotion_record["description"] = emotion.description
        elif isinstance(emotion, EmotionReference):
            if emotion_rel is None:
                raise job_error(JobErrorKind.INVALID_MANIFEST,
                                "emotion mode 'reference' reached the worker without a staged clip", job)
            emotion_record.update(audio_path=str(self.root.resolve(emotion_rel)),
                                  alpha=emotion.strength)
        repo_dir = self.runtime_directory
        checkpoints = repo_dir / INDEXTTS2_CHECKPOINTS
        write_json_request(self.root, request_rel, {
            "repo_dir": str(repo_dir), "model_dir": str(checkpoints),
            "cfg_path": str(repo_dir / INDEXTTS2_CONFIG),
            "use_fp16": cfg.use_fp16, "speaker_path": str(self.root.resolve(speaker_rel)),
            "text": request.text, "emotion": emotion_record,
            "output_path": str(self.root.resolve(files.temporary_take)),
            "result_path": str(self.root.resolve(result_rel)),
        })
        argv = [str(repo_dir / INDEXTTS2_PYTHON), "-B", "-I", str(WORKER_SCRIPT),
                str(self.root.resolve(request_rel))]
        environment = scrub_worker_environment(os.environ | {
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }, sensitive_names=self.settings.credentials.values())
        stdout_path, stderr_path = self.root.resolve(files.stdout), self.root.resolve(files.stderr)
        loaded_at: float | None = None
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            try:
                process = self._worker.launch(attempt, lambda: self.popen(
                    argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, shell=False,
                    cwd=repo_dir, env=environment,
                ), lambda: bool(queue.lease._owned), cancel)
            except OSError as exc:
                raise job_error(JobErrorKind.WORKER_UNREACHABLE,
                                f"IndexTTS-2 launch failed: {exc}", job, exc) from exc
            def deadline() -> tuple[float, str]:
                if loaded_at is None:
                    return (
                        started + cfg.startup_allowance_seconds,
                        f"IndexTTS-2 had not loaded its models within "
                        f"{cfg.startup_allowance_seconds:g} s "
                        "([indextts2].startup_allowance_seconds)",
                    )
                return (
                    loaded_at + cfg.execution_timeout_seconds,
                    f"IndexTTS-2 generation exceeded {cfg.execution_timeout_seconds:g} s "
                    "([indextts2].execution_timeout_seconds)",
                )

            def update_progress(now: float) -> None:
                nonlocal loaded_at
                if loaded_at is None and self._model_loaded(result_rel):
                    loaded_at = now
                    job.progress = 0.5

            returncode = wait_for_worker(
                process,
                attempt,
                cancel=cancel,
                cancellation_message="IndexTTS-2 synthesis cancelled",
                deadline=deadline,
                on_poll=update_progress,
                poll_seconds=_POLL_SECONDS,
                job=job,
            )
        if attempt.stopped:
            raise job_error(JobErrorKind.CANCELLED, "IndexTTS-2 process was stopped by the GPU lease", job)
        return self._read_outcome(returncode, result_rel, files, job)

    def _model_loaded(self, result_rel: str) -> bool:
        document = self._read_result(result_rel)
        return document is not None and "load_seconds" in document

    def _read_result(self, result_rel: str) -> dict[str, Any] | None:
        return read_json_result(self.root, result_rel)

    def _read_outcome(self, returncode: int | None, result_rel: str, files: RunFiles,
                      job: Job) -> dict[str, Any]:
        document = self._read_result(result_rel)
        if returncode != 0:
            tail = last_lines(self.root.resolve(files.stderr).read_bytes())
            code = document.get("error_code") if document else None
            kind = _WORKER_ERROR_KINDS.get(code, JobErrorKind.INTERNAL)
            raise job_error(kind, f"IndexTTS-2 worker exited with status {returncode}: {tail}", job)
        if document is None or not _RESULT_KEYS <= document.keys():
            raise job_error(JobErrorKind.CORRUPT_ARTIFACT,
                            "IndexTTS-2 worker exited cleanly but wrote no completed result", job)
        return document

    def _cleanup_scratch(self, files: RunFiles) -> None:
        run = files.directory
        for name in ("worker_request.json", "worker_result.json", "worker_result.json.tmp",
                     "input/speaker.wav", "input/emotion.wav"):
            self.root.resolve(f"{run}/{name}").unlink(missing_ok=True)
        try:
            self.root.resolve(f"{run}/input").rmdir()
        except OSError:
            pass  # absent or not empty; the files above are what matter

    def _record_failure(self, files: RunFiles, report: dict[str, Any], error: BaseException,
                        started: float) -> None:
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
            error.add_note(f"IndexTTS-2 failure report could not be written: "
                           f"{type(secondary).__name__}: {secondary}")

    def close(self) -> None:
        self._worker.close()


def _git_head(repository: Path) -> str | None:
    """The checked-out commit, read from `.git` without running git. None if unreadable."""
    git = repository / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head
        reference = head[5:]
        ref_file = git / reference
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + reference):
                return line.split(" ", 1)[0]
    except OSError:
        return None
    return None
