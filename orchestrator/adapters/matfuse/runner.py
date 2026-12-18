"""Supervised, offline MatFuse worker adapter."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from orchestrator.adapters.comfyui.profiles import (
    MATFUSE_CLIP_PINS,
    MATFUSE_PINS,
)
from orchestrator.adapters.worker_supervision import (
    PerJobWorkerControl,
    WorkerAttempt,
    read_json_result,
    wait_for_worker,
    write_json_request,
)
from orchestrator.domain.entities import Job
from orchestrator.jobs.queue import JobQueue
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.platform.worker_env import scrub_worker_environment

from .worker import EXIT_DISK_EXHAUSTED

_MAP_ROLES = ("diffuse", "normal", "roughness", "specular")
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True, slots=True)
class MatFuseRequest:
    material_id: str
    run_id: str
    prompt: str
    seed: int


@dataclass(frozen=True, slots=True)
class MatFuseResult:
    material_id: str
    run_id: str
    prompt: str
    seed: int
    map_paths: dict[str, str]
    map_hashes: dict[str, str]
    result_path: str
    request_path: str
    log_path: str
    timings: dict[str, float]
    vram_peak_mib: float


class MatFuseAdapter:
    """Own one subprocess per request, with one absolute deadline per invocation."""

    def __init__(
        self,
        root: ProjectRoot,
        settings: Settings,
        *,
        popen: Any = subprocess.Popen,
        worker_script: Path | None = None,
    ) -> None:
        self.root, self.settings = root, settings
        self.popen = popen
        self.worker_script = worker_script or Path(__file__).with_name("worker.py")
        self.control = PerJobWorkerControl("MatFuse")
        self._lock = threading.Lock()

    @property
    def worker(self) -> PerJobWorkerControl:
        return self.control

    def invoke(self, request: MatFuseRequest, job: Job, *, queue: JobQueue,
               cancel=None) -> MatFuseResult:
        stops_seen = self.control.stop_count()
        if not self._lock.acquire(blocking=False):
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "MatFuse adapter already has an active run")
        started = time.monotonic()
        deadline = started + self.settings.matfuse.execution_timeout_seconds
        attempt: WorkerAttempt | None = None
        process = None
        log_stream = None
        try:
            if (not _SAFE_ID.fullmatch(request.material_id) or not _SAFE_ID.fullmatch(request.run_id)
                    or request.run_id != job.run_id or request.material_id != job.target_id
                    or type(request.seed) is not int or not 0 <= request.seed <= 2**31 - 1
                    or not request.prompt.strip()):
                raise self._error(JobErrorKind.INVALID_MANIFEST, "MatFuse request does not match its project job", job)
            if queue.root.path != self.root.path or queue.lease.worker is not self.worker:
                raise ValueError("queue must share the MatFuse ProjectRoot and worker control")
            policy = self.settings.matfuse
            if policy.model_dir is None or policy.clip_dir is None:
                raise self._error(JobErrorKind.INVALID_MANIFEST,
                                  "MatFuse model_dir and clip_dir must be configured", job)
            run_rel = f"props/surface-maps/{request.material_id}/{request.run_id}"
            self.root.make_dir(f"{run_rel}/logs")
            request_rel = f"{run_rel}/request.json"
            result_rel = f"{run_rel}/result.json"
            log_rel = f"{run_rel}/logs/worker.log"
            pin_manifest = self._verify_pins(policy.model_dir, policy.clip_dir, job)
            self.root.write_text(f"{run_rel}/pin-manifest.json",
                                 json.dumps(pin_manifest, sort_keys=True, indent=2) + "\n")
            payload = {
                "prompt": request.prompt,
                "seed": request.seed,
                "steps": 50,
                "guidance": 4.0,
                "size": 256,
                "out_dir": run_rel,
                "model_dir": str(policy.model_dir),
                "clip_dir": str(policy.clip_dir),
            }
            write_json_request(self.root, request_rel, payload)
            attempt = self.control.begin(stops_seen)
            if self._cancelled(cancel):
                raise self._error(JobErrorKind.CANCELLED, "MatFuse job cancelled before worker launch", job)
            log_stream = self.root.resolve(log_rel).open("ab", buffering=0)
            argv = [str(policy.python_exe), "-B", "-I", str(self.worker_script),
                    str(self.root.resolve(request_rel))]
            environment = os.environ.copy()
            temp = self.root.resolve(run_rel)
            environment.update({
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "PIP_NO_INDEX": "1",
                "TMP": str(temp / "temp"), "TEMP": str(temp / "temp"),
                "TMPDIR": str(temp / "temp"), "XDG_CACHE_HOME": str(temp / "cache"),
                "HF_HOME": str(temp / "cache" / "hf"),
                "TORCH_HOME": str(temp / "cache" / "torch"),
                "CUDA_CACHE_PATH": str(temp / "cache" / "cuda"),
            })
            environment = scrub_worker_environment(
                environment, sensitive_names=self.settings.credentials.values(),
            )

            def spawn():
                try:
                    return self.popen(
                        argv, cwd=str(self.root.path), stdin=subprocess.DEVNULL,
                        stdout=log_stream, stderr=subprocess.STDOUT, shell=False, env=environment,
                    )
                except OSError as exc:
                    raise self._error(
                        JobErrorKind.DISK_EXHAUSTED if exc.errno == 28 else JobErrorKind.WORKER_UNREACHABLE,
                        f"MatFuse worker launch failed: {exc}", job,
                    ) from exc

            process = self.control.launch(
                attempt, spawn,
                lease_owned=lambda: queue.lease._owned,
                cancelled=lambda: self._cancelled(cancel),
            )
            returncode = wait_for_worker(
                process, attempt, cancel=lambda: self._cancelled(cancel),
                cancellation_message="MatFuse generation cancelled",
                deadline=lambda: (deadline, "MatFuse execution_timeout_seconds exceeded"),
                job=job,
            )
            if returncode != 0:
                kind = (JobErrorKind.DISK_EXHAUSTED if returncode == EXIT_DISK_EXHAUSTED
                        else JobErrorKind.WORKER_UNREACHABLE)
                raise self._error(kind,
                                  f"MatFuse worker exited with status {returncode}; see the project job log", job)
            result = read_json_result(self.root, result_rel)
            if result is None:
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "MatFuse result JSON is missing or malformed", job)
            maps = result.get("maps")
            timings = result.get("timings")
            peak = result.get("vram_peak_mib")
            if (not isinstance(maps, dict) or set(maps) != set(_MAP_ROLES)
                    or not isinstance(timings, dict)
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) or value < 0 for value in timings.values())
                    or isinstance(peak, bool) or not isinstance(peak, (int, float))
                    or not math.isfinite(peak) or peak < 0):
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "MatFuse result fields are invalid", job)
            map_paths: dict[str, str] = {}
            map_hashes: dict[str, str] = {}
            expected_dir = self.root.resolve(run_rel).resolve(strict=True)
            for role in _MAP_ROLES:
                relative = maps[role]
                if not isinstance(relative, str):
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT, f"MatFuse {role} map receipt is invalid", job)
                path = self.root.resolve(relative)
                if path.is_symlink() or not path.is_file() or not _relative(path.resolve(strict=True), expected_dir):
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                      f"MatFuse {role} map is missing or outside its run directory", job)
                digest = _sha256(path)
                try:
                    with Image.open(path) as image:
                        image.load()
                        if image.format != "PNG" or image.size != (256, 256) or image.mode != "RGB":
                            raise ValueError("map is not a 256 by 256 RGB PNG")
                except (OSError, ValueError) as exc:
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                      f"MatFuse {role} map cannot be decoded: {exc}", job) from exc
                map_paths[role], map_hashes[role] = relative, digest
            attempt.finished.set()
            job.progress = max(job.progress, 0.9)
            return MatFuseResult(
                material_id=request.material_id, run_id=request.run_id,
                prompt=request.prompt, seed=request.seed,
                map_paths=map_paths, map_hashes=map_hashes,
                result_path=result_rel, request_path=request_rel, log_path=log_rel,
                timings={key: float(value) for key, value in timings.items()},
                vram_peak_mib=float(peak),
            )
        except JobError:
            raise
        except OSError as exc:
            raise self._error(
                JobErrorKind.DISK_EXHAUSTED if exc.errno == 28 else JobErrorKind.WORKER_UNREACHABLE,
                f"MatFuse adapter I/O failed: {exc}", job,
            ) from exc
        finally:
            if process is not None and process.poll() is None:
                if not self.control.terminate():
                    if log_stream is not None:
                        log_stream.close()
                    self._lock.release()
                    raise self._error(JobErrorKind.WORKER_UNREACHABLE,
                                      "MatFuse process shutdown was not confirmed; GPU lease retained", job)
            if attempt is not None:
                attempt.finished.set()
            if log_stream is not None:
                log_stream.close()
            self._lock.release()

    def _verify_pins(self, model_dir: Path, clip_dir: Path, job: Job) -> dict[str, Any]:
        if not model_dir.is_absolute() or not clip_dir.is_absolute():
            raise self._error(JobErrorKind.INVALID_MANIFEST, "MatFuse model paths must be absolute", job)
        groups = (("matfuse", model_dir, MATFUSE_PINS), ("clip", clip_dir, MATFUSE_CLIP_PINS))
        manifest: dict[str, Any] = {}
        for group, directory, pins in groups:
            records = {}
            for relative, pin in pins.items():
                if (Path(relative).is_absolute() or ".." in Path(relative).parts
                        or "\\" in relative):
                    raise self._error(JobErrorKind.INVALID_MANIFEST, "MatFuse pin table contains an unsafe path", job)
                path = directory / relative
                if not path.is_file() or path.is_symlink():
                    raise self._error(JobErrorKind.MISSING_MODEL_ARTIFACT,
                                      f"pinned {group} file is missing or unsafe: {relative}", job)
                if path.stat().st_size != pin.bytes:
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                      f"pinned {group} file size mismatch: {relative}", job)
                digest = _sha256(path)
                if digest != pin.sha256:
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                      f"pinned {group} file hash mismatch: {relative}", job)
                records[relative] = {"sha256": digest, "bytes": pin.bytes, "source": pin.source}
            manifest[group] = records
        return manifest

    @staticmethod
    def _cancelled(cancel) -> bool:
        return bool(cancel is not None and cancel())

    @staticmethod
    def _error(kind: JobErrorKind, message: str, job: Job) -> JobError:
        return JobError(kind, message, job_id=job.job_id, run_id=job.run_id)

    def close(self) -> None:
        self.control.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False
