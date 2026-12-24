"""Queued Stable Audio generation using the owned ComfyUI runtime."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from orchestrator.adapters.audio_wav import inspect_audio_wav
from orchestrator.adapters.comfyui.profiles import STABLE_AUDIO_PINS, PinSpec
from orchestrator.adapters.worker_supervision import kill_process_tree
from orchestrator.domain.entities import GenerationRun, Job
from orchestrator.jobs.lease import WorkerControl
from orchestrator.jobs.queue import JobQueue
from orchestrator.jobs.runtime_ownership import record_runtime_owner
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.platform.worker_env import scrub_worker_environment

from .audio_workflow import (
    StableAudioRequest,
    build_audio_workflow,
    maximum_audio_seconds,
)
from .runtime import (
    COMFYUI_VERSION,
    HISTORY_POLL_BACKOFF,
    HistoryPollGuard,
    HttpTransport,
    OwnedComfyWorker,
    build_command,
)

_SAVE_NODE = "8"
_POLL_SECONDS = 0.2


@dataclass(frozen=True)
class StableAudioResult:
    wav_path: str
    wav_sha256: str
    samplerate: int
    channels: int
    duration_sec: float
    run_dir: str
    generation_run: GenerationRun

    @property
    def run_id(self) -> str:
        return self.generation_run.run_id


class StableAudioAdapter:
    def __init__(self, root: ProjectRoot, settings: Settings, *,
                 popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
                 transport=None) -> None:
        self.root, self.settings = root, settings
        self.transport = transport if transport is not None else HttpTransport(settings.binaries.comfyui_port)
        self._lock = threading.Lock()
        self._epoch = 0
        self._queue: JobQueue | None = None
        self._cancel: Callable[[], bool] | None = None
        self._active_prompt: str | None = None
        self._submitting = False
        self._blocked_tokens: set[str] = set()
        self._attempt_stop: threading.Event | None = None
        self._attempt_started = 0.0
        self._generation_started: float | None = None
        self._runtime_rel = f"runtime/comfyui-stable-audio-{uuid.uuid4().hex}"
        self._gpu = 0
        self._memory = "normal"
        self._control = OwnedComfyWorker(
            lambda: self._command(), self.transport,
            popen=popen,
            cwd=settings.binaries.comfyui_root / "ComfyUI",
            runtime_dir=root.resolve(self._runtime_rel),
            port=settings.binaries.comfyui_port,
            server_log=root.resolve(f"{self._runtime_rel}/server.log"),
            sensitive_names=settings.credentials.values(),
            runtime_process_state=self._runtime_process_state,
        )

    def _runtime_process_state(self, state: str, pid: int | None) -> None:
        record_runtime_owner(self.root, self._runtime_rel, worker_state=state, worker_pid=pid)

    @property
    def worker(self) -> WorkerControl:
        return self._control

    def _command(self) -> list[str]:
        return build_command(
            self.settings,
            runtime_dir=self.root.resolve(self._runtime_rel),
            model_config=self.root.resolve(f"{self._runtime_rel}/models.yaml"),
            gpu_device=self._gpu,
            memory_mode=self._memory,
        )

    def require_ready(self) -> None:
        policy = self.settings.stable_audio
        if not policy.enabled:
            raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT, "Stable Audio is disabled; configure [stable_audio]")
        paths = self._pin_paths()
        for pin in STABLE_AUDIO_PINS:
            path = paths[pin.role]
            if path is None or not path.is_file():
                raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT, f"Stable Audio {pin.role} pin is missing")
            if pin.bytes is not None and path.stat().st_size != pin.bytes:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Stable Audio {pin.role} pin has an unexpected size")

    def invoke(self, request: Any, job: Job, *, queue: JobQueue,
               cancel: Callable[[], bool] | None = None) -> Any:
        from orchestrator.service.runner import AdapterResult

        payload = request.payload if isinstance(request.payload, dict) else {}
        audio_request = StableAudioRequest.model_validate(payload.get("request"))
        result = self.generate_managed(audio_request, job, queue=queue,
                                       cancel=cancel or payload.get("cancel_check"))
        return AdapterResult(artifact_path=result.wav_path, value=result)

    def generate_managed(self, request: StableAudioRequest, job: Job, *, queue: JobQueue,
                         cancel: Callable[[], bool] | None = None) -> StableAudioResult:
        request = StableAudioRequest.model_validate(request.model_dump(mode="python"))
        Job.model_validate(job.model_dump(mode="python"))
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("StableAudioAdapter already has an active generation")
        self._epoch += 1
        epoch = self._epoch
        self._active_prompt = None
        self._submitting = False
        self._generation_started = None
        token: str | None = None
        try:
            if queue.root.path != self.root.path or queue.lease.worker is not self.worker or queue.settings is not self.settings:
                raise ValueError("queue must share Stable Audio ProjectRoot, settings, and worker lease")
            if (job.shot_id, job.run_id) != (request.shot_id, request.run_id):
                raise ValueError("job Shot/run IDs must match the Stable Audio request")
            if not queue.lease._owned:
                raise ValueError("generate_managed requires an owned GPU lease")
            self.require_ready()
            self._queue = queue
            self._cancel = cancel
            self._attempt_started = time.monotonic()
            self._control.activate(epoch, lambda: queue.lease, self._interrupt)
            run_rel = _run_dir(request)
            try:
                self.root.write_with(run_rel, lambda path: path.mkdir(parents=True, exist_ok=False))
            except FileExistsError:
                raise JobError(JobErrorKind.INVALID_MANIFEST, "Stable Audio run directory already exists") from None
            token = _lease_token(queue)
            self._control.begin_callback(epoch, token, threading.current_thread())
            box: list[StableAudioResult] = []
            errors: list[BaseException] = []
            done = threading.Event()
            stop = threading.Event()
            self._attempt_stop = stop
            telemetry = [queue.lease.baseline_mb, queue.lease.baseline_mb]

            def work() -> None:
                try:
                    box.append(self._run_attempt(request, job, queue, run_rel, epoch, token, stop, telemetry))
                except Exception as exc:  # noqa: BLE001 - worker errors return to the queue thread.
                    errors.append(exc)
                    error = exc if isinstance(exc, JobError) else JobError(
                        JobErrorKind.DISK_EXHAUSTED if getattr(exc, "errno", None) == 28 else JobErrorKind.INTERNAL,
                        f"Stable Audio attempt failed: {type(exc).__name__}",
                    )
                    self._write_failure(run_rel, job, error)
                finally:
                    done.set()

            thread = threading.Thread(target=work, name="stable-audio-attempt", daemon=True)
            self._control.begin_attempt(epoch, token, thread, stop)
            try:
                while not done.wait(0.05):
                    try:
                        telemetry[1] = max(telemetry[1], queue.nvml.device_memory().used_mb)
                    except Exception as exc:  # noqa: BLE001 - telemetry failure must stop the owned worker.
                        self._control.request_stop(epoch, token)
                        self._interrupt()
                        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "GPU telemetry failed during Stable Audio") from exc
                    if (stop.is_set() or (cancel is not None and cancel())):
                        self._control.request_stop(epoch, token)
                        self._interrupt()
                thread.join()
            finally:
                if thread.is_alive():
                    stop.set()
                    if not self._control.terminate(interrupt=False):
                        self._control.mark_unsafe_stop()
                        raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                                       "Stable Audio attempt could not be stopped")
                    thread.join(timeout=5)
                self._control.clear_attempt(thread)
            self._blocked_tokens.add(token)
            if errors:
                error = errors[0]
                if isinstance(error, JobError):
                    raise error
                raise JobError.from_exception(error, job_id=job.job_id, shot_id=job.shot_id,
                                              run_id=job.run_id, origin="adapter") from error
            if not box:
                raise JobError(JobErrorKind.INTERNAL, "Stable Audio attempt ended without a result")
            return box[0]
        finally:
            self._epoch += 1
            quiescent = self._control.deactivate(epoch)
            stopped = self._control.terminate(interrupt=False)
            if not stopped:
                self._control.mark_unsafe_stop()
            quiescent = quiescent or stopped
            self._queue = None
            self._cancel = None
            self._attempt_stop = None
            self._active_prompt = None
            self._submitting = False
            self._generation_started = None
            if quiescent and stopped:
                if token is not None:
                    self._blocked_tokens.discard(token)
                self._lock.release()
            elif not stopped:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "Stable Audio child did not shut down before GPU lease release")
            else:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "Stable Audio supervisor did not quiesce; GPU lease must remain held")

    def _run_attempt(self, request: StableAudioRequest, job: Job, queue: JobQueue,
                     run_rel: str, epoch: int, token: str, stop: threading.Event,
                     telemetry: list[float]) -> StableAudioResult:
        attempt_number = max(1, job.attempts)
        attempt_rel = f"{run_rel}/attempt-{attempt_number:04d}"
        self.root.make_dir(attempt_rel)
        runtime_rel = self._runtime_rel
        self.root.make_dir(runtime_rel)
        record_runtime_owner(self.root, runtime_rel)
        for relative in (
            f"{runtime_rel}/input", f"{runtime_rel}/output", f"{runtime_rel}/temp",
            f"{runtime_rel}/user", f"{runtime_rel}/frontend", f"{runtime_rel}/user/custom_nodes",
            f"{runtime_rel}/cache", f"{runtime_rel}/cache/hub", f"{runtime_rel}/cache/torch",
            f"{runtime_rel}/cache/triton", f"{runtime_rel}/cache/cuda",
        ):
            self.root.make_dir(relative)
        output_name = f"{request.shot_id}-v{request.shot_version:04d}-{request.run_id}-a{attempt_number:04d}"
        output_dir_rel = f"{runtime_rel}/output/{output_name}"
        self.root.make_dir(output_dir_rel)
        self.root.write_bytes(f"{runtime_rel}/server.log", b"")
        pins = self._verify_pins(request, job, epoch, queue, token, stop)
        manifest_rel = f"{attempt_rel}/pin-manifest.json"
        self._write_model_config(pins, manifest_rel)
        self._fence(epoch, queue, token, stop)
        identity = tuple((role, str(path.resolve(strict=True)), pin.sha256, pin.bytes)
                         for role, (pin, path) in sorted(pins.items())) + (self._gpu, self._memory)
        self._control.ensure_ready(identity,
                                   guard=lambda: self._fence(epoch, queue, token, stop))
        self._fence(epoch, queue, token, stop)
        object_info = self.transport.request("GET", "/object_info", timeout=self._remaining())
        maximum = maximum_audio_seconds(object_info)
        if request.seconds > maximum:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"seconds exceeds the live EmptyLatentAudio.seconds maximum {maximum:g}",
            )
        output_prefix = f"{output_name}/audio"
        graph = build_audio_workflow(
            request,
            object_info,
            output_prefix=output_prefix,
            checkpoint_name=pins["checkpoint"][1].name,
            text_encoder_name=pins["text_encoder"][1].name,
        )
        object_info_rel = f"{attempt_rel}/object-info.json"
        workflow_rel = f"{attempt_rel}/workflow.json"
        self.root.write_text(object_info_rel, json.dumps(object_info, sort_keys=True, indent=2) + "\n")
        graph_bytes = json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.root.write_bytes(workflow_rel, graph_bytes)

        self._fence(epoch, queue, token, stop)
        self._control.verify_endpoint()
        self._submitting = True
        try:
            submitted = self.transport.request(
                "POST", "/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex},
                timeout=self._remaining(),
            )
        except Exception as exc:
            if not self._control.terminate(interrupt=False):
                self._control.mark_unsafe_stop()
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI prompt response was lost and the owned child could not be stopped") from exc
            raise
        finally:
            self._submitting = False
        prompt_id = submitted.get("prompt_id") if isinstance(submitted, dict) else None
        if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", prompt_id):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI submission lacks a safe prompt_id")
        self._active_prompt = prompt_id
        self._generation_started = time.monotonic()
        job.progress = max(job.progress, 0.1)

        history = self._wait_history(prompt_id, epoch, queue, token, stop, job)
        self._fence(epoch, queue, token, stop)
        status = history.get("status")
        if (not isinstance(status, dict) or status.get("completed") is not True
                or status.get("status_str") != "success"):
            detail = json.dumps(status, sort_keys=True) if isinstance(status, dict) else "invalid status"
            if "out of memory" in detail.lower() or "bad allocation" in detail.lower():
                raise JobError(JobErrorKind.OUT_OF_MEMORY, "ComfyUI Stable Audio allocation failed")
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI Stable Audio history reports failure")
        flac = self._single_flac(history, output_prefix, output_name, output_dir_rel)
        self._fence(epoch, queue, token, stop)
        flac_rel = f"{runtime_rel}/output/{output_name}/{flac['filename']}"
        flac_path = self.root.resolve(flac_rel)
        if flac_path.is_symlink() or not flac_path.is_file() or flac_path.stat().st_size <= 0:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI Stable Audio FLAC is missing or unsafe")

        checkpoint = lambda: self._fence(epoch, queue, token, stop)
        self._probe_flac(flac_path, checkpoint=checkpoint)
        wav_rel = f"{attempt_rel}/audio.wav"
        wav_path = self.root.resolve(wav_rel)
        self.root.write_with(
            wav_rel,
            lambda target: self._convert_flac(flac_path, target, checkpoint=checkpoint),
        )
        wav_path = self.root.resolve(wav_rel)
        if wav_path.stat().st_size > self.settings.upload.max_audio_bytes:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Stable Audio WAV exceeds upload.max_audio_bytes")
        wav_info = inspect_audio_wav(wav_path, max_bytes=self.settings.upload.max_audio_bytes)
        if wav_info.samplerate != 44_100 or wav_info.channels != 2 or wav_info.bits != 24:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "Stable Audio WAV must be stereo 44.1 kHz pcm_s24le")
        wav_sha = _sha256(wav_path, checkpoint=lambda: self._fence(epoch, queue, token, stop))
        for _pin, path in pins.values():
            if _sha256(path, checkpoint=lambda: self._fence(epoch, queue, token, stop)) != _pin.sha256:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Stable Audio model pin changed during generation")

        stats = self.transport.request("GET", "/system_stats", timeout=self._remaining())
        version = str(stats.get("system", {}).get("comfyui_version", stats.get("comfyui_version", "")))
        if version != COMFYUI_VERSION:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI version changed during Stable Audio")
        generation_seconds = (
            max(0.0, time.monotonic() - self._generation_started)
            if self._generation_started is not None
            else 0.0
        )
        metrics = {
            "gpu_peak_used_mb": float(max(telemetry[1], queue.nvml.device_memory().used_mb)),
            "gpu_baseline_mb": float(telemetry[0]),
            "wall_seconds": float(max(0.0, time.monotonic() - self._attempt_started)),
            "generation_seconds": float(generation_seconds),
        }
        pin_records = {
            role: {"sha256": pin.sha256, "bytes": int(pin.bytes or 0)}
            for role, (pin, _path) in pins.items()
        }
        tool_version = f"{version}; " + "; ".join(
            f"{role} sha256={pin.sha256}" for role, (pin, _path) in sorted(pins.items())
        )
        settings_record = _settings_record(request, pin_records, version)
        metadata = {
            "status": "completed",
            "run_id": request.run_id,
            "shot_id": request.shot_id,
            "shot_version": request.shot_version,
            "prompt_id": prompt_id,
            "server_version": version,
            "system_stats": stats,
            "workflow_sha256": hashlib.sha256(graph_bytes).hexdigest(),
            "wav_sha256": wav_sha,
            "source_flac": flac,
            "pin_digests": pin_records,
            "resource_metrics": metrics,
        }
        metadata_rel = f"{attempt_rel}/metadata.json"
        log_rel = f"{attempt_rel}/job.jsonl"
        invocation = graph_bytes.decode("utf-8")
        output_paths = [wav_rel, workflow_rel, object_info_rel, metadata_rel]
        output_hashes = {
            path: _sha256(self.root.resolve(path), checkpoint=lambda: self._fence(epoch, queue, token, stop))
            for path in output_paths[:-1]
        }

        def publish() -> None:
            self._publication_check(epoch, queue, token, stop)
            self.root.write_text(metadata_rel, json.dumps(metadata, sort_keys=True, indent=2) + "\n")
            self._publication_check(epoch, queue, token, stop)
            self.root.append_line(log_rel, json.dumps({
                "event": "job_completed", "job_id": job.job_id,
                "shot_id": job.shot_id, "run_id": request.run_id, **metrics,
            }, sort_keys=True))
            self._publication_check(epoch, queue, token, stop)
            output_hashes[metadata_rel] = _sha256(self.root.resolve(metadata_rel))
            job.resource_metrics.update(metrics)
            job.progress = max(job.progress, 0.95)

        self._control.publish(
            epoch, token, publish,
        )
        generation = GenerationRun(
            run_id=request.run_id,
            tool="comfyui-stable-audio",
            tool_version=tool_version,
            invocation=invocation,
            seed=request.seed,
            settings=settings_record,
            input_paths=[],
            output_paths=output_paths,
            output_hashes=output_hashes,
            log_path=log_rel,
            status="completed",
            resource_metrics=metrics,
        )
        self._active_prompt = None
        job.progress = 1.0
        return StableAudioResult(
            wav_path=wav_rel,
            wav_sha256=wav_sha,
            samplerate=wav_info.samplerate,
            channels=wav_info.channels,
            duration_sec=wav_info.duration_sec,
            run_dir=run_rel,
            generation_run=generation,
        )

    def _verify_pins(self, request: StableAudioRequest, job: Job, epoch: int,
                     queue: JobQueue, token: str, stop: threading.Event) -> dict[str, tuple[PinSpec, Path]]:
        paths = self._pin_paths()
        result = {}
        for pin in STABLE_AUDIO_PINS:
            path = paths[pin.role]
            self._fence(epoch, queue, token, stop)
            if path is None or not path.is_file():
                raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT,
                               f"Stable Audio {pin.role} pin is missing")
            try:
                info = path.lstat()
            except OSError:
                raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT,
                               f"Stable Audio {pin.role} pin is missing") from None
            if path.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
                raise JobError(JobErrorKind.INVALID_MANIFEST,
                               f"Stable Audio {pin.role} pin may not be a symlink or reparse point")
            if pin.bytes is not None and info.st_size != pin.bytes:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               f"Stable Audio {pin.role} pin size does not match its recorded size")
            digest = _sha256(path, checkpoint=lambda: self._fence(epoch, queue, token, stop))
            if digest != pin.sha256:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               f"Stable Audio {pin.role} pin SHA-256 does not match")
            resolved = path.resolve(strict=True)
            try:
                canonical_matches = [
                    candidate for candidate in resolved.parent.iterdir()
                    if candidate.name.casefold() == resolved.name.casefold()
                ]
                matching_pin = canonical_matches[0].resolve(strict=True) if len(canonical_matches) == 1 else None
            except OSError:
                raise JobError(JobErrorKind.MISSING_MODEL_ARTIFACT,
                               f"Stable Audio {pin.role} pin directory is unavailable") from None
            if matching_pin != resolved:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                               f"Stable Audio {pin.role} pin name is ambiguous in its model directory")
            result[pin.role] = (pin, path)
        return result

    def _write_model_config(self, pins: dict[str, tuple[PinSpec, Path]], manifest_rel: str) -> None:
        install_configs = (
            self.settings.binaries.comfyui_root / "extra_model_paths.yaml",
            self.settings.binaries.comfyui_root / "ComfyUI" / "extra_model_paths.yaml",
        )
        if (any(path.exists() for path in install_configs)
                or self.settings.models.extra_model_paths_file is not None
                or self.settings.models.model_roots):
            raise JobError(JobErrorKind.INVALID_MANIFEST, "ambient ComfyUI model roots are forbidden")
        manifest = []
        for role, (pin, path) in sorted(pins.items()):
            resolved = path.resolve(strict=True)
            manifest.append({
                "role": role,
                "path": str(path),
                "resolved_path": str(resolved),
                "resolved_parent": str(resolved.parent),
                "sha256": pin.sha256,
                "bytes": pin.bytes,
                "source": pin.source,
                "license_id": pin.license_id,
            })
        model_config = {
            "shotwright_pinned": {
                "base_path": str(self.root.resolve(self._runtime_rel)),
                "is_default": True,
                "checkpoints": str(pins["checkpoint"][1].resolve(strict=True).parent),
                "text_encoders": str(pins["text_encoder"][1].resolve(strict=True).parent),
            }
        }
        self.root.write_text(f"{self._runtime_rel}/models.yaml",
                             json.dumps(model_config, sort_keys=True, indent=2) + "\n")
        self.root.write_text(manifest_rel, json.dumps(manifest, sort_keys=True, indent=2) + "\n")

    def _pin_paths(self) -> dict[str, Path | None]:
        policy = self.settings.stable_audio
        return {"checkpoint": policy.checkpoint_path, "text_encoder": policy.text_encoder_path}

    def _wait_history(self, prompt_id: str, epoch: int, queue: JobQueue, token: str,
                      stop: threading.Event, job: Job) -> dict:
        guard = HistoryPollGuard(self.transport, self._control)
        while True:
            self._fence(epoch, queue, token, stop)
            response = guard.poll(prompt_id)
            if response is None:
                deadline = time.monotonic() + HISTORY_POLL_BACKOFF
                while time.monotonic() < deadline:
                    self._fence(epoch, queue, token, stop)
                    time.sleep(0.25)
                continue
            if not isinstance(response, dict):
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI history response is malformed")
            history = response.get(prompt_id)
            if history is not None:
                if not isinstance(history, dict):
                    raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI history entry is malformed")
                return history
            job.progress = max(job.progress, 0.15)
            time.sleep(_POLL_SECONDS)

    def _single_flac(self, history: dict, output_prefix: str, output_name: str,
                     output_dir_rel: str) -> dict:
        outputs = history.get("outputs")
        node = outputs.get(_SAVE_NODE) if isinstance(outputs, dict) else None
        lists = [value for value in node.values() if isinstance(value, list)] if isinstance(node, dict) else []
        if len(lists) != 1 or len(lists[0]) != 1 or not isinstance(lists[0][0], dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "expected exactly one Stable Audio FLAC output")
        item = lists[0][0]
        filename, subfolder, output_type = item.get("filename"), item.get("subfolder"), item.get("type")
        expected_file_prefix = re.escape(Path(output_prefix).name)
        if (output_type != "output" or not isinstance(filename, str)
                or not re.fullmatch(rf"{expected_file_prefix}_\d{{5}}\.flac", filename, re.IGNORECASE)
                or subfolder != output_name):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "ComfyUI FLAC descriptor is outside the authorized attempt")
        expected_dir = self.root.resolve(output_dir_rel)
        try:
            source = self.root.resolve(f"{output_dir_rel}/{filename}")
        except (OSError, ValueError):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "ComfyUI FLAC path escaped its attempt output directory") from None
        if not source.is_relative_to(expected_dir):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "ComfyUI FLAC path escaped its attempt output directory")
        return item

    def _convert_flac(
        self, source: Path, output: Path, *, checkpoint: Callable[[], None] | None = None,
    ) -> None:
        command = [
            str(self.settings.binaries.ffmpeg_exe), "-nostdin", "-v", "error", "-i", str(source),
            "-map", "0:a:0", "-vn", "-c:a", "pcm_s24le", "-ar", "44100", "-ac", "2", str(output),
        ]
        try:
            returncode, _stdout = self._run_media_child(
                command,
                capture_stdout=False,
                checkpoint=checkpoint,
                env=scrub_worker_environment(
                    sensitive_names=self.settings.credentials.values(),
                ),
                failure_message="FFmpeg could not convert the Stable Audio FLAC",
            )
        except (OSError, subprocess.SubprocessError, TimeoutError):
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "FFmpeg could not convert the Stable Audio FLAC") from None
        if returncode != 0:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "Stable Audio FLAC could not be decoded by FFmpeg")

    def _probe_flac(self, source: Path, *, checkpoint: Callable[[], None] | None = None) -> None:
        ffmpeg = self.settings.binaries.ffmpeg_exe
        resolved_ffmpeg = ffmpeg.resolve(strict=True) if ffmpeg.is_file() else None
        if resolved_ffmpeg is None:
            located = shutil.which(str(ffmpeg))
            if located is None:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, "configured FFmpeg executable is unavailable")
            resolved_ffmpeg = Path(located).resolve(strict=True)
        ffprobe = resolved_ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if not ffprobe.is_file():
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ffprobe beside configured FFmpeg is unavailable")
        command = [
            str(ffprobe), "-protocol_whitelist", "file,pipe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name,sample_rate,channels", "-of", "json", str(source),
        ]
        try:
            returncode, stdout = self._run_media_child(
                command,
                capture_stdout=True,
                checkpoint=checkpoint,
                env=scrub_worker_environment(
                    sensitive_names=self.settings.credentials.values(),
                ),
                failure_message="ffprobe could not inspect the Stable Audio FLAC",
            )
        except (OSError, subprocess.SubprocessError, TimeoutError):
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "ffprobe could not inspect the Stable Audio FLAC") from None
        if returncode != 0:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Stable Audio output is not a valid FLAC")
        try:
            payload = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, TypeError, ValueError):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ffprobe returned malformed Stable Audio metadata") from None
        streams = payload.get("streams") if isinstance(payload, dict) else None
        if (not isinstance(streams, list) or len(streams) != 1 or not isinstance(streams[0], dict)
                or streams[0].get("codec_type") != "audio" or streams[0].get("codec_name") != "flac"
                or streams[0].get("sample_rate") != "44100" or streams[0].get("channels") != 2):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT,
                           "Stable Audio FLAC must contain one stereo 44.1 kHz FLAC stream")

    @staticmethod
    def _run_media_child(
        command: list[str], *, capture_stdout: bool, checkpoint: Callable[[], None] | None,
        env: dict[str, str], failure_message: str,
    ) -> tuple[int, bytes]:
        """Poll a media child so a stopped Stable Audio attempt can reap it promptly."""
        if checkpoint is not None:
            checkpoint()
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
                env=env,
            )
        except (OSError, subprocess.SubprocessError):
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, failure_message) from None

        descendants: list[Any] = []
        try:
            while True:
                try:
                    stdout, _stderr = process.communicate(timeout=_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    if checkpoint is not None:
                        checkpoint()
            if checkpoint is not None:
                checkpoint()
        except BaseException:
            # Cancellation must not release the GPU lease while FFmpeg/ffprobe is still
            # alive. Keep supervising until its entire owned process tree has exited.
            while not kill_process_tree(process, known_descendants=descendants):
                time.sleep(_POLL_SECONDS)
            try:
                process.communicate()
            except (OSError, subprocess.SubprocessError):
                pass
            raise
        return int(process.returncode or 0), stdout or b""

    def _write_failure(self, run_rel: str, job: Job, error: JobError) -> None:
        attempt_rel = f"{run_rel}/attempt-{max(1, job.attempts):04d}"
        record = error.to_log_record()
        record.update({"job_id": job.job_id, "shot_id": job.shot_id, "run_id": job.run_id})
        try:
            self.root.append_line(f"{attempt_rel}/job.jsonl", json.dumps(record, sort_keys=True))
            self.root.write_text(f"{attempt_rel}/metadata.json", json.dumps({
                "status": "failed", "error_kind": error.kind.value, "message": error.message,
            }, sort_keys=True, indent=2) + "\n")
        except OSError as exc:
            raise JobError(JobErrorKind.DISK_EXHAUSTED,
                           "Stable Audio failure diagnostics could not be persisted") from exc

    def _fence(self, epoch: int, queue: JobQueue, token: str, stop: threading.Event) -> None:
        if epoch != self._epoch or stop.is_set():
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio attempt was stopped")
        if self._cancel is not None and self._cancel():
            self._interrupt()
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio generation was cancelled")
        lease = queue.lease
        record = getattr(lease, "_record", None)
        if not lease._owned or not isinstance(record, dict) or record.get("token") != token:
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio GPU lease ownership was lost")
        lease_path = self.root.resolve("jobs/gpu_lease.json")
        if not lease_path.is_file():
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio GPU lease record is unavailable")
        try:
            persisted = json.loads(self.root.read_text("jobs/gpu_lease.json", encoding="utf-8"))
        except (OSError, ValueError):
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio GPU lease record is unavailable") from None
        if not isinstance(persisted, dict) or persisted.get("token") != token:
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio GPU lease token was replaced")
        if token in self._blocked_tokens:
            raise JobError(JobErrorKind.CANCELLED, "Stable Audio GPU lease token was stopped")

    def _publication_check(self, epoch: int, queue: JobQueue, token: str, stop: threading.Event) -> None:
        self._fence(epoch, queue, token, stop)

    def _remaining(self) -> float:
        return 5.0

    def _interrupt(self) -> None:
        if self._control.child_pid is None:
            return
        if not self._control.endpoint_verified:
            if self._submitting and not self._control.terminate(interrupt=False):
                self._control.mark_unsafe_stop()
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "unverified ComfyUI prompt submission could not be safely stopped")
            return
        try:
            self._control.verify_endpoint()
        except JobError as exc:
            if self._control.child_pid is None:
                return
            if not self._control.terminate(interrupt=False):
                self._control.mark_unsafe_stop()
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI endpoint verification failed and child stop is unconfirmed") from exc
            raise
        prompt = self._active_prompt
        if prompt is None:
            if self._submitting and not self._control.terminate(interrupt=False):
                self._control.mark_unsafe_stop()
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI submission outcome is unknown and child stop is unconfirmed")
            return
        failed = False
        try:
            self.transport.request("POST", "/interrupt", {}, timeout=1.0)
            self._control.verify_endpoint()
            self.transport.request("POST", "/queue", {"delete": [prompt]}, timeout=1.0)
        except JobError:
            failed = True
        deadline = time.monotonic() + 2.0
        while not failed and time.monotonic() < deadline:
            try:
                state = self.transport.request("GET", "/queue", timeout=0.5)
                running = state.get("queue_running", []) if isinstance(state, dict) else None
                pending = state.get("queue_pending", []) if isinstance(state, dict) else None
                if not isinstance(running, list) or not isinstance(pending, list):
                    raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI queue response is malformed")
                if all(not isinstance(row, (list, tuple)) or len(row) < 2 or row[1] != prompt
                       for row in [*running, *pending]):
                    self._active_prompt = None
                    return
            except JobError:
                failed = True
            time.sleep(0.05)
        if not self._control.terminate(interrupt=False):
            self._control.mark_unsafe_stop()
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "ComfyUI did not quiesce and the owned child could not be stopped")

    def close(self) -> None:
        self._control.close()


def _lease_token(queue: JobQueue) -> str:
    record = getattr(queue.lease, "_record", None)
    token = record.get("token") if isinstance(record, dict) else None
    if not isinstance(token, str):
        raise JobError(JobErrorKind.CANCELLED, "no persisted GPU lease token")
    return token


def _run_dir(request: StableAudioRequest) -> str:
    return f"generated/stable_audio/{request.shot_id}/v{request.shot_version:04d}/{request.run_id}"


def _settings_record(request: StableAudioRequest, pins: dict[str, dict[str, Any]],
                     version: str) -> dict[str, str | bool | int | float]:
    from orchestrator.service.stable_audio import settings_record

    return settings_record(request, pins, version)


def _sha256(path: Path, *, checkpoint: Callable[[], None] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for index, block in enumerate(iter(lambda: stream.read(4 * 1024 * 1024), b"")):
            digest.update(block)
            if checkpoint is not None and index % 4 == 0:
                checkpoint()
    return digest.hexdigest()
