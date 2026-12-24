"""Managed TRELLIS.2 ComfyUI adapter for project generated props."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from orchestrator.adapters.assets.gltf import GltfError, inspect_glb
from orchestrator.adapters.comfyui.profiles import (
    TRELLIS_BRIA_PIN,
    TRELLIS_CUSTOM_NODE_GIT_HEADS,
    TRELLIS_CUSTOM_NODE_LOCK_PATH,
    TRELLIS_CUSTOM_NODE_NAMES,
    TRELLIS_CONFIG_PINS,
    TRELLIS_DINO_PIN,
    TRELLIS_WEIGHT_PINS,
    is_trellis_node_runtime_file,
)
from orchestrator.adapters.comfyui.runtime import (
    COMFYUI_VERSION,
    ComfyUIProfile,
    HISTORY_POLL_BACKOFF,
    HistoryPollGuard,
    HttpTransport,
    OwnedComfyWorker,
    build_command,
)
from orchestrator.adapters.comfyui.trellis_workflow import (
    TrellisWorkflowRequest,
    build_trellis_workflow,
)
from orchestrator.domain.entities import Job
from orchestrator.jobs.queue import JobQueue
from orchestrator.jobs.runtime_ownership import record_runtime_owner, remove_contained_tree
from orchestrator.platform.containment import ContainmentError, ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings

#: Typical TRELLIS generation phase length (observed 6-13 min per mesh; ~5 min benchmark).
TYPICAL_GENERATION_SECONDS = 360.0

MAX_CUSTOM_NODE_COPY_BYTES = 200 * 1024 * 1024
RUNTIME_REMOVAL_RETRY_SECONDS = 30.0
RUNTIME_REMOVAL_RETRY_INTERVAL_SECONDS = 0.5
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _trellis_model_pin_specs() -> dict[str, Any]:
    pins: dict[str, Any] = dict(TRELLIS_WEIGHT_PINS)
    pins.update(TRELLIS_CONFIG_PINS)
    pins[TRELLIS_DINO_PIN.path] = TRELLIS_DINO_PIN
    return pins


def resolve_single_glb_output(output_dir: Path, candidate_paths: Iterable[Path]) -> Path:
    """Return the one regular, non-symlink GLB contained by ``output_dir``."""
    candidates = tuple(Path(path) for path in candidate_paths)
    if len(candidates) != 1:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"TRELLIS expected exactly one GLB output; found {len(candidates)}",
        )

    candidate = candidates[0]
    if candidate.suffix.lower() != ".glb":
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS output candidate is not a GLB")

    try:
        root = Path(output_dir).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            "TRELLIS output directory is missing or invalid",
            cause=exc,
        ) from exc

    if not candidate.is_absolute():
        candidate = root / candidate

    if candidate.is_symlink():
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            "TRELLIS GLB escaped its owned output directory",
        )

    # Reject symlinked parent directories too, even when they resolve back inside root.
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        relative = None
    if relative is not None:
        ancestor = root
        for part in relative.parts:
            ancestor = ancestor / part
            if ancestor.is_symlink():
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    "TRELLIS GLB escaped its owned output directory",
                )

    if not candidate.is_file():
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS GLB output is not a regular file")

    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            "TRELLIS GLB output is missing or unreadable",
            cause=exc,
        ) from exc
    if not _is_relative_to(resolved, root):
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            "TRELLIS GLB escaped its owned output directory",
        )
    return resolved


@dataclass(frozen=True, slots=True)
class TrellisMeshRequest:
    run_id: str
    reference_asset_id: str
    reference_path: str
    reference_sha256: str
    detail: str
    seed: int
    label: str | None = None


@dataclass(frozen=True, slots=True)
class TrellisResult:
    run_id: str
    mesh_path: str
    mesh_sha256: str
    workflow_path: str
    object_info_path: str
    metadata_path: str
    pin_manifest_path: str
    log_path: str
    tool_version: str
    invocation: str
    settings: dict[str, str | bool | int | float]
    input_paths: tuple[str, ...]
    output_paths: tuple[str, ...]
    output_hashes: dict[str, str]


@dataclass(frozen=True, slots=True)
class _NodeFile:
    source: Path
    relative: str
    sha256: str
    bytes: int


class TrellisAdapter:
    """Run one graph under the project GPU lease and always stop its private server."""

    def __init__(
        self,
        root: ProjectRoot,
        settings: Settings,
        *,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
        transport: Any | None = None,
        node_source_root: Path | None = None,
        lock_path: Path | None = None,
    ) -> None:
        self.root, self.settings = root, settings
        policy = settings.trellis
        self.node_source_root = node_source_root or policy.comfyui_root / "ComfyUI" / "custom_nodes"
        self.lock_path = lock_path or TRELLIS_CUSTOM_NODE_LOCK_PATH
        self._runtime_rel = f"runtime/trellis-{uuid.uuid4().hex}"
        self._run_lock = threading.Lock()
        self._cancel: Callable[[], bool] | None = None
        self._active_prompt: str | None = None
        self._queue: JobQueue | None = None
        self._token: str | None = None
        self._epoch = 0
        self.transport = transport if transport is not None else HttpTransport(policy.port)
        self.profile = ComfyUIProfile(
            root=policy.comfyui_root,
            python_exe=policy.python_exe,
            port=policy.port,
            extra_env={
                "OMP_NUM_THREADS": "1",
                "HF_HUB_OFFLINE": "1",
                "REMBG_HOME": str(root.resolve(f"{self._runtime_rel}/rembg")),
                "U2NET_HOME": str(root.resolve(f"{self._runtime_rel}/rembg/models/bria-rmbg")),
            },
            custom_nodes_enabled=True,
        )
        self._control = OwnedComfyWorker(
            self._command, self.transport, popen=popen, profile=self.profile,
            runtime_dir=root.resolve(self._runtime_rel),
            server_log=root.resolve(f"{self._runtime_rel}/server.log"),
            sensitive_names=settings.credentials.values(),
            runtime_process_state=self._runtime_process_state,
        )

    def _runtime_process_state(self, state: str, pid: int | None) -> None:
        record_runtime_owner(self.root, self._runtime_rel, worker_state=state, worker_pid=pid)

    @property
    def worker(self) -> OwnedComfyWorker:
        return self._control

    def invoke(self, request: TrellisMeshRequest, job: Job, *, queue: JobQueue,
               cancel: Callable[[], bool] | None = None) -> TrellisResult:
        if not self._run_lock.acquire(blocking=False):
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "TRELLIS adapter already has an active run")
        self._epoch += 1
        epoch = self._epoch
        runtime_created = False
        server_stopped = True
        try:
            if (request.run_id != job.run_id or request.run_id != job.target_id
                    or request.detail not in {"clutter", "standard", "hero"}
                    or type(request.seed) is not int or not 0 <= request.seed <= 2**31 - 1):
                raise self._error(JobErrorKind.INVALID_MANIFEST, "TRELLIS request does not match its project job", job)
            if queue.root.path != self.root.path or queue.lease.worker is not self.worker:
                raise ValueError("queue must share the TRELLIS ProjectRoot and owned worker")
            self._queue = queue
            self._cancel = cancel
            run_rel = f"props/meshes/{request.run_id}"
            self.root.make_dir(run_rel)
            for name in ("logs",):
                self.root.make_dir(f"{run_rel}/{name}")
            self._write_log(run_rel, {"event": "job_started", "job_id": job.job_id, "run_id": request.run_id})
            self._fence(job)
            pins, pin_manifest = self._verify_model_pins(job)
            node_files, node_copy_bytes, node_heads = self._verify_custom_nodes(job)
            if node_copy_bytes > MAX_CUSTOM_NODE_COPY_BYTES:
                raise self._error(
                    JobErrorKind.INVALID_MANIFEST,
                    f"approved TRELLIS custom nodes require {node_copy_bytes} bytes to stage; "
                    f"the limit is {MAX_CUSTOM_NODE_COPY_BYTES} bytes",
                    job,
                )
            self._fence(job)
            runtime_created = True
            self._prepare_runtime(node_files, pins, run_rel, job)
            self._control.activate(epoch, lambda: queue.lease, self._interrupt)
            lease_record = queue.lease._record
            token = lease_record.get("token") if isinstance(lease_record, dict) else None
            if not isinstance(token, str):
                raise self._error(JobErrorKind.CANCELLED, "no persisted GPU lease token for TRELLIS", job)
            self._token = token
            self._control.begin_callback(epoch, token, threading.current_thread())
            self._fence(job)
            identity = (tuple(sorted((name, digest) for name, digest in pins.items())),
                        tuple(sorted(node_heads.items())), request.seed, request.detail)
            stats = self._control.ensure_ready(identity, guard=lambda: self._fence(job))
            version = str(stats.get("system", {}).get("comfyui_version", ""))
            if version != COMFYUI_VERSION:
                raise self._error(JobErrorKind.WORKER_UNREACHABLE,
                                  f"unexpected TRELLIS ComfyUI version {version!r}", job)
            # ComfyUI lists an image input's choices from its input directory when
            # /object_info is served, so the reference must be in place before the fetch.
            input_name = self._copy_reference_input(request, job)
            object_info = self.transport.request("GET", "/object_info", timeout=self._remaining(job))
            self._fence(job)
            output_prefix = f"props/{request.run_id}/mesh"
            graph = build_trellis_workflow(
                TrellisWorkflowRequest(detail=request.detail, seed=request.seed),
                object_info,
                input_name=input_name,
                output_prefix=output_prefix,
            )
            workflow_bytes = json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            object_info_bytes = json.dumps(object_info, sort_keys=True, indent=2, allow_nan=False).encode()
            workflow_rel = f"{run_rel}/workflow.json"
            object_info_rel = f"{run_rel}/object-info.json"
            self.root.write_bytes(workflow_rel, workflow_bytes)
            self.root.write_bytes(object_info_rel, object_info_bytes)
            self.root.write_text(
                f"{run_rel}/pin-manifest.json",
                json.dumps(pin_manifest | {"custom_nodes": node_heads,
                                           "custom_node_copy_bytes": node_copy_bytes},
                           sort_keys=True, indent=2) + "\n",
            )
            self._write_log(run_rel, {"event": "graph_validated", "workflow_sha256": _sha256_bytes(workflow_bytes)})
            self._fence(job)
            self._control.verify_endpoint()
            submitted = self.transport.request(
                "POST", "/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex},
                timeout=self._remaining(job),
            )
            prompt_id = submitted.get("prompt_id") if isinstance(submitted, dict) else None
            if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", prompt_id):
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS ComfyUI returned an invalid prompt id", job)
            self._active_prompt = prompt_id
            job.progress = max(job.progress, 0.1)
            history = self._wait_history(prompt_id, job)
            for stale in ("phase_started_epoch", "typical_phase_sec"):
                job.resource_metrics.pop(stale, None)
            job.current_phase = "checking_mesh"
            self._fence(job)
            out_dir = self.root.resolve(f"{self._runtime_rel}/output")
            outputs = list(out_dir.rglob("*.glb"))
            try:
                source = resolve_single_glb_output(out_dir, outputs)
            except JobError as exc:
                raise self._error(exc.kind, exc.message, job) from exc
            resolved = source
            expected_output_root = out_dir / "props" / request.run_id
            if not _is_relative_to(resolved, expected_output_root.resolve(strict=True)):
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS GLB is outside the authorized output prefix", job)
            detail = {"clutter": (10_000, 512), "standard": (25_000, 1024),
                      "hero": (100_000, 2048)}[request.detail]
            face_target = detail[0]
            try:
                info = inspect_glb(source, require_mesh_texture=True, target_face_num=face_target)
            except GltfError as exc:
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT, f"TRELLIS GLB failed validation: {exc}", job) from exc
            mesh_rel = f"{run_rel}/mesh.glb"
            try:
                with source.open("rb") as stream:
                    self.root.write_stream(mesh_rel, stream)
            except OSError as exc:
                raise self._error(_os_error_kind(exc), f"could not retain TRELLIS mesh: {exc}", job) from exc
            mesh_hash = _sha256(self.root.resolve(mesh_rel))
            pins_after, _ = self._verify_model_pins(job)
            if pins_after != pins:
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                  "one or more TRELLIS pinned weights changed during generation", job)
            settings_record: dict[str, str | bool | int | float] = {
                "detail": request.detail,
                "seed": request.seed,
                "pipeline_type": "512" if request.detail == "clutter" else "1024_cascade",
                "target_face_num": face_target,
                "texture_size": detail[1],
                "dual_contouring_resolution": 512 if request.detail == "clutter" else 1024,
                "sparse_structure_steps": 12,
                "shape_steps": 12,
                "texture_steps": 12,
                "max_num_tokens": 49_152,
                "max_views": 4,
                "low_vram": True,
                "keep_models_loaded": False,
                "remove_background": True,
                "node_copy_bytes": node_copy_bytes,
                "face_count": info.face_count,
            }
            tool_version = "ComfyUI " + version + "; TRELLIS.2-4B GGUF Q8_0; " + "; ".join(
                f"{name}@{head}" for name, head in sorted(node_heads.items())
            )
            metadata = {
                "status": "completed", "run_id": request.run_id, "job_id": job.job_id,
                "reference_asset_id": request.reference_asset_id,
                "reference_sha256": request.reference_sha256,
                "prompt_id": prompt_id, "comfyui_version": version,
                "tool_version": tool_version, "detail": request.detail,
                "seed": request.seed, "settings": settings_record,
                "history": history, "mesh_sha256": mesh_hash,
                "mesh_size_bytes": info.size_bytes, "mesh_count": info.mesh_count,
                "image_count": info.image_count, "face_count": info.face_count,
                "workflow_sha256": _sha256_bytes(workflow_bytes),
                "object_info_sha256": _sha256_bytes(object_info_bytes),
                "label": request.label,
            }
            metadata_rel = f"{run_rel}/metadata.json"
            self.root.write_text(metadata_rel, json.dumps(metadata, sort_keys=True, indent=2) + "\n")
            self._write_log(run_rel, {"event": "generation_completed", "mesh_sha256": mesh_hash,
                                      "face_count": info.face_count})
            log_rel = f"{run_rel}/logs/job.jsonl"
            output_paths = (mesh_rel, workflow_rel, object_info_rel, metadata_rel,
                            f"{run_rel}/pin-manifest.json", log_rel)
            hashes = {path: _sha256(self.root.resolve(path)) for path in output_paths}
            self._active_prompt = None
            return TrellisResult(
                run_id=request.run_id, mesh_path=mesh_rel, mesh_sha256=mesh_hash,
                workflow_path=workflow_rel, object_info_path=object_info_rel,
                metadata_path=metadata_rel, pin_manifest_path=f"{run_rel}/pin-manifest.json",
                log_path=log_rel, tool_version=tool_version,
                invocation=workflow_bytes.decode("utf-8"), settings=settings_record,
                input_paths=(request.reference_path, workflow_rel, object_info_rel),
                output_paths=output_paths, output_hashes=hashes,
            )
        except JobError:
            raise
        except OSError as exc:
            raise self._error(_os_error_kind(exc), f"TRELLIS runtime failed: {exc}", job) from exc
        finally:
            self._active_prompt = None
            quiescent = False
            try:
                if getattr(
                    self._control,
                    "has_unconfirmed_process_tree",
                    self._control.child_pid is not None,
                ):
                    server_stopped = self._control.terminate(interrupt=False)
                    if not server_stopped:
                        self._control.mark_unsafe_stop()
                if runtime_created and server_stopped:
                    try:
                        self._remove_runtime()
                    except JobError:
                        raise
                    except ContainmentError as exc:
                        raise self._error(
                            JobErrorKind.INVALID_MANIFEST,
                            f"TRELLIS runtime removal failed: {exc}",
                            job,
                        ) from exc
                    except OSError as exc:
                        raise self._error(
                            _os_error_kind(exc),
                            f"TRELLIS runtime removal failed: {exc}",
                            job,
                        ) from exc
                # If shutdown was not confirmed, preserve the runtime because a writer
                # may still be using it. The failure below retains the GPU lease.
            finally:
                try:
                    quiescent = self._control.deactivate(epoch)
                finally:
                    self._queue, self._token, self._cancel = None, None, None
                    self._run_lock.release()
            if not server_stopped or not quiescent:
                raise self._error(JobErrorKind.WORKER_UNREACHABLE,
                                  "TRELLIS owned ComfyUI shutdown was not confirmed; GPU lease retained", job)

    def _command(self) -> list[str]:
        runtime = self.root.resolve(self._runtime_rel)
        return build_command(
            profile=self.profile,
            runtime_dir=runtime,
            model_config=self.root.resolve(f"{self._runtime_rel}/models.yaml"),
            gpu_device=0,
            memory_mode="normal",
        )

    def _prepare_runtime(
        self,
        node_files: Mapping[str, tuple[_NodeFile, ...]],
        pins: Mapping[str, str],
        run_rel: str,
        job: Job,
    ) -> None:
        directories = (
            "input", "output", "temp", "user", "frontend", "cache", "cache/hub",
            "cache/torch", "cache/triton", "cache/cuda", "models", "custom_nodes",
            "rembg/models/bria-rmbg",
        )
        self.root.make_dir(self._runtime_rel)
        record_runtime_owner(self.root, self._runtime_rel)
        for relative in directories:
            self.root.make_dir(f"{self._runtime_rel}/{relative}")
        self.root.write_text(f"{self._runtime_rel}/models.yaml", "{}\n")
        source_models = self.profile.root / "ComfyUI" / "models" / "Trellis2"
        model_pin_specs = _trellis_model_pin_specs()
        if set(pins) != set(model_pin_specs):
            raise self._error(
                JobErrorKind.INVALID_MANIFEST,
                "TRELLIS verified model pin set differs from the configured pins",
                job,
            )
        model_dir_rel = f"{self._runtime_rel}/models/Trellis2"
        model_dir_path = self.root.resolve(model_dir_rel)
        if model_dir_path.exists() or model_dir_path.is_symlink():
            raise self._error(
                JobErrorKind.INVALID_MANIFEST,
                "TRELLIS model directory already exists",
                job,
            )
        self.root.make_dir(model_dir_rel)
        for pin_path, pin in model_pin_specs.items():
            # _verify_model_pins read and hashed each source immediately before this
            # method. Keep that verified digest bound to the declared pin, then resolve
            # again so directory junctions are accepted and the link targets the file.
            if pins[pin_path] != pin.sha256:
                raise self._error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"verified TRELLIS model digest differs from its pin: {pin_path}",
                    job,
                )
            try:
                target = (source_models / pin_path).resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise self._error(
                    JobErrorKind.MISSING_MODEL_ARTIFACT,
                    f"pinned TRELLIS model file is missing: {pin_path}",
                    job,
                ) from exc
            if not target.is_file():
                raise self._error(
                    JobErrorKind.MISSING_MODEL_ARTIFACT,
                    f"pinned TRELLIS model target is not a regular file: {pin_path}",
                    job,
                )
            if target.stat().st_size != pin.bytes:
                raise self._error(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"pinned TRELLIS model size changed before linking: {pin_path}",
                    job,
                )
            destination_rel = f"{model_dir_rel}/{pin_path}"
            parent_relative = Path(pin_path).parent.as_posix()
            if parent_relative != ".":
                self.root.make_dir(f"{model_dir_rel}/{parent_relative}")
            destination = self.root.resolve(destination_rel)
            if destination.exists() or destination.is_symlink():
                raise self._error(
                    JobErrorKind.INVALID_MANIFEST,
                    f"TRELLIS model link destination already exists: {pin_path}",
                    job,
                )
            self.root.write_with(destination_rel, lambda path, target=target: _link_model_file(target, path))
        for node_name, files in node_files.items():
            for pinned in files:
                destination_rel = f"{self._runtime_rel}/custom_nodes/{node_name}/{pinned.relative}"
                parent_relative = Path(pinned.relative).parent.as_posix()
                if parent_relative != ".":
                    self.root.make_dir(f"{self._runtime_rel}/custom_nodes/{node_name}/{parent_relative}")
                with pinned.source.open("rb") as stream:
                    self.root.write_stream(destination_rel, stream)
                staged = self.root.resolve(destination_rel)
                if (staged.stat().st_size != pinned.bytes
                        or _sha256(staged) != pinned.sha256):
                    raise self._error(
                        JobErrorKind.INVALID_MANIFEST,
                        f"staged TRELLIS custom-node file differs from its lock: "
                        f"{node_name}/{pinned.relative}",
                        job,
                    )
        bria_source = self.settings.trellis.rembg_model_path
        bria_relative = f"{self._runtime_rel}/rembg/models/bria-rmbg/bria-rmbg.onnx"
        with bria_source.open("rb") as stream:
            self.root.write_stream(bria_relative, stream)
        if _sha256(self.root.resolve(bria_relative)) != TRELLIS_BRIA_PIN.sha256:
            raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "staged BRIA bytes do not match their pin", job)

    def _verify_model_pins(self, job: Job) -> tuple[dict[str, str], dict[str, Any]]:
        base = self.profile.root / "ComfyUI" / "models" / "Trellis2"
        expected = _trellis_model_pin_specs()
        manifest: dict[str, Any] = {}
        digests: dict[str, str] = {}
        for relative, pin in expected.items():
            path = base / relative
            self._fence(job)
            if not path.is_file():
                raise self._error(JobErrorKind.MISSING_MODEL_ARTIFACT,
                                  f"pinned TRELLIS weight is missing: {relative}", job)
            if path.stat().st_size != pin.bytes:
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                  f"pinned TRELLIS weight size mismatch: {relative}", job)
            digest = _sha256(path, checkpoint=lambda: self._fence(job))
            if digest != pin.sha256:
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                  f"pinned TRELLIS weight hash mismatch: {relative}", job)
            digests[relative] = digest
            manifest[relative] = {
                "sha256": digest, "bytes": pin.bytes, "source": pin.source,
            }
        bria = self.settings.trellis.rembg_model_path
        if not bria.is_file():
            raise self._error(JobErrorKind.MISSING_MODEL_ARTIFACT, "configured BRIA RMBG model is missing", job)
        if bria.stat().st_size != TRELLIS_BRIA_PIN.bytes:
            raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "configured BRIA RMBG size differs from its pin", job)
        bria_sha = _sha256(bria, checkpoint=lambda: self._fence(job))
        if bria_sha != TRELLIS_BRIA_PIN.sha256:
            raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "configured BRIA RMBG hash differs from its pin", job)
        manifest["BRIA RMBG"] = {
            "sha256": bria_sha, "bytes": TRELLIS_BRIA_PIN.bytes,
            "source": TRELLIS_BRIA_PIN.source,
        }
        return digests, manifest

    def _verify_custom_nodes(
        self, job: Job,
    ) -> tuple[dict[str, tuple[Path, ...]], int, dict[str, str]]:
        try:
            lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise self._error(JobErrorKind.INVALID_MANIFEST,
                              "TRELLIS custom-node lock is unavailable or malformed", job) from exc
        nodes = lock.get("nodes") if isinstance(lock, dict) else None
        if not isinstance(nodes, dict) or set(nodes) != set(TRELLIS_CUSTOM_NODE_NAMES):
            raise self._error(JobErrorKind.INVALID_MANIFEST,
                              "TRELLIS custom-node lock does not name exactly the approved nodes", job)
        verified: dict[str, tuple[_NodeFile, ...]] = {}
        heads: dict[str, str] = {}
        total_bytes = 0
        for node_name in TRELLIS_CUSTOM_NODE_NAMES:
            source_dir = self.node_source_root / node_name
            entry = nodes[node_name]
            locked_files = entry.get("files") if isinstance(entry, dict) else None
            if not source_dir.is_dir() or not isinstance(locked_files, list):
                raise self._error(JobErrorKind.INVALID_MANIFEST,
                                  f"approved TRELLIS node directory is missing or malformed: {node_name}", job)
            actual_files: list[Path] = []
            for candidate in source_dir.rglob("*"):
                if not is_trellis_node_runtime_file(candidate.relative_to(source_dir).as_posix()):
                    continue
                if candidate.is_symlink():
                    raise self._error(JobErrorKind.INVALID_MANIFEST,
                                      f"TRELLIS custom-node symlink is not pinned: {node_name}", job)
                if candidate.is_file():
                    actual_files.append(candidate)
            actual_by_relative = {
                path.relative_to(source_dir).as_posix(): path for path in actual_files
            }
            locked: dict[str, dict[str, Any]] = {}
            for item in locked_files:
                if not isinstance(item, dict):
                    raise self._error(JobErrorKind.INVALID_MANIFEST,
                                      f"TRELLIS lock entry is malformed: {node_name}", job)
                relative, digest, size = item.get("path"), item.get("sha256"), item.get("bytes")
                if (not isinstance(relative, str) or relative in locked
                        or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", relative)
                        or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                        or type(size) is not int or size < 0):
                    raise self._error(JobErrorKind.INVALID_MANIFEST,
                                      f"TRELLIS lock entry is malformed: {node_name}", job)
                locked[relative] = {"sha256": digest, "bytes": size}
            if set(actual_by_relative) != set(locked):
                raise self._error(JobErrorKind.INVALID_MANIFEST,
                                  f"TRELLIS custom-node file set differs from its lock: {node_name}", job)
            for relative, source in actual_by_relative.items():
                self._fence(job)
                locked_entry = locked[relative]
                if source.stat().st_size != locked_entry["bytes"]:
                    raise self._error(JobErrorKind.INVALID_MANIFEST,
                                      f"TRELLIS custom-node size differs from its lock: {node_name}/{relative}", job)
                if _sha256(source, checkpoint=lambda: self._fence(job)) != locked_entry["sha256"]:
                    raise self._error(JobErrorKind.INVALID_MANIFEST,
                                      f"TRELLIS custom-node hash differs from its lock: {node_name}/{relative}", job)
                total_bytes += locked_entry["bytes"]
            verified[node_name] = tuple(
                _NodeFile(actual_by_relative[key], key, locked[key]["sha256"], locked[key]["bytes"])
                for key in sorted(actual_by_relative)
            )
            head = TRELLIS_CUSTOM_NODE_GIT_HEADS.get(node_name)
            if isinstance(head, str):
                heads[node_name] = head
        return verified, total_bytes, heads

    def _copy_reference_input(self, request: TrellisMeshRequest, job: Job) -> str:
        path = self.root.resolve(request.reference_path)
        if path.is_symlink() or not path.is_file():
            raise self._error(JobErrorKind.MISSING_MODEL_ARTIFACT,
                              "registered prop reference image is missing or unsafe", job)
        if _sha256(path, checkpoint=lambda: self._fence(job)) != request.reference_sha256:
            raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                              "registered prop reference changed after submission", job)
        try:
            with Image.open(path) as image:
                image.load()
                if image.format not in {"PNG", "JPEG", "WEBP"} or image.mode not in {"RGB", "RGBA"}:
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                      "TRELLIS reference must decode as an RGB or RGBA image", job)
                if image.width > 4096 or image.height > 4096:
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                                      "TRELLIS reference exceeds 4096 pixels per side", job)
        except (OSError, ValueError) as exc:
            if isinstance(exc, JobError):
                raise
            raise self._error(JobErrorKind.CORRUPT_ARTIFACT,
                              "TRELLIS reference image cannot be decoded", job) from exc
        name = f"reference-{request.run_id}{path.suffix.lower()}"
        rel = f"{self._runtime_rel}/input/{name}"
        with path.open("rb") as stream:
            self.root.write_stream(rel, stream)
        return name

    def _wait_history(self, prompt_id: str, job: Job) -> dict[str, Any]:
        guard = HistoryPollGuard(self.transport, self._control)
        # ComfyUI's history gives no mid-run progress, so report time in this phase against
        # its typical length and let progress approach (never reach) 0.9 along that curve.
        phase_started = time.monotonic()
        job.current_phase = "generating_mesh"
        job.resource_metrics["phase_started_epoch"] = time.time()
        job.resource_metrics["typical_phase_sec"] = TYPICAL_GENERATION_SECONDS
        while True:
            self._fence(job)
            response = guard.poll(prompt_id)
            if response is None:
                self._backoff(job)
                continue
            if not isinstance(response, dict):
                raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS history response is malformed", job)
            history = response.get(prompt_id)
            if history is not None:
                if not isinstance(history, dict):
                    raise self._error(JobErrorKind.CORRUPT_ARTIFACT, "TRELLIS history entry is malformed", job)
                status = history.get("status")
                if not isinstance(status, dict) or status.get("completed") is not True or status.get("status_str") != "success":
                    raise self._error(JobErrorKind.WORKER_UNREACHABLE,
                                      "TRELLIS ComfyUI reports a failed generation", job)
                return history
            waited = time.monotonic() - phase_started
            job.progress = max(
                job.progress, 0.1 + 0.8 * (1.0 - math.exp(-waited / TYPICAL_GENERATION_SECONDS)),
            )
            time.sleep(0.5)

    def _fence(self, job: Job) -> None:
        if self._cancel is not None and self._cancel():
            if self._active_prompt:
                try:
                    self.transport.request("POST", "/interrupt", {"prompt_id": self._active_prompt}, timeout=2)
                except Exception:
                    pass
            raise self._error(JobErrorKind.CANCELLED, "TRELLIS job cancelled", job)
        if self._queue is not None and self._token is not None:
            record = self._queue.lease._record
            if not self._queue.lease._owned or not isinstance(record, dict) or record.get("token") != self._token:
                raise self._error(JobErrorKind.CANCELLED, "TRELLIS GPU lease was lost", job)

    def _backoff(self, job: Job) -> None:
        deadline = time.monotonic() + HISTORY_POLL_BACKOFF
        while time.monotonic() < deadline:
            self._fence(job)
            time.sleep(0.25)

    def _remaining(self, job: Job) -> float:
        self._fence(job)
        return 5.0

    def _interrupt(self) -> None:
        if self._active_prompt:
            try:
                self.transport.request("POST", "/interrupt", {"prompt_id": self._active_prompt}, timeout=2)
            except Exception:
                pass

    def _write_log(self, run_rel: str, record: dict[str, Any]) -> None:
        self.root.append_line(f"{run_rel}/logs/job.jsonl", json.dumps(record, sort_keys=True, separators=(",", ":")))

    def _remove_runtime(self) -> None:
        runtime = self.root.resolve(self._runtime_rel)
        if runtime.exists():
            if runtime.is_symlink() or not _is_relative_to(runtime.resolve(strict=True), self.root.path.resolve()):
                raise JobError(JobErrorKind.INVALID_MANIFEST, "TRELLIS runtime path escaped the project")
            # Windows can keep a just-exited worker's Triton launcher .pyd locked for a moment
            # (image section teardown, antivirus scan of the new DLL). Retry briefly before
            # reporting the leftover runtime; found live, where it failed a completed mesh.
            deadline = time.monotonic() + RUNTIME_REMOVAL_RETRY_SECONDS
            while True:
                try:
                    remove_contained_tree(self.root, self._runtime_rel)
                    return
                except PermissionError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(RUNTIME_REMOVAL_RETRY_INTERVAL_SECONDS)

    @staticmethod
    def _error(kind: JobErrorKind, message: str, job: Job) -> JobError:
        return JobError(kind, message, job_id=job.job_id, run_id=job.run_id)

    def close(self) -> None:
        self._control.close()


def _sha256(path: Path, *, checkpoint: Callable[[], None] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for index, block in enumerate(iter(lambda: stream.read(1024 * 1024), b"")):
            digest.update(block)
            if checkpoint is not None and index % 64 == 0:
                checkpoint()
    return digest.hexdigest()


def _link_model_file(target: Path, destination: Path) -> None:
    """Link one pinned model file without requiring Windows symlink privileges."""
    try:
        os.link(target, destination)
    except OSError as hard_link_error:
        try:
            os.symlink(target, destination)
        except OSError as symlink_error:
            raise symlink_error from hard_link_error


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _os_error_kind(error: OSError) -> JobErrorKind:
    return JobErrorKind.DISK_EXHAUSTED if error.errno == 28 else JobErrorKind.WORKER_UNREACHABLE
