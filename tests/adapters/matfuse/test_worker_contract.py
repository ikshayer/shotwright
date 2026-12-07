"""MatFuse subprocess boundary tests using an injected Popen-shaped fake only."""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from orchestrator.domain.entities import Job
from orchestrator.jobs.lease import GpuLease, MemoryReading
from orchestrator.jobs.queue import JobQueue, ProjectQuarantine
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import parse_settings
from orchestrator.store.json_store import ProjectStore


REQUEST_FIELDS = {
    "prompt", "seed", "steps", "guidance", "size", "out_dir", "model_dir", "clip_dir",
}
MAP_ROLES = {"diffuse", "normal", "roughness", "specular"}


class _Nvml:
    def device_memory(self) -> MemoryReading:
        return MemoryReading(used_mb=1200, total_mb=11940, free_mb=10740)

    def process_usage(self) -> list[object]:
        return []


class _Host:
    def free_ram_gb(self) -> float:
        return 20.0

    def free_disk_gb(self, _path: Path) -> float:
        return 100.0


class _Child:
    pid = 7373

    def __init__(self, *, hang: bool = False, returncode: int = 0) -> None:
        self.returncode: int | None = None if hang else returncode
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="fake-matfuse", timeout=timeout)
        return b"", b""

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="fake-matfuse", timeout=timeout)
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def _settings_and_dirs(tmp_path: Path, *, timeout: float = 30) -> tuple[ProjectRoot, Any, Path, Path, Path]:
    root_path = tmp_path / "project"
    root_path.mkdir(parents=True, exist_ok=True)
    root = ProjectRoot(root_path)
    python_exe = tmp_path / "matfuse-python.exe"
    python_exe.write_bytes(b"fake python executable")
    model_dir, clip_dir = tmp_path / "matfuse-model", tmp_path / "clip-model"
    model_dir.mkdir(exist_ok=True)
    clip_dir.mkdir(exist_ok=True)
    settings = parse_settings({
        "project_root": str(root.path),
        "matfuse": {
            "enabled": True,
            "python_exe": str(python_exe),
            "model_dir": str(model_dir),
            "clip_dir": str(clip_dir),
            "required_vram_gb": 3.0,
            "required_ram_gb": 4.0,
            "required_disk_gb": 0.1,
            "execution_timeout_seconds": timeout,
        },
    })
    return root, settings, python_exe, model_dir, clip_dir


def _adapter(root: ProjectRoot, settings: Any, popen: Any, monkeypatch: pytest.MonkeyPatch):
    module = importlib.import_module("orchestrator.adapters.matfuse.runner")
    from orchestrator.adapters.comfyui.profiles import ArtifactPin

    model_data = b"synthetic MatFuse pin"
    clip_data = b"synthetic CLIP pin"
    (settings.matfuse.model_dir / "fixture-model.bin").write_bytes(model_data)
    (settings.matfuse.clip_dir / "fixture-clip.bin").write_bytes(clip_data)
    monkeypatch.setattr(module, "MATFUSE_PINS", {
        "fixture-model.bin": ArtifactPin(
            path="fixture-model.bin", sha256=hashlib.sha256(model_data).hexdigest(),
            bytes=len(model_data), source="test fixture",
        ),
    })
    monkeypatch.setattr(module, "MATFUSE_CLIP_PINS", {
        "fixture-clip.bin": ArtifactPin(
            path="fixture-clip.bin", sha256=hashlib.sha256(clip_data).hexdigest(),
            bytes=len(clip_data), source="test fixture",
        ),
    })
    adapter_type = getattr(module, "MatFuseAdapter")
    adapter = adapter_type(root, settings, popen=popen)
    nvml = _Nvml()
    lease = GpuLease(root, settings, nvml=nvml, worker=adapter.worker,
                     pid_alive=lambda _pid: True, ttl_seconds=30)
    queue = JobQueue(
        root, settings, lease, ProjectStore(root), nvml=nvml, host=_Host(),
        quarantine=ProjectQuarantine(root),
    )
    return module, adapter, queue


def _request(module: Any, material_id: str, run_id: str, *, seed: int = 70707):
    request_type = getattr(module, "MatFuseRequest")
    return request_type(
        material_id=material_id,
        run_id=run_id,
        prompt="chipped enamel with fine oxidation",
        seed=seed,
    )


def _load_request_file(argv: list[str]) -> tuple[Path, dict[str, Any]]:
    for arg in argv:
        path = Path(arg)
        if not path.is_file() or path.suffix.lower() != ".json":
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(document, dict) and REQUEST_FIELDS <= set(document):
            return path, document
    raise AssertionError(f"fake MatFuse child was not given a JSON request: {argv!r}")


def _write_png(path: Path, color: tuple[int, int, int]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (256, 256), color).save(path, format="PNG")
    return path.read_bytes()


def test_worker_json_contract_offline_environment_stderr_and_four_verified_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, settings, _python, model_dir, clip_dir = _settings_and_dirs(tmp_path)
    out_dir = "props/surface-maps/material-1/run-1"
    absolute_out_dir = root.resolve(out_dir)
    calls: list[tuple[list[str], dict[str, Any], _Child]] = []
    expected_hashes: dict[str, str] = {}

    def fake_popen(argv: list[str], **kwargs: Any) -> _Child:
        request_path, request = _load_request_file(argv)
        assert set(request) == REQUEST_FIELDS
        assert request == {
            "prompt": "chipped enamel with fine oxidation",
            "seed": 70707,
            "steps": 50,
            "guidance": 4.0,
            "size": 256,
            "out_dir": out_dir,
            "model_dir": str(model_dir),
            "clip_dir": str(clip_dir),
        }
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        assert kwargs["stderr"] == subprocess.STDOUT
        stdout = kwargs["stdout"]
        assert stdout not in (None, subprocess.PIPE), "worker output must be captured to a run log"
        stdout.write(b"fake MatFuse diagnostic\n")
        stdout.flush()

        maps: dict[str, str] = {}
        for index, role in enumerate(sorted(MAP_ROLES)):
            path = absolute_out_dir / f"{role}.png"
            data = _write_png(path, (index * 30, 50, 90))
            maps[role] = f"{out_dir}/{role}.png"
            expected_hashes[role] = hashlib.sha256(data).hexdigest()
        result = {"maps": maps, "timings": {"load_seconds": 0.1, "generation_seconds": 0.2},
                  "vram_peak_mib": 4018}
        result_path = request_path.with_name("result.json")
        result_path.write_text(json.dumps(result), encoding="utf-8")
        child = _Child()
        calls.append((argv, kwargs, child))
        return child

    module, adapter, queue = _adapter(root, settings, fake_popen, monkeypatch)
    request = _request(module, "material-1", "run-1")
    job = Job(job_id="matfuse-job", type="surface_maps", target_id="material-1", run_id="run-1")

    result = queue.run(
        job, lambda active: adapter.invoke(request, active, queue=queue),
        startup_allowance_seconds=settings.resources.startup_allowance_seconds,
    )

    assert len(calls) == 1
    assert set(result.map_paths) == MAP_ROLES
    assert result.timings["generation_seconds"] == pytest.approx(0.2)
    assert result.vram_peak_mib == 4018
    for role, path_text in result.map_paths.items():
        path = root.resolve(path_text)
        with Image.open(path) as image:
            image.load()
            assert image.size == (256, 256) and image.mode == "RGB"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hashes[role]
    text_files = [
        item for item in root.path.rglob("*")
        if item.is_file() and item.suffix.lower() not in {".png", ".glb", ".onnx", ".safetensors"}
    ]
    assert any(
        "fake MatFuse diagnostic" in item.read_text(encoding="utf-8", errors="replace")
        for item in text_files
    ), (
        "child stderr was not retained in the project run log"
    )


def test_pin_mismatch_is_refused_before_child_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, settings, _python, model_dir, clip_dir = _settings_and_dirs(tmp_path)
    calls: list[object] = []

    def unexpected_popen(*_args: object, **_kwargs: object) -> _Child:
        calls.append(object())
        return _Child()

    module, adapter, queue = _adapter(root, settings, unexpected_popen, monkeypatch)
    (model_dir / "fixture-model.bin").write_bytes(b"tampered pin")
    request = _request(module, "material-1", "run-1")
    job = Job(job_id="matfuse-mismatch", type="surface_maps", target_id="material-1", run_id="run-1")

    with pytest.raises(Exception, match="pin|hash|manifest|model|clip"):
        queue.run(
            job, lambda active: adapter.invoke(request, active, queue=queue),
            startup_allowance_seconds=settings.resources.startup_allowance_seconds,
        )

    assert calls == [], "MatFuse launched before verifying both pinned model directories"


def test_stop_during_pin_verification_fences_launch_and_releases_owned_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, settings, _python, _model_dir, _clip_dir = _settings_and_dirs(tmp_path)
    calls: list[object] = []

    def unexpected_popen(*_args: object, **_kwargs: object) -> _Child:
        calls.append(object())
        return _Child()

    module, adapter, queue = _adapter(root, settings, unexpected_popen, monkeypatch)
    original_verify = adapter._verify_pins
    owned_during_verification: list[bool] = []
    owned_when_stopped: list[bool] = []

    def stop_after_verifying(model_dir: Path, clip_dir: Path, job: Job):
        owned_during_verification.append(queue.lease._owned)
        records = original_verify(model_dir, clip_dir, job)
        owned_when_stopped.append(queue.lease._owned)
        assert adapter.worker.terminate()
        return records

    adapter._verify_pins = stop_after_verifying
    request = _request(module, "material-1", "run-1")
    job = Job(job_id="matfuse-stopped-during-pins", type="surface_maps",
              target_id="material-1", run_id="run-1")

    with pytest.raises(JobError) as captured:
        queue.run(
            job, lambda active: adapter.invoke(request, active, queue=queue),
            startup_allowance_seconds=settings.resources.startup_allowance_seconds,
        )

    assert captured.value.kind is JobErrorKind.CANCELLED
    assert owned_during_verification == [True]
    assert owned_when_stopped == [True]
    assert calls == [], "a stop during pin verification must fence the later worker launch"
    assert queue.lease._owned is False, "the queue must release its lease after the fenced launch"


@pytest.mark.parametrize(
    ("exit_code", "expected_kind"),
    [
        (28, JobErrorKind.DISK_EXHAUSTED),
        (42, JobErrorKind.WORKER_UNREACHABLE),
    ],
)
def test_worker_exit_status_classifies_only_disk_exhaustion_as_disk_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    exit_code: int, expected_kind: JobErrorKind,
) -> None:
    root, settings, _python, _model_dir, _clip_dir = _settings_and_dirs(tmp_path)
    calls: list[object] = []

    def exited_popen(*_args: object, **_kwargs: object) -> _Child:
        calls.append(object())
        return _Child(returncode=exit_code)

    module, adapter, queue = _adapter(root, settings, exited_popen, monkeypatch)
    queue.attempt_limit = 1
    request = _request(module, "material-1", "run-1")
    job = Job(job_id=f"matfuse-exit-{exit_code}", type="surface_maps",
              target_id="material-1", run_id="run-1")

    with pytest.raises(JobError) as captured:
        queue.run(
            job, lambda active: adapter.invoke(request, active, queue=queue),
            startup_allowance_seconds=settings.resources.startup_allowance_seconds,
        )

    assert len(calls) == 1
    assert captured.value.kind is expected_kind
    assert queue.lease._owned is False


def test_worker_main_returns_dedicated_status_for_enospc(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = importlib.import_module("orchestrator.adapters.matfuse.worker")

    def raise_enospc(_request_path: Path) -> None:
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(worker, "run", raise_enospc)

    assert worker.main(["request.json"]) == worker.EXIT_DISK_EXHAUSTED


def test_execution_timeout_covers_worker_start_and_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, settings, _python, model_dir, clip_dir = _settings_and_dirs(tmp_path, timeout=0.05)
    child = _Child(hang=True)
    calls: list[object] = []

    def hanging_popen(*_args: object, **_kwargs: object) -> _Child:
        calls.append(object())
        return child

    module, adapter, queue = _adapter(root, settings, hanging_popen, monkeypatch)
    request = _request(module, "material-1", "run-1")
    job = Job(job_id="matfuse-timeout", type="surface_maps", target_id="material-1", run_id="run-1")

    with pytest.raises(Exception, match="deadline|timeout|exceed|budget"):
        queue.run(
            job, lambda active: adapter.invoke(request, active, queue=queue),
            startup_allowance_seconds=settings.resources.startup_allowance_seconds,
        )

    assert calls and (child.terminated or child.killed), (
        "shared worker supervision did not stop the child when its single execution timeout elapsed"
    )

