"""S3 item 2: setup_status reflects a GPU that cannot be seen and stays side-effect free.

Written from the S3 brief only. NVML is faked; no worker, Blender or GPU is touched.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from orchestrator.jobs.lease import MemoryReading
from orchestrator.platform import doctor, setup
from orchestrator.platform.loopback_token import TOKEN_ENV
from orchestrator.platform.settings import Settings


class NVMLError_NoPermission(Exception):  # noqa: N801 - mirrors pynvml's class name.
    pass


class _VisibleGpu:
    def __init__(self, device_index: int = 0) -> None:
        pass

    def device_memory(self) -> MemoryReading:
        return MemoryReading(used_mb=1200.0, total_mb=11940.0, free_mb=10740.0)

    def process_usage(self) -> list[Any]:
        return []


class _InvisibleGpu:
    def __init__(self, device_index: int = 0) -> None:
        raise NVMLError_NoPermission("Insufficient Permissions")


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv(TOKEN_ENV, "s3-test-token-0123456789")
    monkeypatch.setattr(doctor, "_GPU_MEMORY_CACHE", None, raising=False)
    root = tmp_path / "project"
    root.mkdir()
    return Settings(project_root=root)


@pytest.fixture
def no_other_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove per-stage noise so the overall status depends only on the checks under test."""
    monkeypatch.setattr(setup, "STAGE_REGISTRY", ())


def _status(settings: Settings, tmp_path: Path) -> dict[str, Any]:
    return setup.get_setup_status(settings, repo_root=tmp_path)


def test_a_visible_gpu_leaves_setup_ready_and_reports_a_top_level_item(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_other_stages: None,
) -> None:
    monkeypatch.setattr(doctor, "PynvmlProbe", _VisibleGpu)

    status = _status(settings, tmp_path)

    assert status["status"] == "ready"
    assert status["gpu_memory"]["status"] == "ok"


def test_a_blocked_gpu_makes_overall_status_not_ready(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_other_stages: None,
) -> None:
    monkeypatch.setattr(doctor, "PynvmlProbe", _InvisibleGpu)

    status = _status(settings, tmp_path)

    assert status["status"] != "ready"
    assert status["gpu_memory"]["status"] == "blocked"


def test_the_blocked_item_tells_the_host_how_to_fix_it(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_other_stages: None,
) -> None:
    monkeypatch.setattr(doctor, "PynvmlProbe", _InvisibleGpu)

    text = json.dumps(_status(settings, tmp_path)["gpu_memory"]).casefold()

    assert "mains power" in text
    assert "nvidia-smi" in text


def test_a_blocked_gpu_blocks_readiness_with_the_real_stage_registry_too(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "PynvmlProbe", _InvisibleGpu)

    status = _status(settings, tmp_path)

    assert status["status"] != "ready"
    assert status["gpu_memory"]["status"] == "blocked"


def test_health_and_setup_status_agree_about_the_gpu(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(doctor, "PynvmlProbe", _InvisibleGpu)

    setup_item = _status(settings, tmp_path)["gpu_memory"]
    health_item = doctor.gpu_memory_status(settings)

    assert setup_item["status"] == health_item["status"] == "blocked"


def test_the_gpu_check_starts_no_process_and_opens_no_connection(
    settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the GPU readiness check must not start a worker or call a server")

    monkeypatch.setattr(doctor, "PynvmlProbe", _InvisibleGpu)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)

    assert doctor.gpu_memory_status(settings)["status"] == "blocked"
    monkeypatch.setattr(doctor, "PynvmlProbe", _VisibleGpu)
    monkeypatch.setattr(doctor, "_GPU_MEMORY_CACHE", None, raising=False)
    assert doctor.gpu_memory_status(settings)["status"] == "ok"


def test_setup_status_with_a_blocked_gpu_writes_no_files(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_other_stages: None,
) -> None:
    monkeypatch.setattr(doctor, "PynvmlProbe", _InvisibleGpu)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    _status(settings, tmp_path)

    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
