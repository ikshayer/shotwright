from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator.platform import doctor, setup
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.runtime_locations import (
    LEGACY_RUNTIME_PATHS,
    default_runtimes_root,
    resolve_runtime_directory,
)
from orchestrator.platform.settings import Settings

STAGES = ("minimax_h3", "qwen_review", "indextts2")


def _set_runtime_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(root))
    else:
        monkeypatch.setenv("XDG_DATA_HOME", str(root))


@pytest.mark.parametrize("stage", STAGES)
def test_explicit_runtime_directory_is_authoritative_even_when_missing(stage: str, tmp_path: Path) -> None:
    chosen = tmp_path / "operator-choice" / stage
    assert resolve_runtime_directory(stage, chosen, repo_root=tmp_path) == chosen.resolve()


@pytest.mark.parametrize("stage", STAGES)
def test_runtime_resolution_prefers_user_root_then_legacy_then_missing_default(
    stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_runtime_root(monkeypatch, tmp_path / "user-data")
    repo = tmp_path / "clone"
    legacy = repo / LEGACY_RUNTIME_PATHS[stage]
    legacy.mkdir(parents=True)
    default = default_runtimes_root() / stage
    default.mkdir(parents=True)
    assert resolve_runtime_directory(stage, repo_root=repo) == default.resolve()
    default.rmdir()
    assert resolve_runtime_directory(stage, repo_root=repo) == legacy.resolve()
    legacy.rmdir()
    assert resolve_runtime_directory(stage, repo_root=repo) == default.resolve()


@pytest.mark.parametrize(
    ("section", "stage"),
    [("minimax_h3", "minimax_h3"), ("qwen_review", "qwen_review"), ("indextts2", "indextts2")],
)
def test_runtime_settings_require_absolute_paths(section: str, stage: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute path"):
        Settings.model_validate({section: {"runtime_dir": Path("relative") / stage}})


def test_configured_runtimes_work_without_a_spikes_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orchestrator.adapters.minimax_h3 import direct_comfy, local_h3
    from orchestrator.adapters.minimax_h3.h3_staging import _catalog, _context
    from orchestrator.adapters.minimax_h3.native import NativeBackend as H3NativeBackend
    from orchestrator.adapters.qwen.runner import NativeBackend as QwenNativeBackend
    from orchestrator.adapters.tts.indextts2 import IndexTTS2Adapter
    import orchestrator.adapters.tts.indextts2 as indextts2_module

    repo = tmp_path / "clone-without-spikes"
    repo.mkdir()
    project_path = tmp_path / "project"
    project_path.mkdir()
    project = ProjectRoot(project_path)

    external_root = tmp_path / "external"
    external_root.mkdir()
    h3_path = external_root / "h3"
    qwen_path = external_root / "qwen"
    index_path = external_root / "index-tts"
    h3_path.mkdir()
    qwen_path.mkdir()
    index_path.mkdir()
    runtime_python = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    h3_runtime = ProjectRoot(h3_path)
    h3_runtime.write_text("local_runtime/env/" + runtime_python, "fixture executable")
    h3_runtime.write_text("local_runtime/source/ComfyUI/main.py", "fixture source")
    h3_runtime.write_text(
        "local_runtime/source/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-Easy/__init__.py", "fixture node",
    )
    h3_runtime.make_dir("local_models")
    catalog_path = (
        Path(__file__).resolve().parents[2]
        / "orchestrator" / "adapters" / "minimax_h3" / "LOCAL_MODEL_CATALOG.json"
    )
    for component in json.loads(catalog_path.read_text(encoding="utf-8"))["components"]:
        model_path = h3_path / "local_models" / component["model_relative_path"]
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"fixture model placeholder")
    
    qwen_runtime = ProjectRoot(qwen_path)
    qwen_runtime.write_text("env/" + runtime_python, "fixture executable")
    qwen_runtime.make_dir("model")

    index_runtime = ProjectRoot(index_path)
    index_python = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    index_runtime.write_text(index_python, "fixture executable")
    index_runtime.write_text("checkpoints/config.yaml", "fixture config")

    settings = Settings.model_validate({
        "project_root": project.path,
        "minimax_h3": {"runtime_dir": h3_runtime.path},
        "qwen_review": {"runtime_dir": qwen_runtime.path},
        "indextts2": {
            "runtime_dir": index_runtime.path,
            "enabled": True,
            "required_vram_gb": 1.0,
            "required_ram_gb": 1.0,
            "required_disk_gb": 1.0,
        },
    })

    inspections: list[tuple[bool, Callable[[Path], str] | None]] = []

    def fake_index_inspect(
        runtime_dir: Path,
        *,
        verify_hashes: bool = False,
        hasher: Callable[[Path], str] | None = None,
    ) -> SimpleNamespace:
        assert runtime_dir == index_runtime.path
        if verify_hashes:
            assert hasher is context.hasher
        else:
            assert hasher is None
        inspections.append((verify_hashes, hasher))
        return SimpleNamespace(complete=True, issues=(), partial_present=True)

    monkeypatch.setattr(setup, "inspect_indextts2_runtime", fake_index_inspect)
    monkeypatch.setattr(indextts2_module, "inspect_indextts2_runtime", fake_index_inspect)
    context = setup.SetupContext(settings=settings, repo_root=repo, run_probes=False)

    expected = {
        "minimax_h3": h3_runtime.path,
        "qwen_review": qwen_runtime.path,
        "indextts2": index_runtime.path,
    }
    for stage in STAGES:
        spec = setup.STAGE_BY_ID[stage]
        candidate = spec.detect_fn(context)
        assert candidate is not None and Path(candidate.value) == expected[stage]
        validation = spec.validate_fn(context, candidate.value)
        assert validation.ok, validation.message
        updated = spec.apply_fn(settings, validation.normalized)
        assert getattr(updated, stage).runtime_dir == expected[stage]

    status = {row["stage"]: row for row in setup.get_setup_status(settings, repo_root=repo)["stages"]}
    assert status["minimax_h3"]["status"] == "skipped"
    assert str(h3_runtime.path) in status["minimax_h3"]["reason"]
    assert status["qwen_review"]["status"] == "ready"
    assert str(qwen_runtime.path) in status["qwen_review"]["reason"]
    assert status["indextts2"]["status"] == "ready"
    assert str(index_runtime.path) in status["indextts2"]["reason"]

    assert doctor.check_minimax_h3_runtime(settings)["runtime_dir"] == str(h3_runtime.path)
    assert doctor.check_qwen_review_runtime(settings)["runtime_dir"] == str(qwen_runtime.path)
    assert doctor.check_indextts2_runtime(settings)["runtime_dir"] == str(index_runtime.path)
    assert [verify_hashes for verify_hashes, _hasher in inspections] == [True, True, False, False]
    assert all(hasher is context.hasher for verify_hashes, hasher in inspections if verify_hashes)
    assert all(hasher is None for verify_hashes, hasher in inspections if not verify_hashes)

    h3_adapter = H3NativeBackend(project, settings, repository_root=ProjectRoot(repo))
    assert h3_adapter.inspect()["runtime_dir"] == str(h3_runtime.path)
    direct_comfy.configure(h3_runtime.path, project.path)
    direct_comfy.check_package_record({
        "path": "spikes/22_minimax_h3_workflows/direct_comfy.py",
        "bytes": 19389,
        "sha256": "4b40c2aa516f88dd3c96b7fb7e3e81ab02c7026a9ed4cdacb46965c07ca258f8",
    }, "direct_comfy.py")
    direct_comfy.check_package_record({
        "path": "spikes/22_minimax_h3_workflows/local_h3.py",
        "bytes": 82955,
        "sha256": "8783207c2ba05777538c2e8b6d55be76c39e3546b87233bd5c2427b25a8b6331",
    }, "local_h3.py")
    with pytest.raises(ValueError, match="source identity differs"):
        direct_comfy.check_package_record({
            "path": "spikes/22_minimax_h3_workflows/direct_comfy.py",
            "bytes": 19389,
            "sha256": "0" * 64,
        }, "direct_comfy.py")
    qwen_adapter = QwenNativeBackend(project, settings.qwen_review.runtime_dir)
    analyzer = qwen_adapter._module()
    assert analyzer.RUNTIME_ROOT is None
    assert qwen_adapter.root.path == project.path
    assert qwen_adapter.runtime_dir == qwen_runtime.path
    index_adapter = IndexTTS2Adapter(project, settings)
    assert index_adapter.runtime_directory == index_runtime.path
    index_adapter.require_ready()  # Checks the fixture paths; it does not start the interpreter.

    monkeypatch.setenv("CCTV_H3_RUNTIME_ROOT", str(h3_runtime.path))
    monkeypatch.setenv("CCTV_H3_RUN_REL", "local_runs/fixture")
    h3_runtime.make_dir("local_runs/fixture")
    _package_root, staged_project, run_rel = _context()
    assert staged_project.path == h3_runtime.path
    assert run_rel == "local_runs/fixture"
    assert len(_catalog()) == 4
    assert local_h3._runtime_relative_path(
        "spikes/22_minimax_h3_workflows/_work/local_models/example.safetensors"
    ) == "local_models/example.safetensors"
    assert not (repo / "spikes").exists()
