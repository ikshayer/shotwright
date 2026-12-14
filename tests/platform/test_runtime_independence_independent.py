"""Independent, specification-driven tests for setup phase 3 (runtimes independent of spikes/).

Written from the phase-3 brief, not from the implementation. Every runtime, repository tree
and settings object lives under ``tmp_path``; the per-user directory lookups are redirected
so the real %LOCALAPPDATA% / home are never touched (asserted by the ``hermetic`` fixture).
No model or runtime is ever launched.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import importlib
import importlib.resources
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.adapters.minimax_h3 import direct_comfy, local_h3, native
from orchestrator.adapters.minimax_h3.core import H3SetupError
from orchestrator.platform import doctor, runtime_locations, setup
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.runtime_locations import (
    LEGACY_RUNTIME_PATHS,
    default_runtimes_root,
    resolve_runtime_directory,
)
from orchestrator.platform.settings import Settings, load_settings
from orchestrator.platform.setup import (
    STAGE_BY_ID,
    SetupContext,
    dump_settings_toml,
    get_setup_status,
)

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "orchestrator"
_REAL_LOCALAPPDATA = os.environ.get("LOCALAPPDATA")
_REAL_HOME = Path.home()

STAGES = ("minimax_h3", "qwen_review", "indextts2")
# Literal legacy locations taken from the brief (Design section 2), deliberately not
# imported from the implementation's table.
LEGACY = {
    "minimax_h3": "spikes/22_minimax_h3_workflows/_work",
    "qwen_review": "spikes/23_joint_av_analyzer/_work",
    "indextts2": "spikes/05_voice/_work/index-tts",
}
_PY_EXE = "Scripts/python.exe" if os.name == "nt" else "bin/python"


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def hermetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Redirect every per-user lookup under tmp_path and fence off the real legacy tree."""
    home = tmp_path / "home"
    local = tmp_path / "localappdata"
    home.mkdir()
    local.mkdir()
    for key, value in {
        "LOCALAPPDATA": local, "APPDATA": local / "roaming", "XDG_DATA_HOME": local / "xdg-data",
        "XDG_CONFIG_HOME": local / "xdg-config", "HOME": home, "USERPROFILE": home,
    }.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("SHOTWRIGHT_SETTINGS", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    repo = tmp_path / "fake_repo"
    repo.mkdir()
    # Safety net: an unset resolution can never reach the real repository's spikes/.
    monkeypatch.setattr(runtime_locations, "_DEFAULT_REPO_ROOT", repo)

    runtimes_root = default_runtimes_root()
    assert runtimes_root.is_relative_to(tmp_path.resolve()), runtimes_root
    if _REAL_LOCALAPPDATA:  # pytest's tmp_path itself lives below the real Local, so compare the runtimes root
        assert not runtimes_root.is_relative_to((Path(_REAL_LOCALAPPDATA) / "Shotwright").resolve())
    assert not runtimes_root.is_relative_to((_REAL_HOME / ".local" / "share" / "shotwright").resolve())
    project = tmp_path / "project"
    project.mkdir()
    return SimpleNamespace(tmp=tmp_path, repo=repo, runtimes_root=runtimes_root, project=project)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def make_h3_runtime(root: Path) -> Path:
    for rel in (
        f"local_runtime/env/{_PY_EXE}",
        "local_runtime/source/ComfyUI/main.py",
        "local_runtime/source/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-Easy/__init__.py",
    ):
        _touch(root / rel)
    (root / "local_models").mkdir(parents=True, exist_ok=True)
    for relative in catalog_model_paths():
        _touch(root / "local_models" / relative)
    return root


def catalog_model_paths() -> list[str]:
    catalog = json.loads((PACKAGE / "adapters" / "minimax_h3" / "LOCAL_MODEL_CATALOG.json").read_text(encoding="utf-8"))
    return [component["model_relative_path"] for component in catalog["components"]]


def make_qwen_runtime(root: Path) -> Path:
    _touch(root / "env" / _PY_EXE)
    (root / "model").mkdir(parents=True, exist_ok=True)
    return root


def make_indextts2_partial(root: Path) -> Path:
    from orchestrator.adapters.tts.core import INDEXTTS2_PYTHON

    _touch(root / INDEXTTS2_PYTHON)
    return root


MAKERS: dict[str, Callable[[Path], Path]] = {
    "minimax_h3": make_h3_runtime,
    "qwen_review": make_qwen_runtime,
    "indextts2": make_indextts2_partial,
}


def settings_for(h: SimpleNamespace, **dirs: Path | None) -> Settings:
    sections = {stage: {"runtime_dir": str(d)} for stage, d in dirs.items() if d is not None}
    return Settings(project_root=h.project, **sections)


def stage_status(stage: str, settings: Settings, repo: Path):
    ctx = SetupContext(settings=settings, repo_root=repo, run_probes=False)
    return STAGE_BY_ID[stage].status_fn(settings, ctx)


def peruser(h: SimpleNamespace, stage: str) -> Path:
    return h.runtimes_root / stage


def legacy(h: SimpleNamespace, stage: str) -> Path:
    return (h.repo / LEGACY[stage]).resolve(strict=False)


# ------------------------------------------------- 1. resolution order (brief Design 2)


@pytest.mark.parametrize("stage", STAGES)
def test_explicit_runtime_dir_wins_over_peruser_and_legacy(hermetic, stage):
    explicit = hermetic.tmp / "explicit"
    explicit.mkdir()
    peruser(hermetic, stage).mkdir(parents=True)
    legacy(hermetic, stage).mkdir(parents=True)
    assert resolve_runtime_directory(stage, explicit, repo_root=hermetic.repo) == explicit.resolve()
    assert resolve_runtime_directory(stage, str(explicit), repo_root=hermetic.repo) == explicit.resolve()


@pytest.mark.parametrize("stage", STAGES)
def test_unset_prefers_existing_peruser_over_legacy(hermetic, stage):
    peruser(hermetic, stage).mkdir(parents=True)
    legacy(hermetic, stage).mkdir(parents=True)
    assert resolve_runtime_directory(stage, None, repo_root=hermetic.repo) == peruser(hermetic, stage)


@pytest.mark.parametrize("stage", STAGES)
def test_unset_falls_back_to_existing_legacy(hermetic, stage):
    legacy(hermetic, stage).mkdir(parents=True)
    assert not peruser(hermetic, stage).exists()
    assert resolve_runtime_directory(stage, None, repo_root=hermetic.repo) == legacy(hermetic, stage)


@pytest.mark.parametrize("stage", STAGES)
def test_unset_with_nothing_present_reports_peruser_path(hermetic, stage):
    resolved = resolve_runtime_directory(stage, None, repo_root=hermetic.repo)
    assert resolved == peruser(hermetic, stage)
    assert not resolved.exists()
    if os.name == "nt":
        expected = Path(os.environ["LOCALAPPDATA"]) / "Shotwright" / "runtimes" / stage
        assert resolved == expected.resolve(strict=False)


@pytest.mark.parametrize("stage", STAGES)
def test_a_file_at_the_peruser_path_is_not_an_existing_directory(hermetic, stage):
    _touch(peruser(hermetic, stage))
    legacy(hermetic, stage).mkdir(parents=True)
    assert resolve_runtime_directory(stage, None, repo_root=hermetic.repo) == legacy(hermetic, stage)


@pytest.mark.parametrize("stage", STAGES)
def test_explicit_but_missing_directory_does_not_fall_back_to_legacy(hermetic, stage):
    legacy(hermetic, stage).mkdir(parents=True)
    missing = hermetic.tmp / "nowhere" / stage
    assert resolve_runtime_directory(stage, missing, repo_root=hermetic.repo) == missing.resolve(strict=False)


def test_unknown_stage_is_rejected(hermetic):
    with pytest.raises(ValueError):
        resolve_runtime_directory("nonsense", None, repo_root=hermetic.repo)  # type: ignore[arg-type]


def test_legacy_table_matches_the_brief_exactly():
    assert dict(LEGACY_RUNTIME_PATHS) == LEGACY


@pytest.mark.parametrize("stage", STAGES)
def test_status_names_explicit_missing_dir_and_never_the_legacy_one(hermetic, stage):
    legacy_dir = MAKERS[stage](legacy(hermetic, stage))
    missing = hermetic.tmp / "operator_choice" / stage
    settings = settings_for(hermetic, **{stage: missing})
    row = stage_status(stage, settings, hermetic.repo)
    text = f"{row.reason} {row.next_step}"
    assert str(missing.resolve(strict=False)) in text
    assert str(legacy_dir) not in text
    assert "spikes" not in text
    assert row.status != "ready"


@pytest.mark.parametrize("stage", STAGES)
def test_status_for_unset_setting_reports_resolved_legacy_or_missing_peruser(hermetic, stage):
    settings = settings_for(hermetic)
    missing_row = stage_status(stage, settings, hermetic.repo)
    assert str(peruser(hermetic, stage)) in f"{missing_row.reason} {missing_row.next_step}"
    MAKERS[stage](legacy(hermetic, stage))
    found_row = stage_status(stage, settings, hermetic.repo)
    assert str(legacy(hermetic, stage)) in f"{found_row.reason} {found_row.next_step}"


def test_get_setup_status_rows_name_the_configured_directories(hermetic):
    dirs = {
        "minimax_h3": make_h3_runtime(hermetic.tmp / "h3"),
        "qwen_review": make_qwen_runtime(hermetic.tmp / "qwen"),
        "indextts2": make_indextts2_partial(hermetic.tmp / "tts"),
    }
    status = get_setup_status(settings_for(hermetic, **dirs), repo_root=hermetic.repo)
    rows = {row["stage"]: row for row in status["stages"]}
    for stage, directory in dirs.items():
        assert str(directory.resolve()) in rows[stage]["reason"], rows[stage]
        assert "spikes" not in rows[stage]["reason"]
    assert rows["qwen_review"]["status"] == "ready"


# ------------------------------------------------------- setup detection and `point`


@pytest.mark.parametrize("stage", ("minimax_h3", "qwen_review"))
@pytest.mark.parametrize("where", ("peruser", "legacy"))
def test_detection_records_the_resolved_location(hermetic, stage, where):
    directory = peruser(hermetic, stage) if where == "peruser" else legacy(hermetic, stage)
    MAKERS[stage](directory)
    settings = settings_for(hermetic)
    ctx = SetupContext(settings=settings, repo_root=hermetic.repo, run_probes=False)
    candidate = STAGE_BY_ID[stage].detect_fn(ctx)
    assert candidate is not None
    assert Path(candidate.value) == directory
    assert str(directory) in candidate.summary
    applied = STAGE_BY_ID[stage].apply_fn(settings, candidate.value)
    assert getattr(applied, stage).runtime_dir == directory


@pytest.mark.parametrize("stage", ("minimax_h3", "qwen_review"))
def test_detection_finds_nothing_when_nothing_is_there(hermetic, stage):
    ctx = SetupContext(settings=settings_for(hermetic), repo_root=hermetic.repo, run_probes=False)
    assert STAGE_BY_ID[stage].detect_fn(ctx) is None


@pytest.mark.parametrize("stage", ("minimax_h3", "qwen_review"))
def test_point_records_directory_and_status_names_it(hermetic, stage):
    chosen = MAKERS[stage](hermetic.tmp / "chosen" / stage)
    base = settings_for(hermetic)
    ctx = SetupContext(settings=base, repo_root=hermetic.repo, run_probes=False)
    validation = STAGE_BY_ID[stage].validate_fn(ctx, str(chosen))
    assert validation.ok, validation.message
    applied = STAGE_BY_ID[stage].apply_fn(base, validation.normalized)
    assert getattr(applied, stage).runtime_dir == chosen.resolve()
    assert str(chosen.resolve()) in stage_status(stage, applied, hermetic.repo).reason
    # the choice survives the settings file round trip
    text = dump_settings_toml(applied)
    assert tomllib.loads(text)[stage]["runtime_dir"] == str(chosen.resolve())
    target = hermetic.tmp / "settings.toml"
    target.write_text(text, encoding="utf-8")
    assert getattr(load_settings(target, verify_paths=False), stage).runtime_dir == chosen.resolve()


@pytest.mark.parametrize("stage", ("minimax_h3", "qwen_review"))
def test_point_rejects_an_incomplete_directory_and_names_it(hermetic, stage):
    empty = hermetic.tmp / "empty" / stage
    empty.mkdir(parents=True)
    ctx = SetupContext(settings=settings_for(hermetic), repo_root=hermetic.repo, run_probes=False)
    validation = STAGE_BY_ID[stage].validate_fn(ctx, str(empty))
    assert not validation.ok
    assert str(empty.resolve()) in validation.message


def test_indextts2_point_and_detection_use_the_chosen_directory(hermetic, monkeypatch):
    seen: list[Path] = []
    options: list[tuple[bool, Any]] = []

    def fake_inspect(runtime_dir, *, verify_hashes=False, hasher=None):  # the real keyword-only signature
        seen.append(Path(runtime_dir))
        options.append((verify_hashes, hasher))
        return SimpleNamespace(complete=True, issues=())

    monkeypatch.setattr(setup, "inspect_indextts2_runtime", fake_inspect)
    chosen = hermetic.tmp / "tts_checkout"
    chosen.mkdir()
    base = settings_for(hermetic)
    ctx = SetupContext(settings=base, repo_root=hermetic.repo, run_probes=False)
    validation = STAGE_BY_ID["indextts2"].validate_fn(ctx, str(chosen))
    assert validation.ok
    assert seen[-1] == chosen.resolve()
    assert options[-1] == (True, ctx.hasher)  # point validates pinned hashes with the context's hasher
    applied = STAGE_BY_ID["indextts2"].apply_fn(base, validation.normalized)
    assert applied.indextts2.runtime_dir == chosen.resolve()
    assert str(chosen.resolve()) in stage_status("indextts2", applied, hermetic.repo).reason
    assert seen[-1] == chosen.resolve()
    assert options[-1] == (False, None)  # status is a cheap, unhashed inspection

    legacy(hermetic, "indextts2").mkdir(parents=True)
    candidate = STAGE_BY_ID["indextts2"].detect_fn(ctx)
    assert candidate is not None and Path(candidate.value) == legacy(hermetic, "indextts2")
    assert seen[-1] == legacy(hermetic, "indextts2")
    assert options[-1] == (True, ctx.hasher)  # detection verifies hashes like point does


@pytest.mark.parametrize("stage", STAGES)
def test_runtime_dir_setting_must_be_absolute(stage):
    with pytest.raises(ValidationError, match="absolute"):
        Settings(**{stage: {"runtime_dir": "relative/runtime"}})


@pytest.mark.parametrize("stage", STAGES)
def test_runtime_dir_defaults_to_unset(stage):
    assert getattr(Settings(), stage).runtime_dir is None


# ------------------------------------------------------------------ doctor and adapters


def test_doctor_checks_use_the_configured_directories(hermetic):
    h3 = make_h3_runtime(hermetic.tmp / "h3")
    qwen = make_qwen_runtime(hermetic.tmp / "qwen")
    tts = make_indextts2_partial(hermetic.tmp / "tts")
    settings = settings_for(hermetic, minimax_h3=h3, qwen_review=qwen, indextts2=tts)
    h3_check = doctor.check_minimax_h3_runtime(settings)
    qwen_check = doctor.check_qwen_review_runtime(settings)
    tts_check = doctor.check_indextts2_runtime(settings)
    assert h3_check["runtime_dir"] == str(h3.resolve()) and h3_check["runtime_present"] is True
    assert qwen_check["runtime_dir"] == str(qwen.resolve()) and qwen_check["runtime_present"] is True
    assert tts_check["runtime_dir"] == str(tts.resolve()) and tts_check["runtime_present"] is False
    assert all("spikes" not in json.dumps(check, default=str) for check in (h3_check, qwen_check, tts_check))


def test_doctor_reports_missing_explicit_directory_not_legacy(hermetic):
    make_qwen_runtime(legacy(hermetic, "qwen_review"))
    missing = hermetic.tmp / "gone"
    check = doctor.check_qwen_review_runtime(settings_for(hermetic, qwen_review=missing))
    assert check["runtime_dir"] == str(missing.resolve(strict=False))
    assert check["runtime_present"] is False


def test_doctor_unset_uses_peruser_directory_when_present(hermetic):
    make_h3_runtime(peruser(hermetic, "minimax_h3"))
    check = doctor.check_minimax_h3_runtime(settings_for(hermetic))
    assert check["runtime_dir"] == str(peruser(hermetic, "minimax_h3"))
    assert check["runtime_present"] is True


def test_h3_inspect_and_backend_use_the_resolved_directory(hermetic):
    explicit = make_h3_runtime(hermetic.tmp / "h3")
    settings = settings_for(hermetic, minimax_h3=explicit)
    report = native.inspect_minimax_h3_runtime(settings, repo_root=hermetic.repo)
    assert report["runtime_dir"] == str(explicit.resolve())
    assert report["runtime_present"] is True
    backend = native.NativeBackend(ProjectRoot(hermetic.project), settings)
    assert backend.runtime_directory == explicit.resolve()
    assert backend.inspect()["runtime_dir"] == str(explicit.resolve())

    missing = settings_for(hermetic, minimax_h3=hermetic.tmp / "absent")
    make_h3_runtime(legacy(hermetic, "minimax_h3"))
    report = native.inspect_minimax_h3_runtime(missing, repo_root=hermetic.repo)
    assert report["runtime_dir"] == str((hermetic.tmp / "absent").resolve(strict=False))
    assert report["runtime_present"] is False


def test_h3_backend_unset_finds_legacy_location_through_repository_root(hermetic):
    legacy_dir = make_h3_runtime(legacy(hermetic, "minimax_h3"))
    backend = native.NativeBackend(
        ProjectRoot(hermetic.project), settings_for(hermetic), repository_root=ProjectRoot(hermetic.repo),
    )
    assert backend.runtime_directory == legacy_dir
    assert backend.inspect()["runtime_present"] is True


def test_indextts2_adapter_and_tts_inspect_use_the_configured_directory(hermetic):
    from orchestrator.adapters.tts.core import INDEXTTS2_PYTHON
    from orchestrator.adapters.tts.indextts2 import IndexTTS2Adapter
    from orchestrator.service.tts import inspect_tts

    tts = make_indextts2_partial(hermetic.tmp / "tts")
    settings = settings_for(hermetic, indextts2=tts)
    assert IndexTTS2Adapter(ProjectRoot(hermetic.project), settings).runtime_directory == tts.resolve()
    report = inspect_tts(settings)["indextts2"]
    assert report["runtime_dir"] == str(tts.resolve())
    assert report["runtime_present"] is True
    assert report["checkpoints_present"] is False
    assert (tts / INDEXTTS2_PYTHON).is_file()


def test_qwen_inspect_cli_reports_configured_runtime(hermetic, monkeypatch, capsys):
    from orchestrator.adapters.qwen import __main__ as qwen_main
    from orchestrator.platform import settings as settings_module

    qwen = make_qwen_runtime(hermetic.tmp / "qwen")
    settings = settings_for(hermetic, qwen_review=qwen)
    monkeypatch.setattr(
        settings_module, "resolve_settings",
        lambda *_a, **_k: settings_module.ResolvedSettings(settings=settings, path=None, source="flag"),
    )
    assert qwen_main.main(["inspect"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["runtime_dir"] == str(qwen.resolve())
    assert report["isolated_python_exists"] is True and report["model_directory_exists"] is True
    assert report["analyzer_exists"] is True
    assert Path(report["analyzer"]).resolve().is_relative_to(PACKAGE)


# ------------------------------------------------------------ Qwen runtime check (Design 5)


def test_qwen_native_backend_outside_configured_runtime_is_refused(hermetic):
    from orchestrator.adapters.qwen.runner import NativeBackend, QwenAdapter, QwenSetupError

    configured = make_qwen_runtime(hermetic.tmp / "configured")
    other = make_qwen_runtime(hermetic.tmp / "other")
    root = ProjectRoot(hermetic.project)
    settings = settings_for(hermetic, qwen_review=configured)
    with pytest.raises(QwenSetupError):
        QwenAdapter(root, backend=NativeBackend(root, other), settings=settings)
    # a runtime located inside the repository (the old accepted root) is no longer special
    with pytest.raises(QwenSetupError):
        QwenAdapter(root, backend=NativeBackend(root, REPO), settings=settings)


def test_qwen_native_backend_matching_configured_runtime_is_accepted(hermetic):
    from orchestrator.adapters.qwen.runner import NativeBackend, QwenAdapter

    configured = make_qwen_runtime(hermetic.tmp / "configured")
    root = ProjectRoot(hermetic.project)
    settings = settings_for(hermetic, qwen_review=configured)
    adapter = QwenAdapter(root, backend=NativeBackend(root, configured), settings=settings)
    assert adapter.runtime_dir == configured.resolve() and adapter.native is True
    default = QwenAdapter(root, settings=settings)
    assert default.backend.runtime_dir == configured.resolve()
    assert default.backend.analyzer_path.resolve().is_relative_to(PACKAGE)


def test_qwen_runner_no_longer_claims_repository_root_restriction():
    text = (PACKAGE / "adapters" / "qwen" / "runner.py").read_text(encoding="utf-8")
    assert "restricted to repository root" not in text


def test_qwen_analyzer_does_not_reference_spike_22():
    text = (PACKAGE / "adapters" / "qwen" / "analyze.py").read_text(encoding="utf-8")
    assert "22_minimax" not in text
    assert "spikes" not in text.lower()


# -------------------------------------------- direct_comfy output location (Design 4)


def test_direct_comfy_session_output_is_under_the_project_not_spikes(hermetic, monkeypatch):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    for module, names in ((direct_comfy, ("PROJECT", "RUNTIME_DIRECTORY")),
                          (local_h3, ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    direct_comfy.configure(runtime, hermetic.project)
    assert direct_comfy.RUNTIME_DIRECTORY == runtime.resolve()
    assert direct_comfy.PROJECT.path == hermetic.project.resolve()
    session_base = direct_comfy.PROJECT.resolve(direct_comfy.BASE)
    assert direct_comfy.BASE == "_work/direct_comfy"
    assert session_base == hermetic.project.resolve() / "_work" / "direct_comfy"
    assert "spikes" not in session_base.parts
    # the module-level default (before configure) is not inside spikes/ either
    assert "spikes" not in Path(direct_comfy.__file__).resolve().parts
    direct_comfy.PROJECT.make_dir(direct_comfy.BASE + "/20990101T000000Z_deadbeef")
    assert (session_base / "20990101T000000Z_deadbeef").is_dir()
    assert direct_comfy.session_path(direct_comfy.BASE + "/20990101T000000Z_deadbeef").endswith("deadbeef")


def test_native_h3_source_has_no_spike_path_and_keeps_project_scoped_sessions():
    text = (PACKAGE / "adapters" / "minimax_h3" / "native.py").read_text(encoding="utf-8")
    assert "spikes" not in text
    assert '"_work/direct_comfy"' in text


_DC_PATH = r"X:\anywhere\spikes\22_minimax_h3_workflows\direct_comfy.py"
_DC_HEAD = {"bytes": 19389, "sha256": "4b40c2aa516f88dd3c96b7fb7e3e81ab02c7026a9ed4cdacb46965c07ca258f8"}
_H3_HEAD = {"bytes": 87034, "sha256": "0ee803b5bc16e133222bc73eecbc16a2179f214af58cd7fe4704f90d230cffb4"}


def test_direct_comfy_serve_accepts_current_and_historical_identities_only(hermetic, monkeypatch):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    for module, names in ((direct_comfy, ("PROJECT", "RUNTIME_DIRECTORY")),
                          (local_h3, ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    direct_comfy.configure(runtime, hermetic.project)
    current = local_h3.package_identity("direct_comfy.py")
    direct_comfy.check_package_record(current, "direct_comfy.py")
    # Historical snapshot that was committed under spikes/ at HEAD~ (verified against git).
    direct_comfy.check_package_record({"path": _DC_PATH, **_DC_HEAD}, "direct_comfy.py")
    direct_comfy.check_package_record(
        {"path": _DC_PATH.replace("direct_comfy", "local_h3"), **_H3_HEAD}, "local_h3.py",
    )
    with pytest.raises(ValueError):
        direct_comfy.check_package_record({"path": _DC_PATH, "bytes": 19389, "sha256": "0" * 64}, "direct_comfy.py")
    with pytest.raises(ValueError):
        direct_comfy.check_package_record({"path": _DC_PATH, "bytes": 1, "sha256": _DC_HEAD["sha256"]}, "direct_comfy.py")
    # an allowlisted identity must not vouch for a different script name
    with pytest.raises(ValueError):
        direct_comfy.check_package_record({"path": _DC_PATH, **_DC_HEAD}, "local_h3.py")


# ------------------------------------------------ one table / no other spikes/ mentions


def _python_sources() -> list[Path]:
    return [p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts]


def test_spike_paths_appear_only_in_the_legacy_table_and_dependencies_history_prose():
    hits: dict[str, list[int]] = {}
    for path in _python_sources():
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if re.search(r"spikes[/\\]|['\"]spikes['\"]|\bspikes\b", line):
                hits.setdefault(path.relative_to(PACKAGE).as_posix(), []).append(number)
    assert set(hits) == {"platform/runtime_locations.py", "service/dependencies.py"}, hits
    assert len(hits["service/dependencies.py"]) == 1
    prose = (PACKAGE / "service" / "dependencies.py").read_text(encoding="utf-8").splitlines()[
        hits["service/dependencies.py"][0] - 1]
    assert "Measured" in prose and "spike" in prose  # provenance history text, not a lookup


def test_runtime_locations_spike_strings_are_all_inside_the_one_table():
    source = (PACKAGE / "platform" / "runtime_locations.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    table = next(
        node for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and "LEGACY_RUNTIME_PATHS" in ast.dump(node.targets[0] if isinstance(node, ast.Assign) else node.target)
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "spikes" in node.value:
            assert table.lineno <= node.lineno <= table.end_lineno, node.value


def test_no_other_python_source_names_a_spike_directory():
    pattern = re.compile(r"22_minimax_h3_workflows|23_joint_av_analyzer|05_voice|01_postprofile_determinism|30_at18")
    offenders = {}
    for path in _python_sources():
        found = pattern.findall(path.read_text(encoding="utf-8-sig"))
        if found:
            offenders[path.relative_to(PACKAGE).as_posix()] = found
    assert set(offenders) <= {"platform/runtime_locations.py", "service/dependencies.py"}, offenders


# ------------------------------------------------------- relocated files and package data

RELOCATED = (
    "adapters/minimax_h3/local_h3.py",
    "adapters/minimax_h3/direct_comfy.py",
    "adapters/minimax_h3/h3_staging/__init__.py",
    "adapters/minimax_h3/LOCAL_MODEL_CATALOG.json",
    "adapters/minimax_h3/LOCAL_MODEL_DOCUMENTATION.json",
    "adapters/qwen/analyze.py",
    "service/data/post_profile.json",
    "service/data/results_dvr-2005.json",
)


@pytest.mark.parametrize("relative", RELOCATED)
def test_relocated_file_exists_in_the_package(relative):
    assert (PACKAGE / relative).is_file()


def test_relocated_data_is_loadable_through_importlib_resources():
    h3 = importlib.resources.files("orchestrator.adapters.minimax_h3")
    for name in ("LOCAL_MODEL_CATALOG.json", "LOCAL_MODEL_DOCUMENTATION.json"):
        assert isinstance(json.loads(h3.joinpath(name).read_bytes()), dict)
    service = importlib.resources.files("orchestrator.service").joinpath("data")
    assert json.loads(service.joinpath("post_profile.json").read_bytes())["profile_id"] == "dvr-2005"
    assert isinstance(json.loads(service.joinpath("results_dvr-2005.json").read_bytes()), dict)


def test_relocated_modules_import_through_the_package():
    for name in ("local_h3", "direct_comfy", "h3_staging"):
        module = importlib.import_module(f"orchestrator.adapters.minimax_h3.{name}")
        assert Path(module.__file__).resolve().is_relative_to(PACKAGE)


def test_pyproject_parses_without_bom_and_declares_package_data():
    raw = (REPO / "pyproject.toml").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    config = tomllib.loads(raw.decode("utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]
    for package, relative in (
        ("orchestrator.adapters.minimax_h3", "LOCAL_MODEL_CATALOG.json"),
        ("orchestrator.adapters.minimax_h3", "LOCAL_MODEL_DOCUMENTATION.json"),
        ("orchestrator.service", "data/post_profile.json"),
        ("orchestrator.service", "data/results_dvr-2005.json"),
    ):
        patterns = package_data.get(package, [])
        assert any(fnmatch.fnmatch(relative, pattern) for pattern in patterns), (package, relative, patterns)
        assert (REPO / package.replace(".", "/") / relative).is_file()


def test_every_relocated_python_module_belongs_to_a_discoverable_package():
    setuptools = pytest.importorskip("setuptools")
    packages = set(setuptools.find_packages(where=str(REPO), include=["orchestrator*"]))
    for relative in RELOCATED:
        if not relative.endswith(".py"):
            continue
        directory = (PACKAGE / relative).parent
        if directory.name == "h3_staging":
            package = "orchestrator.adapters.minimax_h3.h3_staging"
        else:
            package = "orchestrator." + directory.relative_to(PACKAGE).as_posix().replace("/", ".")
        assert package in packages, package


# -------------------------------------------------------------------- pinned bytes


_PINNED_CATALOG = "d44bbcebfdf2635f9a9ca9c1e37e7788fac57bb9fde021a9d1132ab08649b6e5"
_PINNED_DOCS = "9712c30a721268abc77ad1eac92e266a23737f5555c3ebdc04e0775282ebb5a1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_packaged_h3_catalogs_hash_to_the_pins_in_native():
    h3 = PACKAGE / "adapters" / "minimax_h3"
    assert native._CATALOG_SHA256 == _PINNED_CATALOG
    assert native._DOC_CATALOG_SHA256 == _PINNED_DOCS
    assert _sha(h3 / "LOCAL_MODEL_CATALOG.json") == native._CATALOG_SHA256
    assert _sha(h3 / "LOCAL_MODEL_DOCUMENTATION.json") == native._DOC_CATALOG_SHA256


_SPIKE_COMMIT = "5d4ba3b"


def _spike_blob(path: str) -> bytes | None:
    try:
        result = subprocess.run(["git", "show", f"{_SPIKE_COMMIT}:{path}"], cwd=REPO, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


@pytest.mark.parametrize("old,new,autocrlf", (
    ("spikes/22_minimax_h3_workflows/LOCAL_MODEL_CATALOG.json", "adapters/minimax_h3/LOCAL_MODEL_CATALOG.json", False),
    ("spikes/22_minimax_h3_workflows/LOCAL_MODEL_DOCUMENTATION.json", "adapters/minimax_h3/LOCAL_MODEL_DOCUMENTATION.json", False),
    ("spikes/01_postprofile_determinism/post_profile.json", "service/data/post_profile.json", True),
    ("spikes/01_postprofile_determinism/results_dvr-2005.json", "service/data/results_dvr-2005.json", True),
))
def test_moved_json_content_is_unchanged_from_the_committed_spike_blob(old, new, autocrlf):
    blob = _spike_blob(old)
    if blob is None:
        pytest.skip(f"commit {_SPIKE_COMMIT} is not available (shallow clone?)")
    now = (PACKAGE / new).read_bytes()
    if autocrlf:  # DVR JSONs are subject to autocrlf; the pinned H3 catalogs are byte-exact
        now, blob = now.replace(b"\r\n", b"\n"), blob.replace(b"\r\n", b"\n")
    assert now == blob


def test_dvr_2005_profile_builds_and_provenance_hashes_are_the_packaged_files():
    from orchestrator.service.dependencies import _measured_dvr_2005_defaults

    camera, post = _measured_dvr_2005_defaults()
    data = PACKAGE / "service" / "data"
    assert camera.camera_id == "dvr-2005" and post.name == "dvr-2005"
    assert f"post_profile.json sha256={_sha(data / 'post_profile.json')}" in post.provenance
    assert f"results_dvr-2005.json sha256={_sha(data / 'results_dvr-2005.json')}" in post.provenance
    assert len(post.stages) > 0 and post.overlay is not None


# ---------------------------------------------------------------- H3 receipts (Design 4)

_H3_COMPONENTS = {
    "diffusion": "diffusion_models/d.safetensors",
    "text_encoder": "text_encoders/t.safetensors",
    "video_vae": "vae/v.safetensors",
    "audio_vae": "vae/a.safetensors",
}
_LEGACY_PREFIX = "spikes/22_minimax_h3_workflows/_work/local_models/"
_DOCS = (("canonical_h3_license", "canonical_LICENSE"), ("canonical_card", "canonical_README.md"))


def _bytes_for(name: str) -> bytes:
    return (name * 40).encode("utf-8")


def _h3_receipt_tree(
    root: Path, pkg: Path, *, model_prefix: str = _LEGACY_PREFIX, doc_prefix: str | None = None,
    model_path_override: dict[str, str] | None = None, doc_path_override: dict[str, str] | None = None,
) -> Path:
    """Write fake catalogs (in pkg), fake model files and an acquisition receipt (in root)."""
    models = root / "local_models"
    components, rows = [], []
    for role, rel in _H3_COMPONENTS.items():
        data = _bytes_for(role)
        (models / rel).parent.mkdir(parents=True, exist_ok=True)
        (models / rel).write_bytes(data)
        expected = {
            "role": role, "repo": f"owner/{role}", "revision": "r" + role, "source_filename": rel,
            "model_relative_path": rel, "expected_bytes": len(data),
            "expected_sha256": hashlib.sha256(data).hexdigest(),
        }
        components.append(expected)
        recorded = (model_path_override or {}).get(role, model_prefix + rel)
        rows.append({**expected, "actual": {"path": recorded, "bytes": len(data), "sha256": expected["expected_sha256"]}})
    documents, doc_rows = [], []
    for role, filename in _DOCS:
        data = _bytes_for(filename)
        (models / "notices").mkdir(parents=True, exist_ok=True)
        (models / "notices" / filename).write_bytes(data)
        expected = {
            "role": role, "repo": "owner/docs", "revision": "rdoc", "source_filename": filename,
            "local_filename": filename, "expected_bytes": len(data),
            "expected_sha256": hashlib.sha256(data).hexdigest(),
        }
        documents.append(expected)
        recorded = (doc_path_override or {}).get(role, (doc_prefix or model_prefix) + "notices/" + filename)
        doc_rows.append({**expected, "actual": {"path": recorded, "bytes": len(data)}})
    pkg.mkdir(parents=True, exist_ok=True)
    catalog = pkg / "LOCAL_MODEL_CATALOG.json"
    docs = pkg / "LOCAL_MODEL_DOCUMENTATION.json"
    catalog.write_text(json.dumps({"schema_version": 1, "components": components}), encoding="utf-8")
    docs.write_text(json.dumps({"schema_version": 1, "documents": documents}), encoding="utf-8")
    receipt = {
        "status": "all_components_verified",
        "catalog": {"sha256": _sha(catalog)}, "documentation_catalog": {"sha256": _sha(docs)},
        "components": rows, "documentation": doc_rows,
    }
    (models / "acquisition_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return pkg


@pytest.fixture
def fake_pinned_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point native's catalog lookup and SHA pins at small fake catalogs so real hashing runs."""
    pkg = tmp_path / "fake_pkg"

    def install(root: Path, **kwargs: Any) -> None:
        _h3_receipt_tree(root, pkg, **kwargs)
        monkeypatch.setattr(native, "__file__", str(pkg / "native.py"))
        monkeypatch.setattr(native, "_CATALOG_SHA256", _sha(pkg / "LOCAL_MODEL_CATALOG.json"))
        monkeypatch.setattr(native, "_DOC_CATALOG_SHA256", _sha(pkg / "LOCAL_MODEL_DOCUMENTATION.json"))
        for name in ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"):
            monkeypatch.setattr(local_h3, name, getattr(local_h3, name))

    return install


def _verify(runtime: Path) -> dict[str, Any]:
    helper = native._load_helper(runtime)
    return native._verify_models_pinned(ProjectRoot(runtime), helper, None)


def _backend_runtime(h: SimpleNamespace, location: str) -> tuple[Path, native.NativeBackend]:
    if location == "legacy":
        settings = settings_for(h)
        backend = native.NativeBackend(ProjectRoot(h.project), settings, repository_root=ProjectRoot(h.repo))
    else:
        settings = settings_for(h, minimax_h3=h.tmp / "relocated_runtime")
        backend = native.NativeBackend(ProjectRoot(h.project), settings)
    return backend.runtime_directory, backend


def _prepare_location(h: SimpleNamespace, location: str) -> Path:
    directory = legacy(h, "minimax_h3") if location == "legacy" else h.tmp / "relocated_runtime"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@pytest.mark.parametrize("location", ("legacy", "elsewhere"))
@pytest.mark.parametrize("prefix", (
    _LEGACY_PREFIX, _LEGACY_PREFIX.replace("/", "\\"), "local_models/",
    "spikes/22_minimax_h3_workflows\\_work/local_models\\",
    "spikes\\22_minimax_h3_workflows/_work\\local_models/",
))
def test_legacy_prefixed_receipt_verifies_at_legacy_and_relocated_runtime(
        hermetic, fake_pinned_catalog, location, prefix):
    directory = _prepare_location(hermetic, location)
    fake_pinned_catalog(directory, model_prefix=prefix)
    resolved, _backend = _backend_runtime(hermetic, location)
    assert resolved == directory.resolve()
    receipt_path = directory / "local_models" / "acquisition_receipt.json"
    before = receipt_path.read_bytes()
    report = _verify(resolved)
    assert {row["role"] for row in report["models"]} == set(_H3_COMPONENTS)
    assert all(row["path"].startswith("local_models/") for row in report["models"])
    assert len(report["documents"]) == len(_DOCS)
    assert receipt_path.read_bytes() == before  # receipts are never rewritten


@pytest.mark.parametrize("location", ("legacy", "elsewhere"))
@pytest.mark.parametrize("tamper", ("truncate", "extend", "flip_byte"))
def test_tampered_model_file_fails_verification(hermetic, fake_pinned_catalog, location, tamper):
    directory = _prepare_location(hermetic, location)
    fake_pinned_catalog(directory)
    victim = directory / "local_models" / _H3_COMPONENTS["video_vae"]
    data = victim.read_bytes()
    victim.write_bytes({"truncate": data[:-1], "extend": data + b"!", "flip_byte": b"\x00" + data[1:]}[tamper])
    resolved, _ = _backend_runtime(hermetic, location)
    with pytest.raises(H3SetupError):
        _verify(resolved)


@pytest.mark.parametrize("location", ("legacy", "elsewhere"))
def test_tampered_documentation_file_fails_verification(hermetic, fake_pinned_catalog, location):
    directory = _prepare_location(hermetic, location)
    fake_pinned_catalog(directory)
    victim = directory / "local_models" / "notices" / "canonical_LICENSE"
    victim.write_bytes(victim.read_bytes()[:-1] + b"?")
    resolved, _ = _backend_runtime(hermetic, location)
    with pytest.raises(H3SetupError):
        _verify(resolved)


@pytest.mark.parametrize("location", ("legacy", "elsewhere"))
def test_missing_model_file_fails_verification(hermetic, fake_pinned_catalog, location):
    directory = _prepare_location(hermetic, location)
    fake_pinned_catalog(directory)
    (directory / "local_models" / _H3_COMPONENTS["audio_vae"]).unlink()
    resolved, _ = _backend_runtime(hermetic, location)
    with pytest.raises(H3SetupError):
        _verify(resolved)


def _outside(h: SimpleNamespace, rel: str, *, style: str) -> str:
    target = (h.tmp / "elsewhere" / rel).as_posix()
    return target.replace("/", "\\") if style == "backslash" else target


@pytest.mark.parametrize("location", ("legacy", "elsewhere"))
@pytest.mark.parametrize("escape", (
    "dotdot_inside_prefix", "dotdot_leading", "absolute_posix", "absolute_backslash", "wrong_file",
    "absolute_with_models_component", "absolute_backslash_with_models_component",
    "other_spike_prefix", "legacy_prefix_dotdot_rel", "legacy_prefix_dotdot_models",
))
def test_receipt_path_that_escapes_the_models_directory_is_rejected(
        hermetic, fake_pinned_catalog, location, escape):
    rel = _H3_COMPONENTS["diffusion"]
    recorded = {
        "dotdot_inside_prefix": _LEGACY_PREFIX + "../../outside/" + rel,
        "dotdot_leading": "../" + _LEGACY_PREFIX + rel,
        "absolute_posix": _outside(hermetic, rel, style="posix"),
        "absolute_backslash": _outside(hermetic, rel, style="backslash"),
        "wrong_file": _LEGACY_PREFIX + "diffusion_models/other.safetensors",
        "absolute_with_models_component": _outside(hermetic, "local_models/" + rel, style="posix"),
        "absolute_backslash_with_models_component": _outside(hermetic, "local_models/" + rel, style="backslash"),
        "other_spike_prefix": "spikes/other/_work/local_models/" + rel,
        "legacy_prefix_dotdot_rel": _LEGACY_PREFIX + "../" + rel,
        "legacy_prefix_dotdot_models": _LEGACY_PREFIX + "../local_models/" + rel,
    }[escape]
    directory = _prepare_location(hermetic, location)
    fake_pinned_catalog(directory, model_path_override={"diffusion": recorded})
    resolved, _ = _backend_runtime(hermetic, location)
    with pytest.raises(H3SetupError):
        _verify(resolved)


@pytest.mark.parametrize("escape", ("dotdot", "absolute"))
def test_documentation_receipt_path_that_escapes_is_rejected(hermetic, fake_pinned_catalog, escape):
    directory = _prepare_location(hermetic, "elsewhere")
    bad = (_LEGACY_PREFIX + "notices/../../../../etc/canonical_LICENSE" if escape == "dotdot"
           else _outside(hermetic, "notices/canonical_LICENSE", style="posix"))
    fake_pinned_catalog(directory, doc_path_override={"canonical_h3_license": bad})
    resolved, _ = _backend_runtime(hermetic, "elsewhere")
    with pytest.raises(H3SetupError):
        _verify(resolved)


def test_receipt_catalog_sha_mismatch_is_rejected(hermetic, fake_pinned_catalog, monkeypatch):
    directory = _prepare_location(hermetic, "elsewhere")
    fake_pinned_catalog(directory)
    monkeypatch.setattr(native, "_CATALOG_SHA256", "0" * 64)
    with pytest.raises(H3SetupError):
        _verify(directory.resolve())


# ------------------------------------------------- no-spikes clone (Verification section)


_CLONE_SCRIPT = """
import json, sys
from pathlib import Path

clone = Path(sys.argv[1]).resolve()
cfg = json.loads(sys.argv[2])
sys.path.insert(0, str(clone))
import orchestrator
assert Path(orchestrator.__file__).resolve().is_relative_to(clone), orchestrator.__file__
assert not (clone / "spikes").exists()
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_BY_ID, SetupContext
from orchestrator.platform import doctor
from orchestrator.platform.containment import ProjectRoot

settings = Settings(
    project_root=cfg["project"], minimax_h3={"runtime_dir": cfg["h3"]},
    qwen_review={"runtime_dir": cfg["qwen"]}, indextts2={"runtime_dir": cfg["tts"]},
)
ctx = SetupContext(settings=settings, repo_root=clone, run_probes=False)
out = {"status": {k: STAGE_BY_ID[k].status_fn(settings, ctx).as_dict()
                  for k in ("minimax_h3", "qwen_review", "indextts2")}}
out["doctor"] = [doctor.check_minimax_h3_runtime(settings), doctor.check_qwen_review_runtime(settings),
                 doctor.check_indextts2_runtime(settings)]
from orchestrator.adapters.minimax_h3 import native
out["h3_inspect"] = native.inspect_minimax_h3_runtime(settings)
root = ProjectRoot(Path(cfg["project"]))
backend = native.NativeBackend(root, settings)
out["h3_runtime"] = str(backend.runtime_directory)
helper = native._load_helper(backend.runtime_directory)
out["h3_helper"] = str(Path(helper.__file__).resolve())
from orchestrator.adapters.minimax_h3 import direct_comfy
out["direct_comfy"] = str(Path(direct_comfy.__file__).resolve())
from orchestrator.adapters.qwen.runner import QwenAdapter
adapter = QwenAdapter(root, settings=settings)
out["qwen_runtime"] = str(adapter.runtime_dir)
out["qwen_analyzer"] = str(Path(adapter.backend._module().__file__).resolve())
from orchestrator.adapters.tts.indextts2 import IndexTTS2Adapter
out["tts_runtime"] = str(IndexTTS2Adapter(root, settings).runtime_directory)
from orchestrator.service.tts import inspect_tts
out["tts_inspect"] = inspect_tts(settings)
from orchestrator.service.dependencies import _measured_dvr_2005_defaults
out["dvr_provenance"] = _measured_dvr_2005_defaults()[1].provenance
print("RESULT:" + json.dumps(out, default=str))
"""


def _copy_package_without_spikes(destination: Path) -> Path:
    clone = destination / "clone"
    clone.mkdir()
    shutil.copytree(
        PACKAGE, clone / "orchestrator",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    assert not (clone / "spikes").exists()
    return clone


def test_package_copy_without_spikes_works_from_settings_alone(hermetic):
    clone = _copy_package_without_spikes(hermetic.tmp)
    dirs = {
        "h3": make_h3_runtime(hermetic.tmp / "cfg_h3"),
        "qwen": make_qwen_runtime(hermetic.tmp / "cfg_qwen"),
        "tts": make_indextts2_partial(hermetic.tmp / "cfg_tts"),
    }
    config = {"project": str(hermetic.project), **{k: str(v) for k, v in dirs.items()}}
    scripts = hermetic.tmp / "scripts"
    scripts.mkdir()
    script = scripts / "no_spikes_probe.py"
    script.write_text(_CLONE_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "SHOTWRIGHT_SETTINGS"}}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-B", str(script), str(clone), json.dumps(config)],
        cwd=clone, env=env, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    line = next(item for item in completed.stdout.splitlines() if item.startswith("RESULT:"))
    out = json.loads(line[len("RESULT:"):])

    resolved = {k: str(v.resolve()) for k, v in dirs.items()}
    rows = out["status"]
    assert resolved["h3"] in rows["minimax_h3"]["reason"] and "present" in rows["minimax_h3"]["reason"]
    assert rows["qwen_review"]["status"] == "ready" and resolved["qwen"] in rows["qwen_review"]["reason"]
    assert resolved["tts"] in rows["indextts2"]["reason"]
    assert [c["runtime_dir"] for c in out["doctor"]] == [resolved["h3"], resolved["qwen"], resolved["tts"]]
    assert out["doctor"][0]["runtime_present"] and out["doctor"][1]["runtime_present"]
    assert out["h3_inspect"]["runtime_dir"] == resolved["h3"] and out["h3_inspect"]["runtime_present"] is True
    assert out["h3_runtime"] == resolved["h3"]
    assert out["qwen_runtime"] == resolved["qwen"] and out["tts_runtime"] == resolved["tts"]
    assert out["tts_inspect"]["indextts2"]["runtime_dir"] == resolved["tts"]
    for key in ("h3_helper", "direct_comfy", "qwen_analyzer"):
        assert Path(out[key]).is_relative_to(clone), (key, out[key])
    assert re.search(r"post_profile\.json sha256=[0-9a-f]{64}", out["dvr_provenance"])
    assert "spikes" not in json.dumps({k: out[k] for k in ("status", "doctor", "h3_inspect")})


# ------------------------------------- H3 presence rule: every piece must exist (fix round 1)


def _h3_break(runtime: Path, defect: str) -> str:
    """Remove one required piece and return a fragment the report should name."""
    models = runtime / "local_models"
    if defect == "empty_models":
        for relative in catalog_model_paths():
            (models / relative).unlink()
        return "local_models"
    if defect == "one_model":
        victim = catalog_model_paths()[-1]
        (models / victim).unlink()
        return Path(victim).name
    paths = {
        "interpreter": runtime / "local_runtime" / "env" / _PY_EXE,
        "comfy_entry": runtime / "local_runtime/source/ComfyUI/main.py",
        "plugin": runtime / "local_runtime/source/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-Easy/__init__.py",
    }
    paths[defect].unlink()
    return paths[defect].name


H3_DEFECTS = ("empty_models", "one_model", "interpreter", "comfy_entry", "plugin")


def test_complete_h3_runtime_counts_as_present_everywhere(hermetic):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    settings = settings_for(hermetic, minimax_h3=runtime)
    assert native.minimax_h3_runtime_issues(runtime) == []
    assert native.inspect_minimax_h3_runtime(settings)["runtime_present"] is True
    assert doctor.check_minimax_h3_runtime(settings)["runtime_present"] is True
    ctx = SetupContext(settings=settings, repo_root=hermetic.repo, run_probes=False)
    assert STAGE_BY_ID["minimax_h3"].detect_fn(ctx) is not None


@pytest.mark.parametrize("defect", H3_DEFECTS)
def test_incomplete_h3_runtime_is_not_present_in_inspect_setup_and_doctor(hermetic, defect):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    fragment = _h3_break(runtime, defect)
    settings = settings_for(hermetic, minimax_h3=runtime)

    issues = native.minimax_h3_runtime_issues(runtime)
    assert issues, defect
    inspected = native.inspect_minimax_h3_runtime(settings)
    assert inspected["runtime_present"] is False and inspected["configured_runtime_present"] is False
    assert inspected.get("missing"), inspected
    checked = doctor.check_minimax_h3_runtime(settings)
    assert checked["runtime_present"] is False and checked["missing"]
    ctx = SetupContext(settings=settings, repo_root=hermetic.repo, run_probes=False)
    assert STAGE_BY_ID["minimax_h3"].detect_fn(ctx) is None
    assert not STAGE_BY_ID["minimax_h3"].validate_fn(ctx, str(runtime)).ok
    row = stage_status("minimax_h3", settings, hermetic.repo)
    assert row.status != "ready" and "incomplete" in row.reason and str(runtime.resolve()) in row.reason
    # the specific missing piece is named wherever the code lists missing items
    assert fragment in json.dumps(inspected["missing"]) or fragment in json.dumps(issues)


@pytest.mark.parametrize("defect", H3_DEFECTS)
def test_enabled_incomplete_h3_runtime_is_misconfigured_not_ready(hermetic, defect):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    _h3_break(runtime, defect)
    settings = Settings(
        project_root=hermetic.project,
        minimax_h3={"runtime_dir": str(runtime), "enabled": True, "required_vram_gb": 8, "required_ram_gb": 8,
                    "required_disk_gb": 8, "throughput_floor_per_second": 0.001},
    )
    assert stage_status("minimax_h3", settings, hermetic.repo).status in {"misconfigured", "missing"}
    assert doctor.check_minimax_h3_runtime(settings)["status"] == "blocked"


# ------------------------------------------- Qwen per-launch configuration and GPU slot


class _Launched(Exception):
    """Raised by the fake Popen so no worker is ever started."""


def _fake_qwen_environment(monkeypatch, launches: list[dict[str, Any]]) -> None:
    real_run = subprocess.run

    def fake_run(command, *args, **kwargs):
        if command and command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(command, 0, "0, Fake GPU, GPU-0, 100, 11000\n", "")
        return real_run(command, *args, **kwargs)

    def fake_popen(command, *args, **kwargs):
        launches.append({"cmd": list(command), "env": dict(kwargs["env"]), "cwd": kwargs.get("cwd")})
        raise _Launched()

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("SHOTWRIGHT_QWEN_PROJECT_ROOT", str(Path.cwd()))
    monkeypatch.setenv("SHOTWRIGHT_QWEN_RUNTIME_DIR", str(Path.cwd()))


def _launch_once(backend, label: str) -> None:
    prepared = [SimpleNamespace(media_path="clip.wav", media_sha256="0" * 64)]
    windows = [SimpleNamespace(index=0, source_start_seconds=0.0, duration_seconds=1.0, start_seconds=0.0,
                               end_seconds=1.0)]
    try:
        backend.infer_batch(prepared, windows, prompt="p", max_new_tokens=1, modality="audio", work_rel=f"w_{label}")
    except _Launched:
        pass  # surfaced only if the adapter does not catch it; either way the launch was recorded


def test_qwen_worker_receives_its_own_project_and_runtime_per_launch(hermetic, monkeypatch):
    from orchestrator.adapters.qwen.runner import NativeBackend

    launches: list[dict[str, Any]] = []
    _fake_qwen_environment(monkeypatch, launches)
    runtime_a = make_qwen_runtime(hermetic.tmp / "runtime_a")
    runtime_b = make_qwen_runtime(hermetic.tmp / "runtime_b")
    project_a, project_b = hermetic.tmp / "project_a", hermetic.tmp / "project_b"
    project_a.mkdir()
    project_b.mkdir()
    backend_a = NativeBackend(ProjectRoot(project_a), runtime_a)
    backend_b = NativeBackend(ProjectRoot(project_b), runtime_b)
    for label, backend in (("a1", backend_a), ("b1", backend_b), ("a2", backend_a), ("b2", backend_b)):
        _launch_once(backend, label)
    assert len(launches) == 4, launches
    expected = [(project_a, runtime_a), (project_b, runtime_b), (project_a, runtime_a), (project_b, runtime_b)]
    for launch, (project, runtime) in zip(launches, expected, strict=True):
        env = launch["env"]
        assert env["SHOTWRIGHT_QWEN_PROJECT_ROOT"] == str(project.resolve())
        assert env["SHOTWRIGHT_QWEN_RUNTIME_DIR"] == str(runtime.resolve())
        assert "_PROJECT_ENV" not in env and "_RUNTIME_ENV" not in env
        assert Path(launch["cmd"][0]).resolve().is_relative_to(runtime.resolve())
        assert Path(launch["cwd"]).resolve() == project.resolve()


def test_standalone_qwen_takes_the_repository_gpu_slot_whatever_the_project_root(hermetic, monkeypatch):
    from orchestrator.adapters.qwen import runner
    from orchestrator.adapters.qwen.core import AnalysisRequest
    from orchestrator.adapters.qwen.runner import QwenAdapter, QwenSetupError
    from orchestrator.jobs.gpu_slot import GpuExecutionSlot

    api_app = importlib.import_module("orchestrator.api.app")  # the package re-exports an `app` object
    # production queues take the slot at the repository root: the same root default_repository_root names
    assert Path(api_app.__file__).resolve().parents[2] == runtime_locations.default_repository_root()
    monkeypatch.setattr(runner, "default_repository_root", lambda: hermetic.repo)
    qwen = make_qwen_runtime(hermetic.tmp / "qwen")
    settings = settings_for(hermetic, qwen_review=qwen)
    holder = GpuExecutionSlot(ProjectRoot(hermetic.repo))
    holder.acquire(0)
    try:
        for name in ("project_one", "project_two"):
            project = hermetic.tmp / name
            project.mkdir()
            (project / "clip.wav").write_bytes(b"RIFF")
            adapter = QwenAdapter(ProjectRoot(project), settings=settings)
            with pytest.raises(QwenSetupError, match="slot"):
                adapter.run(AnalysisRequest(media="clip.wav", purpose="reference", modality="audio"))
            assert not (project / "_work" / "gpu_execution.lock").exists()
    finally:
        holder.release()
    assert (hermetic.repo / "_work" / "gpu_execution.lock").is_file()


# ------------------------------------------- direct_comfy legacy sessions, staged extension


def _legacy_session_tree(hermetic) -> tuple[Path, str]:
    runtime_rel = "spikes/22_minimax_h3_workflows/_work"
    base = hermetic.repo / runtime_rel / "direct_comfy"
    (base / "sess1").mkdir(parents=True)
    (hermetic.repo / runtime_rel / "outside").mkdir()
    return hermetic.repo, runtime_rel


def test_session_path_accepts_a_legacy_session_and_rejects_traversal_out_of_it(hermetic, monkeypatch):
    from orchestrator.platform.containment import ContainmentError

    repo, runtime_rel = _legacy_session_tree(hermetic)
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    for module, names in ((direct_comfy, ("PROJECT", "RUNTIME_DIRECTORY", "ROOT")),
                          (local_h3, ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    direct_comfy.configure(runtime, hermetic.project)
    monkeypatch.setattr(direct_comfy, "ROOT", repo)

    accepted = direct_comfy.session_path(f"{runtime_rel}/direct_comfy/sess1")
    assert accepted.replace("\\", "/").endswith("direct_comfy/sess1")
    assert "outside" not in accepted

    for hostile in (
        f"{runtime_rel}/direct_comfy/../outside",
        f"{runtime_rel}/direct_comfy/sess1/..",
        f"{runtime_rel}/direct_comfy/../../..",
        f"{runtime_rel}/direct_comfy/sess1/../../outside",
        f"{runtime_rel}/direct_comfy/missing",
    ):
        direct_comfy.configure(runtime, hermetic.project)
        monkeypatch.setattr(direct_comfy, "ROOT", repo)
        with pytest.raises((ValueError, ContainmentError)):
            direct_comfy.session_path(hostile)


def test_new_sessions_still_resolve_under_the_project(hermetic, monkeypatch):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    for module, names in ((direct_comfy, ("PROJECT", "RUNTIME_DIRECTORY")),
                          (local_h3, ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    direct_comfy.configure(runtime, hermetic.project)
    direct_comfy.PROJECT.make_dir("_work/direct_comfy/new1")
    assert direct_comfy.session_path("_work/direct_comfy/new1") == "_work/direct_comfy/new1"


@pytest.mark.parametrize("name", ("h3_staging/__init__.py", "h3_staging\\__init__.py"))
def test_staged_mode_accepts_the_packaged_extension(hermetic, monkeypatch, name):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    for attr in ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"):
        monkeypatch.setattr(local_h3, attr, getattr(local_h3, attr))
    local_h3.configure(runtime)
    identity = local_h3.package_identity(name)
    packaged = PACKAGE / "adapters" / "minimax_h3" / "h3_staging" / "__init__.py"
    assert Path(identity["path"]).resolve() == packaged.resolve()
    assert identity["bytes"] == packaged.stat().st_size and identity["sha256"] == _sha(packaged)
    assert local_h3._STAGE_EXTENSION.resolve() == packaged.parent.resolve()


@pytest.mark.parametrize("hostile", ("../direct_comfy.py", "h3_staging/../../../etc/passwd", "/etc/passwd",
                                      "C:\\Windows\\win.ini", "h3_staging/./__init__.py"))
def test_package_identity_still_rejects_escaping_names(hermetic, monkeypatch, hostile):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    for attr in ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"):
        monkeypatch.setattr(local_h3, attr, getattr(local_h3, attr))
    local_h3.configure(runtime)
    with pytest.raises((ValueError, OSError)):
        local_h3.package_identity(hostile)


# ------------------------------ fix round 2: prepare() prior run, retained sessions, no hidden state

_PRIOR_RUN = "local_runs/20261110T060837Z_aadcfd60"
_LEGACY_RUNTIME_REL = "spikes/22_minimax_h3_workflows/_work"
_PROXY_BYTES = b"\x00\x00\x00\x18ftypmp42-fake-proxy-bytes" * 7


@pytest.fixture
def dc_state(monkeypatch):
    """Snapshot module globals touched by direct_comfy/local_h3 so each test restores them."""
    for module, names in ((direct_comfy, ("PROJECT", "RUNTIME_DIRECTORY", "ROOT")),
                          (local_h3, ("_RUNTIME_DIRECTORY", "ROOT", "PROJECT"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))


def _tree_snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def _write_prior_run(runtime: Path, *, recorded_prefix: str = "") -> bytes:
    proxy_rel = f"{_PRIOR_RUN}/proxy/model_proxy.mp4"
    _touch(runtime / proxy_rel).write_bytes(_PROXY_BYTES)
    generation = {"sources": {"proxy": {"path": recorded_prefix + proxy_rel,
                                         "sha256": hashlib.sha256(_PROXY_BYTES).hexdigest()}}}
    (runtime / _PRIOR_RUN / "generation.json").write_text(json.dumps(generation), encoding="utf-8")
    return _PROXY_BYTES


def _fake_small_catalog(runtime: Path, monkeypatch) -> None:
    data = b"tiny-model"
    _touch(runtime / "local_models" / "diffusion_models" / "d.safetensors").write_bytes(data)
    catalog = {"components": [{"role": "diffusion", "model_relative_path": "diffusion_models/d.safetensors",
                               "expected_bytes": len(data), "expected_sha256": hashlib.sha256(data).hexdigest()}]}
    monkeypatch.setattr(local_h3, "catalog", lambda: catalog)


def _forbid_subprocesses(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError(f"prepare() must not run subprocesses (transcode/probe): {args!r}")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    def fake_probe(rel, run_rel, name, *, project_root=None, evidence_root=None):  # real local_h3.probe signature
        return {"streams": [], "format": {}}

    def fake_check_silent(probed, width, height):  # real local_h3.check_silent signature
        return None

    monkeypatch.setattr(local_h3, "probe", fake_probe)
    monkeypatch.setattr(local_h3, "check_silent", fake_check_silent)


@pytest.mark.parametrize("location", ("legacy", "relocated"))
@pytest.mark.parametrize("recorded_prefix", ("", _LEGACY_RUNTIME_REL + "/"))
def test_prepare_reuses_the_prior_run_proxy_unchanged_and_writes_nothing_to_the_runtime(
        hermetic, monkeypatch, dc_state, location, recorded_prefix):
    if location == "legacy":
        runtime = make_h3_runtime(legacy(hermetic, "minimax_h3"))
        direct_comfy.configure(None, hermetic.project)
    else:
        runtime = make_h3_runtime(hermetic.tmp / "relocated")
        direct_comfy.configure(runtime, hermetic.project)
    assert direct_comfy.RUNTIME_DIRECTORY == runtime.resolve()
    proxy_bytes = _write_prior_run(runtime, recorded_prefix=recorded_prefix)
    _fake_small_catalog(runtime, monkeypatch)
    _forbid_subprocesses(monkeypatch)
    before = _tree_snapshot(runtime)

    # The fake runtime has no source manifest, so prepare() stops right after copying the proxy.
    with pytest.raises(FileNotFoundError):
        direct_comfy.prepare()

    copies = list(hermetic.project.glob("_work/direct_comfy/*/input/model_proxy.mp4"))
    assert len(copies) == 1, copies
    assert copies[0].read_bytes() == proxy_bytes
    assert _tree_snapshot(runtime) == before  # nothing written, transcoded or created under the runtime
    assert not list(runtime.glob("local_runs/direct_comfy_proxy_*"))
    assert "spikes" not in {part for path in hermetic.project.rglob("*") for part in path.parts[len(hermetic.project.parts):]}


@pytest.mark.parametrize("location", ("legacy", "relocated"))
def test_prepare_with_missing_prior_run_names_the_expected_path_and_writes_nothing(
        hermetic, monkeypatch, dc_state, location):
    if location == "legacy":
        runtime = make_h3_runtime(legacy(hermetic, "minimax_h3"))
        direct_comfy.configure(None, hermetic.project)
    else:
        runtime = make_h3_runtime(hermetic.tmp / "relocated")
        direct_comfy.configure(runtime, hermetic.project)
    _fake_small_catalog(runtime, monkeypatch)
    _forbid_subprocesses(monkeypatch)
    before = _tree_snapshot(runtime)
    with pytest.raises((OSError, ValueError)) as caught:
        direct_comfy.prepare()
    expected = (runtime / _PRIOR_RUN).resolve()
    assert str(expected) in str(caught.value), str(caught.value)
    assert _tree_snapshot(runtime) == before
    assert not list(runtime.glob("local_runs/direct_comfy_proxy_*"))
    assert [p for p in hermetic.project.rglob("*") if p.is_file()] == []  # no session files written


# ---- retained legacy sessions and project sessions validate their own records


def _identity_record(path: Path, recorded: str) -> dict[str, Any]:
    data = path.read_bytes()
    return {"path": recorded, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _make_session(base: Path, session: str, recorded_prefix: str) -> dict[str, dict[str, Any]]:
    directory = base / session
    (directory / "input").mkdir(parents=True)
    records = {}
    for key, rel in (("workflow", "workflow.json"), ("api_graph", "api_graph.json"), ("proxy", "input/model_proxy.mp4")):
        _touch(directory / rel).write_bytes(f"{session}:{rel}".encode())
        records[key] = _identity_record(directory / rel, f"{recorded_prefix}{session}/{rel}")
    (directory / "prepared.json").write_text(json.dumps(records), encoding="utf-8")
    return records


@pytest.fixture
def sessions(hermetic, monkeypatch, dc_state):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    direct_comfy.configure(runtime, hermetic.project)
    monkeypatch.setattr(direct_comfy, "ROOT", hermetic.repo)
    legacy_base = hermetic.repo / _LEGACY_RUNTIME_REL / "direct_comfy"
    legacy_records = _make_session(legacy_base, "oldsess", f"{_LEGACY_RUNTIME_REL}/direct_comfy/")
    new_records = _make_session(hermetic.project / "_work" / "direct_comfy", "newsess", "_work/direct_comfy/")
    return SimpleNamespace(legacy=legacy_records, new=new_records,
                           legacy_rel=f"{_LEGACY_RUNTIME_REL}/direct_comfy/oldsess", new_rel="_work/direct_comfy/newsess")


def test_retained_legacy_session_records_validate_without_a_duplicated_prefix(hermetic, sessions):
    session_root, run = direct_comfy.resolve_session(sessions.legacy_rel)
    assert run == "direct_comfy/oldsess"
    for record in sessions.legacy.values():
        direct_comfy.check_project_record(record, session_root=session_root, project_root=direct_comfy.PROJECT)
    prepared = json.loads(session_root.read_text(run + "/prepared.json"))
    assert prepared == sessions.legacy


def test_new_project_session_records_validate_with_project_relative_paths(hermetic, sessions):
    session_root, run = direct_comfy.resolve_session(sessions.new_rel)
    assert session_root.path == hermetic.project.resolve() and run == "_work/direct_comfy/newsess"
    for record in sessions.new.values():
        direct_comfy.check_project_record(record, session_root=session_root, project_root=direct_comfy.PROJECT)


@pytest.mark.parametrize("kind", ("legacy", "new"))
@pytest.mark.parametrize("defect", ("tampered", "wrong_size"))
def test_session_records_with_wrong_identity_are_rejected(hermetic, sessions, kind, defect):
    records = sessions.legacy if kind == "legacy" else sessions.new
    session_root, _ = direct_comfy.resolve_session(sessions.legacy_rel if kind == "legacy" else sessions.new_rel)
    record = dict(records["workflow"])
    record["sha256" if defect == "tampered" else "bytes"] = "0" * 64 if defect == "tampered" else record["bytes"] + 1
    with pytest.raises(ValueError):
        direct_comfy.check_project_record(record, session_root=session_root, project_root=direct_comfy.PROJECT)


@pytest.mark.parametrize("kind", ("legacy", "new"))
def test_session_record_escaping_its_root_is_rejected(hermetic, sessions, kind):
    from orchestrator.platform.containment import ContainmentError

    outside = hermetic.tmp / "outside.txt"
    outside.write_bytes(b"secret")
    if kind == "legacy":
        session_root, _ = direct_comfy.resolve_session(sessions.legacy_rel)
        hostile = f"{sessions.legacy_rel}/" + "../" * 7 + "outside.txt"
    else:
        session_root, _ = direct_comfy.resolve_session(sessions.new_rel)
        hostile = f"{sessions.new_rel}/" + "../" * 5 + "outside.txt"
    record = _identity_record(outside, hostile)
    with pytest.raises((ValueError, ContainmentError)):
        direct_comfy.check_project_record(record, session_root=session_root, project_root=direct_comfy.PROJECT)


def test_records_recorded_relative_to_the_other_root_are_rejected(hermetic, sessions):
    legacy_root, _ = direct_comfy.resolve_session(sessions.legacy_rel)
    new_root, _ = direct_comfy.resolve_session(sessions.new_rel)
    with pytest.raises(ValueError):
        direct_comfy.check_project_record(sessions.new["workflow"], session_root=legacy_root,
                                          project_root=direct_comfy.PROJECT)
    with pytest.raises(ValueError):
        direct_comfy.check_project_record(sessions.legacy["workflow"], session_root=new_root,
                                          project_root=direct_comfy.PROJECT)


def test_session_resolution_keeps_no_hidden_state(hermetic, sessions):
    project_before = direct_comfy.PROJECT
    runtime_before = direct_comfy.RUNTIME_DIRECTORY
    legacy_rel, new_rel = sessions.legacy_rel, sessions.new_rel
    for first, second in ((legacy_rel, new_rel), (new_rel, legacy_rel), (legacy_rel, legacy_rel), (new_rel, new_rel)):
        for rel in (first, second):
            root, run = direct_comfy.resolve_session(rel)
            if rel == legacy_rel:
                assert root.path == (hermetic.repo / _LEGACY_RUNTIME_REL).resolve()
                assert run == "direct_comfy/oldsess"
            else:
                assert root.path == hermetic.project.resolve() and run == "_work/direct_comfy/newsess"
            assert root.resolve(run).is_dir()
            assert direct_comfy.PROJECT is project_before
            assert direct_comfy.RUNTIME_DIRECTORY == runtime_before
    assert direct_comfy.session_path(legacy_rel) == "direct_comfy/oldsess"
    assert direct_comfy.session_path(new_rel) == "_work/direct_comfy/newsess"
    assert direct_comfy.PROJECT is project_before
    # an explicit project root is honoured per call without leaking into the next call
    other = hermetic.tmp / "other_project"
    (other / "_work" / "direct_comfy" / "elsewhere").mkdir(parents=True)
    other_root = ProjectRoot(other)
    assert direct_comfy.session_path("_work/direct_comfy/elsewhere", project_root=other_root) == "_work/direct_comfy/elsewhere"
    with pytest.raises(ValueError):
        direct_comfy.session_path("_work/direct_comfy/elsewhere")  # default project does not have it
    assert direct_comfy.session_path(new_rel) == "_work/direct_comfy/newsess"
    assert direct_comfy.PROJECT is project_before


# --------------------- fix round 3: staged-node discovery, prepare() runtime writes, POSIX venvs


def _comfyui_0_44_discovered(search_root: Path, *, whitelist: set[str] | None = None) -> list[str]:
    """ComfyUI 0.44.0 nodes.py init_external_custom_nodes(): every entry directly beneath a search root."""
    entries = os.listdir(os.path.realpath(search_root))
    if "__pycache__" in entries:
        entries.remove("__pycache__")
    found = []
    for entry in entries:
        module_path = search_root / entry
        if module_path.is_file() and module_path.suffix != ".py":
            continue
        if str(module_path).endswith(".disabled"):
            continue
        if whitelist is not None and entry not in whitelist:
            continue
        found.append(entry)
    return sorted(found)


def test_staged_custom_node_search_root_exposes_only_h3_staging():
    root = local_h3._STAGE_CUSTOM_NODES
    # The search root the generated extra_model_paths.yaml names is base_path joined with custom_nodes.
    source = (PACKAGE / "adapters" / "minimax_h3" / "local_h3.py").read_text(encoding="utf-8")
    assert "base_path: " in source and "custom_nodes: " in source
    assert "_STAGE_CUSTOM_NODES.relative_to(_STAGE_EXTENSION)" in source
    effective = local_h3._STAGE_EXTENSION.resolve() / root.relative_to(local_h3._STAGE_EXTENSION)
    assert effective.is_dir()
    assert _comfyui_0_44_discovered(effective) == ["h3_staging"]
    assert _comfyui_0_44_discovered(effective, whitelist={"h3_staging"}) == ["h3_staging"]
    node_module = effective / "h3_staging"
    assert (node_module / "__init__.py").is_file()
    assert "NODE_CLASS_MAPPINGS" in (node_module / "__init__.py").read_text(encoding="utf-8")
    # nothing else importable is a direct child, with or without the whitelist
    assert sorted(p.name for p in effective.iterdir() if p.name != "__pycache__") == ["h3_staging"]


def test_pointing_comfyui_at_the_package_directory_would_have_been_wrong():
    """The search root must not be the h3_staging package directory or the adapter directory itself."""
    effective = local_h3._STAGE_CUSTOM_NODES
    assert effective != local_h3._STAGE_EXTENSION
    assert effective != PACKAGE / "adapters" / "minimax_h3"
    # discovery directly beneath the package directory yields only its subfolders, never the node module itself
    assert "__init__" not in _comfyui_0_44_discovered(local_h3._STAGE_EXTENSION)
    assert _comfyui_0_44_discovered(PACKAGE / "adapters" / "minimax_h3") != ["h3_staging"]


def test_effective_staged_layout_matches_the_pre_move_layout():
    result = subprocess.run(["git", "ls-tree", "-r", "--name-only", "5d4ba3b",
                             "spikes/22_minimax_h3_workflows/stage_extension"],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
    if result.returncode != 0 or not result.stdout.strip():
        pytest.skip("commit 5d4ba3b is not available (shallow clone?)")
    prefix = "spikes/22_minimax_h3_workflows/stage_extension/"
    old_children = sorted({line[len(prefix):].split("/")[0] for line in result.stdout.splitlines()})
    assert old_children == ["h3_staging"]  # old search root's only child
    effective = local_h3._STAGE_EXTENSION / local_h3._STAGE_CUSTOM_NODES.relative_to(local_h3._STAGE_EXTENSION)
    assert sorted(p.name for p in effective.iterdir() if p.name != "__pycache__") == old_children


def test_staged_loader_shim_reaches_the_packaged_implementation():
    shim = local_h3._STAGE_CUSTOM_NODES / "h3_staging" / "__init__.py"
    text = shim.read_text(encoding="utf-8")
    assert "NODE_CLASS_MAPPINGS" in text and "orchestrator.adapters.minimax_h3" in text
    root = Path(local_h3.__file__).resolve().parents[3]
    assert shim.resolve().parents[6 - 1] == root or shim.resolve().is_relative_to(root)
    parents_index = int(re.search(r"parents\[(\d+)\]", text).group(1))
    assert shim.resolve().parents[parents_index] == root  # the shim finds the repository/package root


# ---- prepare() must not write into the H3 runtime


@pytest.fixture
def guard_runtime_writes(monkeypatch):
    """Fail on any ProjectRoot write whose root lies inside the H3 runtime directory."""
    from orchestrator.platform import containment

    guarded: list[Path] = []
    attempted: list[tuple[str, str]] = []
    for name in ("write_text", "write_bytes", "write_with", "write_stream", "make_dir", "append_line"):
        original = getattr(containment.ProjectRoot, name, None)
        if original is None:
            continue

        def wrapper(self, *args, __orig=original, __name=name, **kwargs):
            if any(self.path == g or self.path.is_relative_to(g) for g in guarded):
                attempted.append((__name, str(args[0]) if args else ""))
                raise AssertionError(f"write into the H3 runtime via ProjectRoot.{__name}{args[:1]}")
            return __orig(self, *args, **kwargs)

        monkeypatch.setattr(containment.ProjectRoot, name, wrapper)
    return SimpleNamespace(guarded=guarded, attempted=attempted)


def _fake_ffprobe_environment(monkeypatch) -> list[list[str]]:
    probed: list[list[str]] = []
    result = {"streams": [{"codec_type": "video", "width": 384, "height": 288, "avg_frame_rate": "24/1",
                           "nb_read_frames": "192", "duration": "8.0"}], "format": {"duration": "8.0"}}

    def fake_run(command, *args, **kwargs):
        if not command or command[0] != "ffprobe":
            raise AssertionError(f"prepare() must only probe, never transcode: {command!r}")
        probed.append(list(command))
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no Popen")))
    return probed


@pytest.mark.parametrize("location", ("legacy", "relocated"))
def test_prepare_probe_log_lands_in_the_project_session_not_the_runtime(
        hermetic, monkeypatch, dc_state, guard_runtime_writes, location):
    if location == "legacy":
        runtime = make_h3_runtime(legacy(hermetic, "minimax_h3"))
        direct_comfy.configure(None, hermetic.project)
    else:
        runtime = make_h3_runtime(hermetic.tmp / "relocated")
        direct_comfy.configure(runtime, hermetic.project)
    _write_prior_run(runtime)
    _fake_small_catalog(runtime, monkeypatch)
    probed = _fake_ffprobe_environment(monkeypatch)  # real local_h3.probe/command/check_silent run
    before = _tree_snapshot(runtime)
    guard_runtime_writes.guarded.append(runtime.resolve())

    with pytest.raises(FileNotFoundError):  # stops at the absent source manifest, after the proxy copy
        direct_comfy.prepare()

    assert guard_runtime_writes.attempted == []
    assert len(probed) == 1 and probed[0][0] == "ffprobe"
    logs = list(hermetic.project.glob("_work/direct_comfy/*/source_proxy_probe.log"))
    assert len(logs) == 1 and logs[0].read_text(encoding="utf-8").startswith("[")
    assert list(hermetic.project.glob("_work/direct_comfy/*/input/model_proxy.mp4"))[0].read_bytes() == _PROXY_BYTES
    assert _tree_snapshot(runtime) == before
    assert not (runtime / "_work").exists()


def test_prepare_still_reaches_the_proxy_copy_with_a_readonly_runtime(hermetic, monkeypatch, dc_state):
    import stat as stat_module

    runtime = make_h3_runtime(hermetic.tmp / "readonly_runtime")
    direct_comfy.configure(runtime, hermetic.project)
    _write_prior_run(runtime)
    _fake_small_catalog(runtime, monkeypatch)
    _fake_ffprobe_environment(monkeypatch)
    paths = sorted(runtime.rglob("*"), key=lambda p: len(p.parts), reverse=True)
    try:
        for path in paths:
            path.chmod(path.stat().st_mode & ~(stat_module.S_IWRITE | stat_module.S_IWGRP | stat_module.S_IWOTH))
        with pytest.raises(FileNotFoundError):
            direct_comfy.prepare()
        assert list(hermetic.project.glob("_work/direct_comfy/*/input/model_proxy.mp4"))
        assert list(hermetic.project.glob("_work/direct_comfy/*/source_proxy_probe.log"))
    finally:
        for path in paths:
            path.chmod(path.stat().st_mode | stat_module.S_IWRITE)


def test_no_evidence_helper_on_the_prepare_and_serve_paths_defaults_to_the_runtime_root():
    """Static check: logs written through local_h3.command/probe need an explicit evidence root in direct_comfy."""
    text = (PACKAGE / "adapters" / "minimax_h3" / "direct_comfy.py").read_text(encoding="utf-8")
    for call in re.finditer(r"h3\.(?:command|probe)\(", text):
        window = text[call.start(): call.start() + 220]
        assert "evidence_root" in window or "project_root" in window, window


# ---- POSIX virtualenv interpreters (symlinks cannot be created here: predicates are monkeypatched)


class _PosixOs:
    """Proxy of the os module that reports a POSIX host."""

    name = "posix"

    def __getattr__(self, item):
        return getattr(os, item)


def _simulate_links(monkeypatch, module, links: set[str]) -> None:
    """Make find_symlink_or_junction_component report the given relative paths as symlinks."""
    def find(base, relative):
        parts = str(relative).replace("\\", "/").split("/")
        for count in range(1, len(parts) + 1):  # first linked component wins, like the real walk
            if "/".join(parts[:count]) in links:
                return Path(base).joinpath(*parts[:count])
        return None

    monkeypatch.setattr(module, "find_symlink_or_junction_component", find)


def _venv(root: Path, *, config: bool = True, interpreter: bool = True) -> Path:
    if config:
        _touch(root / ".venv" / "pyvenv.cfg")
    if interpreter:
        _touch(root / ".venv" / "bin" / "python")
    return root


def test_posix_symlinked_venv_interpreter_with_config_and_real_target_is_accepted(hermetic, monkeypatch):
    from orchestrator.adapters.tts import core

    runtime = _venv(hermetic.tmp / "i2")
    monkeypatch.setattr(core, "os", _PosixOs())
    _simulate_links(monkeypatch, core, {".venv/bin/python"})
    check = core.inspect_runtime_interpreter(runtime, ".venv/bin/python", "interpreter")
    assert check.kind == "ok", check


@pytest.mark.parametrize("defect", ("no_config", "missing_target", "parent_link"))
def test_posix_symlinked_interpreter_defects_are_rejected(hermetic, monkeypatch, defect):
    from orchestrator.adapters.tts import core

    runtime = _venv(hermetic.tmp / "i2", config=defect != "no_config", interpreter=defect != "missing_target")
    monkeypatch.setattr(core, "os", _PosixOs())
    _simulate_links(monkeypatch, core, {".venv/bin"} if defect == "parent_link" else {".venv/bin/python"})
    check = core.inspect_runtime_interpreter(runtime, ".venv/bin/python", "interpreter")
    assert check.kind != "ok", check
    assert check.issue


def test_a_symlink_for_any_other_pinned_runtime_file_is_still_rejected(hermetic, monkeypatch):
    from orchestrator.adapters.tts import core

    runtime = _venv(hermetic.tmp / "i2")
    _touch(runtime / "checkpoints" / "config.yaml")
    monkeypatch.setattr(core, "os", _PosixOs())
    _simulate_links(monkeypatch, core, {"checkpoints/config.yaml", ".venv/bin/python"})
    assert core.inspect_runtime_file(runtime, "checkpoints/config.yaml", "config").kind == "link"
    assert core.inspect_runtime_file(runtime, ".venv/bin/python", "interpreter").kind == "link"
    # an interpreter-shaped rule must not extend to a file outside a venv layout
    other = core.inspect_runtime_interpreter(runtime, "python", "stray interpreter")
    assert other.kind != "ok"


def test_indextts2_inspection_accepts_a_posix_symlinked_venv_interpreter(hermetic, monkeypatch):
    from orchestrator.adapters.tts import core, indextts2

    runtime = _venv(hermetic.tmp / "i2")
    monkeypatch.setattr(core, "os", _PosixOs())
    monkeypatch.setattr(indextts2, "INDEXTTS2_PYTHON", ".venv/bin/python")
    _simulate_links(monkeypatch, core, {".venv/bin/python"})
    accepted = indextts2.inspect_indextts2_runtime(runtime)
    assert accepted.python_present is True and accepted.python_issue is None
    (runtime / ".venv" / "pyvenv.cfg").unlink()
    rejected = indextts2.inspect_indextts2_runtime(runtime)
    assert rejected.python_present is False and rejected.python_issue


@pytest.mark.skipif(os.name != "nt", reason="Windows behaviour check")
def test_windows_interpreter_symlink_rule_is_unchanged(hermetic, monkeypatch):
    from orchestrator.adapters.tts import core

    runtime = hermetic.tmp / "i2"
    _touch(runtime / ".venv" / "Scripts" / "python.exe")
    _touch(runtime / ".venv" / "pyvenv.cfg")
    assert core.INDEXTTS2_PYTHON == ".venv/Scripts/python.exe"
    assert core.inspect_runtime_interpreter(runtime, core.INDEXTTS2_PYTHON, "interpreter").kind == "ok"
    _simulate_links(monkeypatch, core, {core.INDEXTTS2_PYTHON})
    assert core.inspect_runtime_interpreter(runtime, core.INDEXTTS2_PYTHON, "interpreter").kind == "link"


def _h3_posix(monkeypatch, runtime: Path, *, symlink: bool) -> None:
    monkeypatch.setattr(local_h3, "os", _PosixOs())
    monkeypatch.setattr(local_h3, "H3_ENV_PYTHON", "env/bin/python")
    if symlink:
        real = Path.is_symlink
        monkeypatch.setattr(
            Path, "is_symlink",
            lambda self: True if self == runtime / "local_runtime" / "env" / "bin" / "python" else real(self),
        )


def test_h3_posix_symlinked_interpreter_with_config_and_target_is_accepted(hermetic, monkeypatch):
    runtime = hermetic.tmp / "h3"
    _touch(runtime / "local_runtime" / "env" / "bin" / "python")
    _touch(runtime / "local_runtime" / "env" / "pyvenv.cfg")
    _h3_posix(monkeypatch, runtime, symlink=True)
    assert local_h3.resolve_h3_interpreter(runtime) == runtime / "local_runtime" / "env" / "bin" / "python"


@pytest.mark.parametrize("defect", ("no_config", "missing_target"))
def test_h3_posix_symlinked_interpreter_defects_are_rejected(hermetic, monkeypatch, defect):
    runtime = hermetic.tmp / "h3"
    (runtime / "local_runtime" / "env" / "bin").mkdir(parents=True)
    if defect != "missing_target":
        _touch(runtime / "local_runtime" / "env" / "bin" / "python")
    if defect != "no_config":
        _touch(runtime / "local_runtime" / "env" / "pyvenv.cfg")
    _h3_posix(monkeypatch, runtime, symlink=True)
    with pytest.raises(FileNotFoundError):
        local_h3.resolve_h3_interpreter(runtime)


def test_h3_posix_regular_interpreter_is_still_accepted_and_missing_one_rejected(hermetic, monkeypatch):
    runtime = hermetic.tmp / "h3"
    _touch(runtime / "local_runtime" / "env" / "bin" / "python")
    _h3_posix(monkeypatch, runtime, symlink=False)
    assert local_h3.resolve_h3_interpreter(runtime).is_file()
    (runtime / "local_runtime" / "env" / "bin" / "python").unlink()
    with pytest.raises(FileNotFoundError):
        local_h3.resolve_h3_interpreter(runtime)


@pytest.mark.skipif(os.name != "nt", reason="Windows behaviour check")
def test_h3_windows_interpreter_resolution_is_unchanged(hermetic):
    runtime = make_h3_runtime(hermetic.tmp / "h3")
    assert local_h3.resolve_h3_interpreter(runtime) == (runtime / "local_runtime/env/Scripts/python.exe").resolve()
    (runtime / "local_runtime/env/Scripts/python.exe").unlink()
    with pytest.raises(FileNotFoundError):
        local_h3.resolve_h3_interpreter(runtime)


# ------------- fix round 4: one shared POSIX venv-interpreter check, same rules for H3 and IndexTTS-2


def test_both_adapters_use_the_one_shared_interpreter_check():
    from orchestrator.adapters.tts import core
    from orchestrator.platform import containment

    assert local_h3.inspect_venv_interpreter is containment.inspect_venv_interpreter
    assert core.inspect_venv_interpreter is containment.inspect_venv_interpreter
    owners = sorted(
        p.relative_to(PACKAGE).as_posix() for p in _python_sources()
        if "pyvenv" in p.read_text(encoding="utf-8-sig")
    )
    assert owners == ["platform/containment.py"], owners  # no second implementation of the venv rule


class _VenvLayout(SimpleNamespace):
    pass


def _venv_layout(adapter: str, base: Path) -> _VenvLayout:
    """Lay out a POSIX-style venv for the adapter; return the paths the rule looks at."""
    venv = base / (".venv" if adapter == "indextts2" else "local_runtime/env")
    return _VenvLayout(
        runtime=base, venv=venv, bin=venv / "bin", leaf=venv / "bin" / "python", cfg=venv / "pyvenv.cfg",
    )


def _interpreter_accepted(adapter: str, layout: _VenvLayout) -> bool:
    if adapter == "indextts2":
        from orchestrator.adapters.tts import core

        return core.inspect_runtime_interpreter(layout.runtime, ".venv/bin/python", "interpreter").kind == "ok"
    try:
        local_h3.resolve_h3_interpreter(layout.runtime)
    except FileNotFoundError:
        return False
    return True


@pytest.fixture
def posix_venv(monkeypatch):
    """Report a POSIX host and let tests declare which absolute paths are symlinks."""
    from orchestrator.adapters.tts import core
    from orchestrator.platform import containment

    links: set[Path] = set()
    monkeypatch.setattr(core, "os", _PosixOs())
    monkeypatch.setattr(local_h3, "os", _PosixOs())
    monkeypatch.setattr(local_h3, "H3_ENV_PYTHON", "env/bin/python")
    real = containment.is_symlink_or_junction
    monkeypatch.setattr(containment, "is_symlink_or_junction", lambda path: Path(path) in links or real(path))
    return links


def _build(adapter: str, base: Path, *, cfg: str = "file", leaf: str = "file") -> _VenvLayout:
    layout = _venv_layout(adapter, base)
    layout.bin.mkdir(parents=True)
    if leaf == "file":
        layout.leaf.write_bytes(b"x")
    elif leaf == "dir":
        layout.leaf.mkdir()
    if cfg == "file":
        layout.cfg.write_bytes(b"home = /usr/bin\n")
    elif cfg == "dir":
        layout.cfg.mkdir()
    return layout


ADAPTERS = ("minimax_h3", "indextts2")


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_shared_rule_accepts_a_plain_leaf_symlink_and_a_regular_interpreter(hermetic, posix_venv, adapter):
    layout = _build(adapter, hermetic.tmp / "rt")
    assert _interpreter_accepted(adapter, layout) is True  # regular interpreter, no links
    posix_venv.add(layout.leaf)
    assert _interpreter_accepted(adapter, layout) is True  # standard venv: only the leaf is linked


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_shared_rule_rejects_a_linked_bin_directory_even_inside_the_runtime(hermetic, posix_venv, adapter):
    layout = _build(adapter, hermetic.tmp / "rt")
    posix_venv.add(layout.bin)  # target stays inside the runtime and the leaf's target is a real file
    assert _interpreter_accepted(adapter, layout) is False
    posix_venv.add(layout.leaf)
    assert _interpreter_accepted(adapter, layout) is False


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_shared_rule_rejects_a_linked_venv_directory(hermetic, posix_venv, adapter):
    layout = _build(adapter, hermetic.tmp / "rt")
    posix_venv.add(layout.venv)
    posix_venv.add(layout.leaf)
    assert _interpreter_accepted(adapter, layout) is False


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("cfg_state", ("link_to_file", "dangling_link", "directory", "missing"))
def test_shared_rule_rejects_a_bad_pyvenv_cfg(hermetic, posix_venv, adapter, cfg_state):
    layout = _build(adapter, hermetic.tmp / "rt", cfg={
        "link_to_file": "file", "dangling_link": "none", "directory": "dir", "missing": "none"}[cfg_state])
    posix_venv.add(layout.leaf)
    if cfg_state in {"link_to_file", "dangling_link"}:
        posix_venv.add(layout.cfg)
    assert _interpreter_accepted(adapter, layout) is False


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_shared_rule_rejects_a_leaf_that_resolves_to_a_directory_or_nothing(hermetic, posix_venv, adapter):
    as_dir = _build(adapter, hermetic.tmp / "dir_rt", leaf="dir")
    posix_venv.add(as_dir.leaf)
    assert _interpreter_accepted(adapter, as_dir) is False
    missing = _build(adapter, hermetic.tmp / "missing_rt", leaf="none")
    posix_venv.add(missing.leaf)
    assert _interpreter_accepted(adapter, missing) is False


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_shared_rule_rejects_a_missing_interpreter_without_links(hermetic, posix_venv, adapter):
    assert _interpreter_accepted(adapter, _build(adapter, hermetic.tmp / "rt", leaf="none")) is False
