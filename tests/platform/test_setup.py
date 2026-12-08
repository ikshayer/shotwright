"""Tests for settings resolution, token persistence, stage detection, and setup wizard."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import orchestrator.api.cli as cli
import orchestrator.platform.doctor as doctor
import orchestrator.platform.settings as settings_mod
import orchestrator.platform.setup as setup_mod
from orchestrator.platform.containment import ContainmentError
from orchestrator.platform.loopback_token import TOKEN_ENV, TokenError
from orchestrator.platform.settings import (
    SETTINGS_ENV,
    BinariesSettings,
    ImageModelSettings,
    Settings,
    SettingsError,
    SetupSettings,
    check_paths_exist,
    default_settings_dir,
    default_settings_path,
    load_settings,
    resolve_settings,
)


class FakeUserEnvBackend:
    """In-memory UserEnvironmentBackend so tests never touch Windows registry or user files."""

    def __init__(self, initial: dict[str, str] | None = None, *, profile_line: str | None = None) -> None:
        self.values: dict[str, str] = dict(initial or {})
        self.set_calls: list[tuple[str, str]] = []
        self.profile_line = profile_line

    def get_user_env(self, name: str) -> str | None:
        return self.values.get(name)

    def set_user_env(self, name: str, value: str) -> str | None:
        self.values[name] = value
        self.set_calls.append((name, value))
        return self.profile_line


def _write_toml(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fast_doctor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent real subprocess probes or 2s loopback socket timeouts during setup unit tests."""
    monkeypatch.setattr(doctor, "_run_bounded", lambda _cmd, _timeout: (1, b""))

    class _FailFastOpener:
        def open(self, *_args: Any, **_kwargs: Any) -> Any:
            raise OSError("test offline loopback")

    monkeypatch.setattr(doctor.urllib.request, "build_opener", lambda *_a, **_kw: _FailFastOpener())


def _isolate_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    isolate_machine: bool = True,
) -> Path:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    appdata = tmp_path / "appdata"
    appdata.mkdir(parents=True, exist_ok=True)
    xdg = tmp_path / "xdg"
    xdg.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv(SETTINGS_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    if isolate_machine:
        empty_pf = tmp_path / "empty_pf"
        empty_local = tmp_path / "empty_localappdata"
        empty_bin = tmp_path / "empty_path"
        empty_bin.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("ProgramFiles", str(empty_pf))
        monkeypatch.delenv("ProgramFiles(x86)", raising=False)
        monkeypatch.setenv("LOCALAPPDATA", str(empty_local))
        monkeypatch.setenv("PATH", str(empty_bin))
        monkeypatch.setattr(setup_mod, "_WINDOWS_BLENDER_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_POSIX_BLENDER_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_WINDOWS_FFMPEG_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_POSIX_FFMPEG_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_WINDOWS_COMFYUI_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_POSIX_COMFYUI_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_WINDOWS_WEIGHTS_FALLBACKS", ())
        monkeypatch.setattr(setup_mod, "_POSIX_WEIGHTS_FALLBACKS", ())
        empty_repo = tmp_path / "empty_repo"
        empty_repo.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(setup_mod, "_DEFAULT_REPO_ROOT", empty_repo)
    return home


def _isolated_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Build a hermetically isolated Settings pointing solely into ``tmp_path``."""
    iso_root = tmp_path / "isolated"
    proj = iso_root / "projects"
    proj.mkdir(parents=True, exist_ok=True)
    binaries_override = dict(overrides.pop("binaries", {}) or {})
    binaries_defaults = {
        "blender_exe": iso_root / "missing-blender.exe",
        "ffmpeg_exe": iso_root / "missing-ffmpeg.exe",
        "ntsc_pipe_exe": iso_root / "missing-ntsc-pipe.exe",
        "comfyui_root": iso_root / "missing-comfyui",
        **binaries_override,
    }
    image_override = dict(overrides.pop("image_models", {}) or {})
    image_defaults = {
        "weights_dir": iso_root / "missing-weights",
        **image_override,
    }
    return Settings(
        project_root=overrides.pop("project_root", proj),
        binaries=binaries_defaults,
        image_models=image_defaults,
        **overrides,
    )


# --- Deliverable 1: settings resolution order & platform paths ---------------------------


def test_default_settings_path_windows_and_posix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = _isolate_env(monkeypatch, tmp_path)

    monkeypatch.setattr(settings_mod, "_is_windows", lambda: True)
    assert default_settings_dir() == tmp_path / "appdata" / "Shotwright"
    assert default_settings_path() == tmp_path / "appdata" / "Shotwright" / "settings.toml"

    monkeypatch.delenv("APPDATA", raising=False)
    assert default_settings_dir() == home / "AppData" / "Roaming" / "Shotwright"

    monkeypatch.setattr(settings_mod, "_is_windows", lambda: False)
    assert default_settings_dir() == tmp_path / "xdg" / "shotwright"
    assert default_settings_path() == tmp_path / "xdg" / "shotwright" / "settings.toml"

    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert default_settings_dir() == home / ".config" / "shotwright"


def test_settings_resolution_order_flag_gt_env_gt_user_gt_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)

    # 4. No file anywhere -> built-in defaults
    r4 = resolve_settings(None, verify_paths=False)
    assert r4.source == "builtin_default"
    assert r4.path is None
    assert r4.settings.server.port == 8765

    # 3. Per-user default file
    user_file = _write_toml(default_settings_path(), "[server]\nport = 19001\n")
    r3 = resolve_settings(None, verify_paths=False)
    assert r3.source == "user_default"
    assert r3.path == user_file
    assert r3.settings.server.port == 19001

    # 2. SHOTWRIGHT_SETTINGS overrides per-user file
    env_file = _write_toml(tmp_path / "env.toml", "[server]\nport = 19002\n")
    monkeypatch.setenv(SETTINGS_ENV, str(env_file))
    r2 = resolve_settings(None, verify_paths=False)
    assert r2.source == "env"
    assert r2.path == env_file
    assert r2.settings.server.port == 19002

    # 1. Explicit --settings flag overrides SHOTWRIGHT_SETTINGS
    flag_file = _write_toml(tmp_path / "flag.toml", "[server]\nport = 19003\n")
    r1 = resolve_settings(flag_file, verify_paths=False)
    assert r1.source == "flag"
    assert r1.path == flag_file
    assert r1.settings.server.port == 19003


def test_missing_env_settings_raises_settings_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    monkeypatch.setenv(SETTINGS_ENV, str(tmp_path / "missing.toml"))
    with pytest.raises(SettingsError):
        resolve_settings(None, verify_paths=False)


def test_skipped_stages_exempt_only_their_paths_from_check_paths_exist(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    settings = Settings(
        project_root=proj,
        binaries={
            "blender_exe": tmp_path / "missing-blender.exe",
            "ffmpeg_exe": tmp_path / "missing-ffmpeg.exe",
            "comfyui_root": tmp_path / "missing-comfy",
        },
        image_models={"weights_dir": tmp_path / "missing-weights"},
        setup={"skipped_stages": ["blender", "ffmpeg", "comfyui"]},
    )
    assert check_paths_exist(settings) == []

    partial = settings.model_copy(update={"setup": SetupSettings(skipped_stages=["blender"])})
    keys = {issue.key for issue in check_paths_exist(partial)}
    assert keys == {"binaries.ffmpeg_exe", "binaries.comfyui_root", "image_models.weights_dir"}


# --- Deliverable 2: token handling ------------------------------------------------------


def test_token_kept_from_process_or_user_env_and_never_echoed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    existing = "a" * 64
    monkeypatch.setenv(TOKEN_ENV, existing)
    backend = FakeUserEnvBackend()

    outcome, token = setup_mod.ensure_loopback_token(backend)
    assert outcome.status == "kept"
    assert outcome.source == "process_env"
    assert token == existing
    assert backend.set_calls == []

    monkeypatch.delenv(TOKEN_ENV, raising=False)
    user_tok = "b" * 64
    backend2 = FakeUserEnvBackend({TOKEN_ENV: user_tok})
    outcome2, token2 = setup_mod.ensure_loopback_token(backend2)
    assert outcome2.status == "kept"
    assert outcome2.source == "user_env"
    assert token2 == user_tok
    assert backend2.set_calls == []


def test_token_generated_written_to_backend_and_never_in_output_or_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    backend = FakeUserEnvBackend()
    target = tmp_path / "cfg" / "settings.toml"

    code, summary = setup_mod.run_setup(
        settings_path=target,
        project_root=tmp_path / "projects",
        non_interactive=True,
        env_backend=backend,
        repo_root=tmp_path / "empty-repo",
        run_probes=False,
    )
    captured = capsys.readouterr()

    assert code == setup_mod.SETUP_EXIT_INCOMPLETE
    assert len(backend.set_calls) == 1
    env_name, generated_token = backend.set_calls[0]
    assert env_name == TOKEN_ENV
    assert len(generated_token) == 64
    assert all(c in "0123456789abcdef" for c in generated_token)

    settings_text = target.read_text(encoding="utf-8")
    summary_text = json.dumps(summary)
    assert generated_token not in captured.out
    assert generated_token not in captured.err
    assert generated_token not in settings_text
    assert generated_token not in summary_text


def test_posix_token_backend_writes_0600_file_and_profile_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chmod_modes: list[int] = []
    real_chmod = os.chmod

    def spy_chmod(path: Any, mode: int) -> None:
        chmod_modes.append(mode)
        real_chmod(path, mode)

    monkeypatch.setattr(setup_mod.os, "chmod", spy_chmod)
    backend = setup_mod.PosixTokenFileBackend(tmp_path / "cfg")
    secret = "c" * 64
    line = backend.set_user_env(TOKEN_ENV, secret)

    assert backend.token_file.read_text(encoding="utf-8").strip() == secret
    assert 0o600 in chmod_modes
    assert line is not None
    assert f"export {TOKEN_ENV}=" in line
    assert str(backend.token_file) in line
    assert secret not in line


def test_invalid_existing_token_rejected_without_echoing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = "bad-secret\nwith-newline"
    monkeypatch.setenv(TOKEN_ENV, bad)
    with pytest.raises(TokenError) as exc:
        setup_mod.ensure_loopback_token(FakeUserEnvBackend())
    assert bad not in str(exc.value)


# --- Pinned weight scanning: size first, sha256 only on size match ----------------------


def test_pinned_weight_scan_checks_size_before_sha256(tmp_path: Path) -> None:
    root = tmp_path / "models"
    (root / "checkpoints").mkdir(parents=True)
    good_bytes = b"exact-payload-123"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    wrong_size_file = root / "checkpoints" / "model.safetensors"
    wrong_size_file.write_bytes(b"short")

    other_root = tmp_path / "models2"
    (other_root / "checkpoints").mkdir(parents=True)
    wrong_hash_same_size = other_root / "checkpoints" / "model.safetensors"
    wrong_hash_same_size.write_bytes(b"wrong-payload-123")

    pin = setup_mod.WeightPinSpec(
        label="test",
        relative_path="checkpoints/model.safetensors",
        sha256=good_sha,
        bytes=len(good_bytes),
    )

    hashed: list[Path] = []

    def spy_hash(path: Path) -> str:
        hashed.append(path)
        return setup_mod.sha256_file(path)

    # Wrong size alone must NOT invoke hasher.
    assert setup_mod.find_matching_pin_file([root], pin, hasher=spy_hash) is None
    assert hashed == []

    # Same size triggers hash and rejects mismatch.
    assert setup_mod.find_matching_pin_file([root, other_root], pin, hasher=spy_hash) is None
    assert hashed == [wrong_hash_same_size]

    # Exact size + exact hash succeeds.
    good_root = tmp_path / "models3"
    (good_root / "checkpoints").mkdir(parents=True)
    good_file = good_root / "checkpoints" / "model.safetensors"
    good_file.write_bytes(good_bytes)
    hashed.clear()
    found = setup_mod.find_matching_pin_file([root, other_root, good_root], pin, hasher=spy_hash)
    assert found == good_file
    assert hashed == [wrong_hash_same_size, good_file]


# --- Stage detection, fake PATH/install dirs, H3/Qwen spike detection -------------------


def _seed_fake_core_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    fake_pf = tmp_path / "ProgramFiles"
    blender_exe = fake_pf / "Blender Foundation" / "Blender 5.2" / "blender.exe"
    blender_exe.parent.mkdir(parents=True)
    blender_exe.write_bytes(b"")
    monkeypatch.setenv("ProgramFiles", str(fake_pf))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)

    bin_dir = tmp_path / "path_bin"
    bin_dir.mkdir()
    ffmpeg_exe = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    ffprobe_exe = bin_dir / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    ffmpeg_exe.write_bytes(b"")
    ffprobe_exe.write_bytes(b"")
    monkeypatch.setenv("PATH", str(bin_dir))

    comfy_root = tmp_path / "ComfyUI_portable"
    (comfy_root / "python_embeded").mkdir(parents=True)
    (comfy_root / "python_embeded" / "python.exe").write_bytes(b"")
    weights_dir = comfy_root / "ComfyUI" / "models"
    for pin in setup_mod.PROFILES["z_image_realgen"].pins:
        target = weights_dir / pin.category / pin.file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub-weight")

    def fake_run_bounded(command: list[str], timeout: float) -> tuple[int, bytes]:
        exe = Path(command[0]).name.lower()
        if "blender" in exe:
            return 0, b"Blender 5.2.0\n"
        if "ffmpeg" in exe:
            return 0, b"ffmpeg version 8.1.1-full_build\n"
        if "ffprobe" in exe:
            return 0, b"ffprobe version 8.1.1-full_build\n"
        return 1, b""

    monkeypatch.setattr(doctor, "_run_bounded", fake_run_bounded)
    return {
        "blender_exe": blender_exe,
        "ffmpeg_exe": ffmpeg_exe,
        "comfyui_root": comfy_root,
        "weights_dir": weights_dir,
    }


def test_stage_detection_finds_fake_path_install_dirs_and_spike_runtimes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    tools = _seed_fake_core_tools(monkeypatch, tmp_path)
    # Even if the built-in default fallback path exists on disk (as D:\Blender\blender.exe
    # does on the reference machine), a discovered Program Files / PATH install must win,
    # and a non-existent default must not appear in candidates at all.
    fake_fallback_blender = tmp_path / "fallback" / "blender.exe"
    fake_fallback_blender.parent.mkdir(parents=True)
    fake_fallback_blender.write_bytes(b"")
    monkeypatch.setattr(
        BinariesSettings.model_fields["blender_exe"], "default", fake_fallback_blender
    )
    monkeypatch.setattr(setup_mod, "_WINDOWS_BLENDER_FALLBACKS", (fake_fallback_blender,))
    monkeypatch.setattr(
        setup_mod,
        "_common_comfyui_candidates",
        lambda settings, **_kw: [tools["comfyui_root"]],
    )

    # Absent H3 & Qwen report unrelocatable note; present repo-relative runtime reports found.
    repo = tmp_path / "repo"
    repo.mkdir()
    ctx_missing = setup_mod.SetupContext(
        settings=_isolated_settings(tmp_path, binaries={"blender_exe": fake_fallback_blender}),
        repo_root=repo,
        run_probes=True,
        hasher=lambda p: next(
            pin.sha256
            for pin in setup_mod.PROFILES["z_image_realgen"].pins
            if pin.file_name == p.name
        ),
    )
    assert setup_mod.STAGE_BY_ID["blender"].detect_fn(ctx_missing).value == tools["blender_exe"].resolve()
    assert setup_mod.STAGE_BY_ID["ffmpeg"].detect_fn(ctx_missing).value == tools["ffmpeg_exe"].resolve()
    assert setup_mod.STAGE_BY_ID["comfyui"].detect_fn(ctx_missing).value["comfyui_root"] == tools["comfyui_root"].resolve()
    assert setup_mod.STAGE_BY_ID["minimax_h3"].detect_fn(ctx_missing) is None
    assert setup_mod.STAGE_BY_ID["qwen_review"].detect_fn(ctx_missing) is None

    # Non-existent built-in defaults must never be returned as candidates.
    missing_settings = _isolated_settings(tmp_path)
    monkeypatch.setattr(setup_mod, "_WINDOWS_BLENDER_FALLBACKS", (tmp_path / "missing-fallback.exe",))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "empty-pf"))
    assert setup_mod._common_blender_candidates(missing_settings) == []

    # Populate repo-relative H3 & Qwen runtimes
    h3_base = repo / "spikes" / "22_minimax_h3_workflows"
    (h3_base / "_work" / "local_runtime").mkdir(parents=True)
    (h3_base / "LOCAL_MODEL_CATALOG.json").write_text("{}", encoding="utf-8")

    qwen_base = repo / "spikes" / "23_joint_av_analyzer"
    qwen_py = qwen_base / "_work" / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    qwen_py.parent.mkdir(parents=True)
    qwen_py.write_bytes(b"")
    (qwen_base / "_work" / "model").mkdir(parents=True)
    (qwen_base / "analyze.py").write_text("", encoding="utf-8")

    assert setup_mod.STAGE_BY_ID["minimax_h3"].detect_fn(ctx_missing) is not None
    assert setup_mod.STAGE_BY_ID["qwen_review"].detect_fn(ctx_missing) is not None


# --- Wizard via Click CliRunner, non-interactive flags/answers, backup, atomic write -----


def test_interactive_wizard_via_cli_runner_point_reask_and_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    tools = _seed_fake_core_tools(monkeypatch, tmp_path)
    monkeypatch.setattr(
        doctor.urllib.request,
        "build_opener",
        lambda *_a, **_kw: type("_Fail", (), {"open": lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("offline"))})(),
    )
    monkeypatch.setenv(TOKEN_ENV, "d" * 64)

    # Make auto-detect miss blender so we exercise point -> invalid -> re-ask -> valid!
    monkeypatch.setattr(setup_mod, "_common_blender_candidates", lambda s, **_kw: [])
    monkeypatch.setattr(setup_mod, "_common_comfyui_candidates", lambda s, **_kw: [tools["comfyui_root"]])

    # Also seed valid sha256 matching stub files for image weights
    real_sha256 = setup_mod.sha256_file
    monkeypatch.setattr(
        setup_mod,
        "sha256_file",
        lambda p: next(
            (pin.sha256 for pin in setup_mod.PROFILES["z_image_realgen"].pins if pin.file_name == p.name),
            None,
        ) or real_sha256(p),
    )

    target_settings = tmp_path / "user_cfg" / "settings.toml"
    proj_dir = tmp_path / "my_projects"
    bad_blender = tmp_path / "not-blender.exe"

    # Inputs:
    # 1. project root
    # 2. blender: "point" -> bad path (re-ask) -> good path
    # 3. ffmpeg: "found" (default)
    # 4. comfyui: "found"
    # 5-12. remaining optional stages: "skip" (8 stages)
    responses = "\n".join([
        str(proj_dir),
        "point",
        str(bad_blender),
        str(tools["blender_exe"]),
        "found",
        "found",
        *(["skip"] * 9),
    ]) + "\n"

    result = CliRunner().invoke(
        cli.app,
        ["setup", "--settings", str(target_settings)],
        input=responses,
    )
    assert result.exit_code == 0, result.output
    assert "Invalid path" in result.output
    assert "not yet installable or relocatable; skip" in result.output
    assert '"SHOTWRIGHT_TOKEN": "${SHOTWRIGHT_TOKEN}"' in result.output
    assert proj_dir.is_dir()

    loaded = load_settings(target_settings)
    assert loaded.project_root == proj_dir.resolve()
    assert loaded.binaries.blender_exe == tools["blender_exe"].resolve()
    assert loaded.binaries.ffmpeg_exe == tools["ffmpeg_exe"].resolve()
    assert loaded.binaries.comfyui_root == tools["comfyui_root"].resolve()
    assert "qwen_review" in loaded.setup.skipped_stages
    assert "ntsc_pipe" in loaded.setup.skipped_stages
    assert loaded.trellis.enabled is False


def test_non_interactive_answers_flags_idempotent_rerun_and_backup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    tools = _seed_fake_core_tools(monkeypatch, tmp_path)
    monkeypatch.setattr(
        doctor.urllib.request,
        "build_opener",
        lambda *_a, **_kw: type("_Fail", (), {"open": lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("offline"))})(),
    )
    monkeypatch.setenv(TOKEN_ENV, "e" * 64)
    monkeypatch.setattr(setup_mod, "_common_comfyui_candidates", lambda s, **_kw: [tools["comfyui_root"]])
    real_sha256 = setup_mod.sha256_file
    monkeypatch.setattr(
        setup_mod,
        "sha256_file",
        lambda p: next(
            (pin.sha256 for pin in setup_mod.PROFILES["z_image_realgen"].pins if pin.file_name == p.name),
            None,
        ) or real_sha256(p),
    )

    target_settings = tmp_path / "cfg" / "settings.toml"
    proj_dir = tmp_path / "proj"

    answers_json = tmp_path / "answers.json"
    answers_json.write_text(
        json.dumps({
            "project_root": str(proj_dir),
            "stages": {
                "blender": str(tools["blender_exe"]),
                "ffmpeg": str(tools["ffmpeg_exe"]),
                "comfyui": {
                    "comfyui_root": str(tools["comfyui_root"]),
                    "weights_dir": str(tools["weights_dir"]),
                },
            },
            "skip": ["qwen_review", "ntsc_pipe"],
        }),
        encoding="utf-8",
    )

    first = CliRunner().invoke(
        cli.app,
        ["setup", "--non-interactive", "--answers", str(answers_json), "--settings", str(target_settings), "--json"],
    )
    assert first.exit_code == 0, first.output
    payload1 = json.loads(first.output)
    assert payload1["status"] == "complete"
    assert payload1["exit_code"] == 0
    assert payload1["backup_path"] is None
    assert payload1["mcp_config"]["mcpServers"]["shotwright"]["env"] == {"SHOTWRIGHT_TOKEN": "${SHOTWRIGHT_TOKEN}"}

    # Re-run idempotently without --answers; creates timestamped backup and keeps ready stages.
    second = CliRunner().invoke(
        cli.app,
        ["setup", "--non-interactive", "--settings", str(target_settings), "--json"],
    )
    assert second.exit_code == 0, second.output
    payload2 = json.loads(second.output)
    assert payload2["status"] == "complete"
    assert payload2["backup_path"] is not None
    assert Path(payload2["backup_path"]).is_file()
    assert Path(payload2["backup_path"]).name.startswith("settings.toml.bak.")
    # Verify written file is valid TOML and has no leftover temp files.
    parsed = tomllib.loads(target_settings.read_text(encoding="utf-8"))
    assert parsed["binaries"]["blender_exe"] == str(tools["blender_exe"].resolve())
    assert not any(p.name.endswith(".tmp") for p in target_settings.parent.iterdir())


def test_non_interactive_incomplete_and_failed_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "f" * 64)
    target_settings = tmp_path / "cfg" / "settings.toml"

    # Unresolved core stages -> incomplete (exit code 3), still valid settings.toml
    incomplete = CliRunner().invoke(
        cli.app,
        [
            "setup",
            "--non-interactive",
            "--project-root",
            str(tmp_path / "p"),
            "--settings",
            str(target_settings),
            "--skip",
            "blender",
            "--json",
        ],
    )
    assert incomplete.exit_code == setup_mod.SETUP_EXIT_INCOMPLETE
    body = json.loads(incomplete.output)
    assert body["status"] == "incomplete"
    assert body["exit_code"] == 3
    loaded = load_settings(target_settings)
    assert "blender" in loaded.setup.skipped_stages

    # Invalid explicit --stage path -> failed (exit code 1)
    failed = CliRunner().invoke(
        cli.app,
        [
            "setup",
            "--non-interactive",
            "--settings",
            str(target_settings),
            "--stage",
            f"blender={tmp_path / 'does-not-exist.exe'}",
            "--json",
        ],
    )
    assert failed.exit_code == setup_mod.SETUP_EXIT_FAILED


# --- Regression tests for Findings A, B, D, J, K, L, M, N -------------------------------


def test_import_setup_in_fresh_subprocess_without_api_dependency() -> None:
    """Finding A: importing orchestrator.platform.setup must succeed without circularly importing api."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, orchestrator.platform.setup as s; assert 'orchestrator.api' not in sys.modules; print(len(s.STAGE_REGISTRY))",
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert int(proc.stdout.strip()) == len(setup_mod.STAGE_REGISTRY)


def test_setup_status_freesound_is_strictly_readonly_and_creates_no_lock_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding B: setup_status never acquires _TokenFileLock or writes files under token_dir."""
    home = _isolate_env(monkeypatch, tmp_path)
    token_dir = home / "freesound_cfg"
    token_dir.mkdir(parents=True)
    token_file = token_dir / "freesound_token.json"
    token_file.write_text(
        json.dumps({
            "schema_version": 1,
            "access_token": "tok-access",
            "refresh_token": "tok-refresh",
            "expires_at": 2_000_000_000.0,
            "scope": "read",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("FS_ID", "cid")
    monkeypatch.setenv("FS_SECRET", "csecret")

    settings = _isolated_settings(
        tmp_path,
        credentials={"freesound_client_id": "FS_ID", "freesound_client_secret": "FS_SECRET"},
        freesound={
            "enabled": True,
            "api_terms_basis": "non_commercial",
            "token_file": token_file,
        },
    )

    before_files = sorted(p.name for p in token_dir.rglob("*"))
    status = setup_mod.get_setup_status(settings, repo_root=tmp_path)
    after_files = sorted(p.name for p in token_dir.rglob("*"))
    assert before_files == ["freesound_token.json"]
    assert after_files == ["freesound_token.json"]
    fs_row = next(row for row in status["stages"] if row["stage"] == "freesound")
    assert fs_row["status"] == "ready"

    # Torn / unparseable JSON is reported misconfigured without writing any .lock file.
    token_file.write_text("{torn", encoding="utf-8")
    status_torn = setup_mod.get_setup_status(settings, repo_root=tmp_path)
    assert sorted(p.name for p in token_dir.rglob("*")) == ["freesound_token.json"]
    fs_torn = next(row for row in status_torn["stages"] if row["stage"] == "freesound")
    assert fs_torn["status"] == "misconfigured"
    assert "cannot confirm" in fs_torn["reason"].lower()

    # Doctor keeps its existing locked check behaviour.
    doc_check = doctor.check_freesound(settings)
    assert doc_check["status"] == "blocked"
    assert (token_dir / "freesound_token.json.lock").is_file()


def test_setup_writes_route_through_containment_and_reject_symlinks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding D: settings, backups, POSIX token file, and project_root use containment."""
    _isolate_env(monkeypatch, tmp_path)
    target_dir = tmp_path / "cfg"
    target_dir.mkdir()
    real_target = tmp_path / "outside.toml"
    real_target.write_text("", encoding="utf-8")

    # Symlink settings file (or symlink dir) is rejected via ContainmentError.
    link_target = target_dir / "settings.toml"
    try:
        link_target.symlink_to(real_target)
    except OSError:
        # Windows without Developer Mode / symlink privilege: test file-as-dir containment instead.
        file_as_dir = tmp_path / "not_a_dir"
        file_as_dir.write_text("x", encoding="utf-8")
        with pytest.raises(ContainmentError):
            setup_mod.write_settings_atomically(_isolated_settings(tmp_path), file_as_dir / "settings.toml")
        with pytest.raises(ContainmentError):
            setup_mod.PosixTokenFileBackend(file_as_dir).set_user_env(TOKEN_ENV, "a" * 64)
    else:
        with pytest.raises(ContainmentError):
            setup_mod.write_settings_atomically(_isolated_settings(tmp_path), link_target)

    # Reserved Windows device name in settings filename is rejected by ProjectRoot containment.
    with pytest.raises(ContainmentError):
        setup_mod.write_settings_atomically(_isolated_settings(tmp_path), target_dir / "CON")


def test_windows_registry_backend_broadcast_failure_warns_and_uses_pointer_sized_argtypes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding J: SendMessageTimeoutW uses pointer-sized argtypes and reports failed broadcast as warning."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    import builtins
    import ctypes
    from ctypes import wintypes

    # 1. Verify argtypes/restype and return handling using a fake WinDLL (never calls real user32).
    captured: dict[str, Any] = {}

    class _FakeSendTimeout:
        argtypes: Any = None
        restype: Any = None

        def __call__(self, *args: Any) -> int:
            captured["args"] = args
            captured["argtypes"] = self.argtypes
            captured["restype"] = self.restype
            return 0  # simulate broadcast failure

    fake_fn = _FakeSendTimeout()

    class _FakeUser32:
        SendMessageTimeoutW = fake_fn

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: _FakeUser32(), raising=False)
    assert setup_mod._broadcast_setting_change() is False
    assert captured["argtypes"][-1] == ctypes.POINTER(ctypes.c_size_t)
    assert captured["restype"] == wintypes.LPARAM

    # 2. Verify WindowsRegistryEnvironmentBackend records warning and run_setup surfaces it.
    reg_store: dict[str, str] = {}

    class _FakeKey:
        def __enter__(self) -> _FakeKey:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    fake_winreg = type("_FakeWinreg", (), {
        "HKEY_CURRENT_USER": object(),
        "KEY_READ": 1,
        "KEY_SET_VALUE": 2,
        "REG_SZ": 1,
        "OpenKey": staticmethod(lambda *_a: (_ for _ in ()).throw(FileNotFoundError()) if TOKEN_ENV not in reg_store else _FakeKey()),
        "QueryValueEx": staticmethod(lambda _k, name: (reg_store[name], 1)),
        "CreateKeyEx": staticmethod(lambda *_a: _FakeKey()),
        "SetValueEx": staticmethod(lambda _k, name, _r, _t, val: reg_store.__setitem__(name, val)),
    })()

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "winreg":
            return fake_winreg
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    backend = setup_mod.WindowsRegistryEnvironmentBackend(broadcast_fn=lambda: False)
    target = tmp_path / "cfg" / "settings.toml"
    echoed: list[str] = []
    _code, summary = setup_mod.run_setup(
        settings_path=target,
        project_root=tmp_path / "projects",
        non_interactive=True,
        env_backend=backend,
        repo_root=tmp_path / "empty-repo",
        run_probes=False,
        echo=echoed.append,
    )
    assert TOKEN_ENV in reg_store
    assert "warning" in summary["token"]
    assert "sign-out" in summary["token"]["warning"].lower()
    assert any("warning:" in line.lower() and "sign-out" in line.lower() for line in echoed)


def test_pinned_weights_require_size_then_sha256_for_comfyui_and_stable_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding K: right name wrong size, and right size wrong hash, are both rejected."""
    _isolate_env(monkeypatch, tmp_path)
    good_img = b"img-pin-exact"
    good_img_sha = hashlib.sha256(good_img).hexdigest()
    good_ckpt = b"ckpt-exact-1"
    good_ckpt_sha = hashlib.sha256(good_ckpt).hexdigest()
    good_enc = b"enc-exact-12"
    good_enc_sha = hashlib.sha256(good_enc).hexdigest()

    fake_img_pin = setup_mod.WeightPinSpec(
        label="diffusion_models/tiny.safetensors",
        relative_path="diffusion_models/tiny.safetensors",
        sha256=good_img_sha,
        bytes=len(good_img),
    )
    fake_ckpt_pin = setup_mod.WeightPinSpec(
        label="stable_audio_3_medium.safetensors",
        relative_path="checkpoints/stable_audio_3_medium.safetensors",
        sha256=good_ckpt_sha,
        bytes=len(good_ckpt),
    )
    fake_enc_pin = setup_mod.WeightPinSpec(
        label="t5gemma_b_b_ul2.safetensors",
        relative_path="text_encoders/t5gemma_b_b_ul2.safetensors",
        sha256=good_enc_sha,
        bytes=len(good_enc),
    )
    monkeypatch.setattr(setup_mod, "_image_pin_specs", lambda _s: [fake_img_pin])
    monkeypatch.setattr(setup_mod, "_stable_audio_pins", lambda: (fake_ckpt_pin, fake_enc_pin))

    comfy_root = tmp_path / "ComfyUI_portable"
    (comfy_root / "python_embeded").mkdir(parents=True)
    (comfy_root / "python_embeded" / "python.exe").write_bytes(b"")
    monkeypatch.setattr(setup_mod, "_common_comfyui_candidates", lambda _s, **_kw: [comfy_root])

    hashed: list[Path] = []

    def spy_hash(path: Path) -> str:
        hashed.append(path)
        return setup_mod.sha256_file(path)

    # 1. Right name, wrong size -> rejected without calling hasher.
    w_wrong_size = comfy_root / "ComfyUI" / "models" / "diffusion_models" / "tiny.safetensors"
    w_wrong_size.parent.mkdir(parents=True)
    w_wrong_size.write_bytes(b"short")
    sa_ckpt = tmp_path / "sa" / "checkpoints" / "stable_audio_3_medium.safetensors"
    sa_enc = tmp_path / "sa" / "text_encoders" / "t5gemma_b_b_ul2.safetensors"
    sa_ckpt.parent.mkdir(parents=True)
    sa_enc.parent.mkdir(parents=True)
    sa_ckpt.write_bytes(b"bad")
    sa_enc.write_bytes(b"bad")

    ctx_wrong_size = setup_mod.SetupContext(
        settings=_isolated_settings(
            tmp_path,
            stable_audio={"checkpoint_path": sa_ckpt, "text_encoder_path": sa_enc},
        ),
        repo_root=tmp_path,
        run_probes=False,
        hasher=spy_hash,
        extra_roots=(tmp_path / "sa",),
    )
    assert setup_mod._detect_comfyui(ctx_wrong_size) is None
    assert not setup_mod._validate_comfyui(
        ctx_wrong_size, {"comfyui_root": comfy_root, "weights_dir": comfy_root / "ComfyUI" / "models"}
    ).ok
    assert setup_mod._detect_stable_audio(ctx_wrong_size) is None
    assert not setup_mod._validate_stable_audio(ctx_wrong_size, tmp_path / "sa").ok
    assert hashed == []

    # 2. Right name, right size, wrong hash -> hasher runs and rejects.
    w_wrong_size.write_bytes(b"wrong-pin-ext")
    assert len(w_wrong_size.read_bytes()) == len(good_img)
    sa_ckpt.write_bytes(b"wrong-ckpt-1")
    sa_enc.write_bytes(b"wrong-enc-12")
    assert len(sa_ckpt.read_bytes()) == len(good_ckpt)
    assert len(sa_enc.read_bytes()) == len(good_enc)

    assert setup_mod._detect_comfyui(ctx_wrong_size) is None
    assert not setup_mod._validate_comfyui(
        ctx_wrong_size, {"comfyui_root": comfy_root, "weights_dir": comfy_root / "ComfyUI" / "models"}
    ).ok
    assert setup_mod._detect_stable_audio(ctx_wrong_size) is None
    assert not setup_mod._validate_stable_audio(
        ctx_wrong_size, {"checkpoint_path": sa_ckpt, "text_encoder_path": sa_enc}
    ).ok
    assert hashed

    # 3. Right name, right size, right hash -> accepted.
    w_wrong_size.write_bytes(good_img)
    sa_ckpt.write_bytes(good_ckpt)
    sa_enc.write_bytes(good_enc)
    assert setup_mod._detect_comfyui(ctx_wrong_size) is not None
    assert setup_mod._validate_comfyui(
        ctx_wrong_size, {"comfyui_root": comfy_root, "weights_dir": comfy_root / "ComfyUI" / "models"}
    ).ok
    assert setup_mod._detect_stable_audio(ctx_wrong_size) is not None
    assert setup_mod._validate_stable_audio(
        ctx_wrong_size, {"checkpoint_path": sa_ckpt, "text_encoder_path": sa_enc}
    ).ok


def test_optional_stages_without_reservations_not_reported_ready_in_wizard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding L: Stable Audio, MiniMax H3, IndexTTS-2 missing reservations never report ready/pointed."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "a" * 64)

    repo = tmp_path / "repo"
    # Populate H3 runtime
    h3_base = repo / "spikes" / "22_minimax_h3_workflows"
    (h3_base / "_work" / "local_runtime").mkdir(parents=True)
    (h3_base / "LOCAL_MODEL_CATALOG.json").write_text("{}", encoding="utf-8")
    # Populate IndexTTS-2 runtime + config + tiny fake weight pin + commit
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.indextts2 as indextts2_mod
    from orchestrator.adapters.tts.core import (
        INDEXTTS2_CHECKPOINTS,
        INDEXTTS2_COMMIT,
        INDEXTTS2_CONFIG,
        INDEXTTS2_PYTHON,
        INDEXTTS2_REPOSITORY,
    )

    (repo / INDEXTTS2_PYTHON).parent.mkdir(parents=True)
    (repo / INDEXTTS2_PYTHON).write_bytes(b"")
    (repo / INDEXTTS2_CONFIG).parent.mkdir(parents=True, exist_ok=True)
    it2_cfg_data = b"{}"
    (repo / INDEXTTS2_CONFIG).write_bytes(it2_cfg_data)
    it2_gpt_data = b"gpt-weights"
    (repo / INDEXTTS2_CHECKPOINTS / "gpt.pth").write_bytes(it2_gpt_data)
    git_dir = repo / INDEXTTS2_REPOSITORY / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text(f"{INDEXTTS2_COMMIT}\n", encoding="utf-8")
    monkeypatch.setattr(
        indextts2_mod,
        "INDEXTTS2_WEIGHT_PINS",
        (
            tts_core.IndexTTS2WeightPin(
                path="gpt.pth",
                size=len(it2_gpt_data),
                sha256=hashlib.sha256(it2_gpt_data).hexdigest(),
                source="test:gpt.pth",
            ),
        ),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_CONFIG_SHA256", hashlib.sha256(it2_cfg_data).hexdigest())
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ())

    # Populate Stable Audio weights with tiny fake pins
    sa_root = tmp_path / "sa_weights"
    ckpt = sa_root / "checkpoints" / "stable_audio_3_medium.safetensors"
    enc = sa_root / "text_encoders" / "t5gemma_b_b_ul2.safetensors"
    ckpt.parent.mkdir(parents=True)
    enc.parent.mkdir(parents=True)
    ckpt_data, enc_data = b"sa-ckpt", b"sa-enc"
    ckpt.write_bytes(ckpt_data)
    enc.write_bytes(enc_data)
    monkeypatch.setattr(
        setup_mod,
        "_stable_audio_pins",
        lambda: (
            setup_mod.WeightPinSpec("ckpt", "checkpoints/stable_audio_3_medium.safetensors", hashlib.sha256(ckpt_data).hexdigest(), len(ckpt_data)),
            setup_mod.WeightPinSpec("enc", "text_encoders/t5gemma_b_b_ul2.safetensors", hashlib.sha256(enc_data).hexdigest(), len(enc_data)),
        ),
    )

    target = tmp_path / "cfg" / "settings.toml"
    _code, summary = setup_mod.run_setup(
        settings_path=target,
        project_root=tmp_path / "projects",
        non_interactive=True,
        stage_flags=(f"stable_audio={sa_root}",),
        accept_found=True,
        repo_root=repo,
        run_probes=False,
    )
    by_stage = {row["stage"]: row for row in summary["stages"]}
    assert by_stage["stable_audio"]["status"] == "misconfigured"
    assert by_stage["stable_audio"]["next_action"] != "None."
    assert "required_vram_gb" in by_stage["stable_audio"]["next_action"]

    assert by_stage["minimax_h3"]["status"] == "skipped"
    assert by_stage["minimax_h3"]["next_action"] != "None."
    assert "reservations" in by_stage["minimax_h3"]["next_action"]

    assert by_stage["indextts2"]["status"] == "skipped"
    assert by_stage["indextts2"]["next_action"] != "None."
    assert "reservations" in by_stage["indextts2"]["next_action"]

    loaded = load_settings(target, verify_paths=False)
    assert loaded.stable_audio.enabled is False
    assert loaded.minimax_h3.enabled is False
    assert loaded.indextts2.enabled is False


def test_relative_settings_path_resolves_to_absolute_in_snippet_and_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding M: relative --settings resolves to absolute before writing and building snippet."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "b" * 64)
    monkeypatch.chdir(tmp_path)

    res = CliRunner().invoke(
        cli.app,
        [
            "setup",
            "--non-interactive",
            "--project-root",
            str(tmp_path / "proj"),
            "--settings",
            "config/settings.toml",
            "--json",
        ],
    )
    assert res.exit_code == setup_mod.SETUP_EXIT_INCOMPLETE, res.output
    payload = json.loads(res.output)
    expected_abs = (tmp_path / "config" / "settings.toml").resolve()
    assert payload["settings_path"] == str(expected_abs)
    assert Path(payload["settings_path"]).is_absolute()
    mcp_args = payload["mcp_config"]["mcpServers"]["shotwright"]["args"]
    assert mcp_args == ["--settings", str(expected_abs)]
    assert Path(mcp_args[1]).is_absolute()
    assert expected_abs.is_file()


def test_pydantic_default_weights_dir_not_treated_as_explicitly_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding N: model_search_roots checks model field default, not a separately imported constant."""
    _isolate_env(monkeypatch, tmp_path)
    default_dir = tmp_path / "pydantic_default_weights"
    default_dir.mkdir()
    custom_root = tmp_path / "explicit_model_root"
    custom_root.mkdir()
    monkeypatch.setattr(ImageModelSettings.model_fields["weights_dir"], "default", default_dir)

    s = _isolated_settings(
        tmp_path,
        image_models={"weights_dir": default_dir},
        models={"model_roots": [custom_root]},
    )
    ctx = setup_mod.SetupContext(settings=s, prefer_configured=False)
    # Since weights_dir equals the Pydantic field default and prefer_configured is False,
    # it must not be promoted ahead of explicit models.model_roots.
    assert ctx.model_search_roots() == [custom_root]


# --- Regression tests for Round-2 Findings 3 and 4 --------------------------------------


def _make_symlink_or_junction_dir(link: Path, target: Path) -> bool:
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        if os.name != "nt":
            return False
    res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, check=False)
    return res.returncode == 0


def test_run_setup_and_cli_reject_settings_symlink_and_junction_before_backup_or_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding 3: run_setup and CLI reject symlink/junction settings targets before backup/write."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "a" * 64)

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "target.toml"
    outside_file.write_text("# sentinel target\n", encoding="utf-8")
    outside_settings = outside_dir / "settings.toml"
    outside_settings.write_text("# sentinel dir target\n", encoding="utf-8")

    # 1. File symlink (or deterministic symlink-check simulation if OS blocks symlink creation).
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    link_file = cfg_dir / "settings.toml"
    try:
        link_file.symlink_to(outside_file)
        created_file_link = True
    except OSError:
        created_file_link = False

    if created_file_link:
        with pytest.raises(ContainmentError):
            setup_mod.run_setup(
                settings_path=link_file,
                project_root=tmp_path / "proj",
                non_interactive=True,
                repo_root=tmp_path / "empty-repo",
                run_probes=False,
            )
        cli_res = CliRunner().invoke(
            cli.app,
            ["setup", "--non-interactive", "--project-root", str(tmp_path / "proj"), "--settings", str(link_file)],
        )
        assert cli_res.exit_code == setup_mod.SETUP_EXIT_FAILED
        assert outside_file.read_text(encoding="utf-8") == "# sentinel target\n"
        assert not [p for p in outside_dir.iterdir() if ".bak." in p.name]
        assert not [p for p in cfg_dir.iterdir() if ".bak." in p.name]

    # 2. Linked parent directory (NTFS junction on Windows or symlink).
    junction_parent = tmp_path / "linked_cfg_dir"
    if _make_symlink_or_junction_dir(junction_parent, outside_dir):
        linked_settings = junction_parent / "settings.toml"
        with pytest.raises(ContainmentError):
            setup_mod.run_setup(
                settings_path=linked_settings,
                project_root=tmp_path / "proj",
                non_interactive=True,
                repo_root=tmp_path / "empty-repo",
                run_probes=False,
            )
        cli_junc = CliRunner().invoke(
            cli.app,
            ["setup", "--non-interactive", "--project-root", str(tmp_path / "proj"), "--settings", str(linked_settings)],
        )
        assert cli_junc.exit_code == setup_mod.SETUP_EXIT_FAILED
        assert outside_settings.read_text(encoding="utf-8") == "# sentinel dir target\n"
        assert not [p for p in outside_dir.iterdir() if ".bak." in p.name]

    # 3. Always exercise run_setup's pre-resolve guard even if OS denied symlink/junction creation.
    guarded_dir = tmp_path / "guarded"
    guarded_dir.mkdir()
    guarded_settings = guarded_dir / "settings.toml"
    guarded_settings.write_text("# sentinel guarded\n", encoding="utf-8")
    monkeypatch.setattr(
        setup_mod,
        "is_symlink_or_junction",
        lambda p: p == guarded_settings,
    )
    with pytest.raises(ContainmentError):
        setup_mod.run_setup(
            settings_path=guarded_settings,
            project_root=tmp_path / "proj",
            non_interactive=True,
            repo_root=tmp_path / "empty-repo",
            run_probes=False,
        )
    assert guarded_settings.read_text(encoding="utf-8") == "# sentinel guarded\n"
    assert not [p for p in guarded_dir.iterdir() if ".bak." in p.name]


def test_trellis_and_matfuse_require_explicit_reservations_in_both_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding 4: TRELLIS and MatFuse must not invent admission reservations unless accepted."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "c" * 64)

    # Seed tiny fake TRELLIS and MatFuse installs with fake pins.
    trellis_root = tmp_path / "trellis_comfy"
    trellis_py = trellis_root / "python_embeded" / "python.exe"
    trellis_py.parent.mkdir(parents=True)
    trellis_py.write_bytes(b"")
    trellis_pin_bytes = b"trellis-pin"
    trellis_pin_sha = hashlib.sha256(trellis_pin_bytes).hexdigest()
    trellis_model_file = trellis_root / "ComfyUI" / "models" / "Trellis2" / "model.gguf"
    trellis_model_file.parent.mkdir(parents=True)
    trellis_model_file.write_bytes(trellis_pin_bytes)
    bria_bytes = b"bria-pin"
    bria_file = tmp_path / "bria.onnx"
    bria_file.write_bytes(bria_bytes)

    matfuse_py = tmp_path / "matfuse_py" / "python.exe"
    matfuse_py.parent.mkdir(parents=True)
    matfuse_py.write_bytes(b"")
    matfuse_model_dir = tmp_path / "matfuse_models"
    matfuse_clip_dir = tmp_path / "matfuse_clip"
    matfuse_model_file = matfuse_model_dir / "matfuse.safetensors"
    matfuse_clip_file = matfuse_clip_dir / "clip.safetensors"
    matfuse_model_file.parent.mkdir(parents=True)
    matfuse_clip_file.parent.mkdir(parents=True)
    mf_bytes = b"mf-pin"
    clip_bytes = b"clip-pin"
    matfuse_model_file.write_bytes(mf_bytes)
    matfuse_clip_file.write_bytes(clip_bytes)

    monkeypatch.setattr(
        setup_mod,
        "_trellis_model_pins",
        lambda: [setup_mod.WeightPinSpec("t", "model.gguf", trellis_pin_sha, len(trellis_pin_bytes))],
    )
    monkeypatch.setattr(
        setup_mod,
        "_trellis_bria_pin",
        lambda: setup_mod.WeightPinSpec("bria", "bria.onnx", hashlib.sha256(bria_bytes).hexdigest(), len(bria_bytes)),
    )
    monkeypatch.setattr(
        setup_mod,
        "_matfuse_model_pins",
        lambda: [setup_mod.WeightPinSpec("mf", "matfuse.safetensors", hashlib.sha256(mf_bytes).hexdigest(), len(mf_bytes))],
    )
    monkeypatch.setattr(
        setup_mod,
        "_matfuse_clip_pins",
        lambda: [setup_mod.WeightPinSpec("clip", "clip.safetensors", hashlib.sha256(clip_bytes).hexdigest(), len(clip_bytes))],
    )
    monkeypatch.setattr(
        doctor,
        "check_trellis",
        lambda s, run_probe=True: {
            "name": "trellis",
            "status": "ready" if (s.trellis.comfyui_root and s.trellis.rembg_model_path) else "blocked",
            "message": "TRELLIS ok",
            "missing": [] if (s.trellis.comfyui_root and s.trellis.rembg_model_path) else ["missing"],
        },
    )
    monkeypatch.setattr(
        doctor,
        "check_matfuse",
        lambda s, run_probe=True: {
            "name": "matfuse",
            "status": "ready" if (s.matfuse.model_dir and s.matfuse.clip_dir and s.matfuse.python_exe) else "blocked",
            "message": "MatFuse ok",
            "missing": [] if (s.matfuse.model_dir and s.matfuse.clip_dir and s.matfuse.python_exe) else ["missing"],
        },
    )

    # 1. Pure apply_fn must leave reservations unset and enabled=False.
    base_settings = _isolated_settings(tmp_path)
    t_applied = setup_mod._apply_trellis(
        base_settings,
        {"comfyui_root": trellis_root, "python_exe": trellis_py, "rembg_model_path": bria_file},
    )
    assert t_applied.trellis.comfyui_root == trellis_root.resolve()
    assert t_applied.trellis.enabled is False
    assert t_applied.trellis.required_vram_gb is None
    assert t_applied.trellis.required_ram_gb is None
    assert t_applied.trellis.required_disk_gb is None

    m_applied = setup_mod._apply_matfuse(
        base_settings,
        {"python_exe": matfuse_py, "model_dir": matfuse_model_dir, "clip_dir": matfuse_clip_dir},
    )
    assert m_applied.matfuse.model_dir == matfuse_model_dir.resolve()
    assert m_applied.matfuse.enabled is False
    assert m_applied.matfuse.required_vram_gb is None
    assert m_applied.matfuse.required_ram_gb is None
    assert m_applied.matfuse.required_disk_gb is None

    # 2. Non-interactive without explicit reservations/flag: paths written, stages disabled + misconfigured.
    answers_no_res = tmp_path / "answers_no_res.json"
    answers_no_res.write_text(
        json.dumps({
            "project_root": str(tmp_path / "proj"),
            "stages": {
                "trellis": {
                    "comfyui_root": str(trellis_root),
                    "python_exe": str(trellis_py),
                    "rembg_model_path": str(bria_file),
                },
                "matfuse": {
                    "python_exe": str(matfuse_py),
                    "model_dir": str(matfuse_model_dir),
                    "clip_dir": str(matfuse_clip_dir),
                },
            },
        }),
        encoding="utf-8",
    )
    target1 = tmp_path / "cfg1" / "settings.toml"
    _code1, summary1 = setup_mod.run_setup(
        settings_path=target1,
        non_interactive=True,
        answers_path=answers_no_res,
        repo_root=tmp_path / "empty-repo",
        run_probes=False,
    )
    by_stage1 = {row["stage"]: row for row in summary1["stages"]}
    for stage_id in ("trellis", "matfuse"):
        assert by_stage1[stage_id]["status"] == "misconfigured"
        for field in ("required_vram_gb", "required_ram_gb", "required_disk_gb", "enabled"):
            assert field in by_stage1[stage_id]["next_action"]
    loaded1 = load_settings(target1, verify_paths=False)
    assert loaded1.trellis.enabled is False
    assert loaded1.trellis.comfyui_root == trellis_root.resolve()
    assert loaded1.trellis.required_vram_gb is None
    assert loaded1.matfuse.enabled is False
    assert loaded1.matfuse.model_dir == matfuse_model_dir.resolve()
    assert loaded1.matfuse.required_vram_gb is None

    # 3. Non-interactive WITH explicit answers reservations / --accept-reference-reservations flag: enabled.
    answers_with_res = tmp_path / "answers_with_res.json"
    answers_with_res.write_text(
        json.dumps({
            "project_root": str(tmp_path / "proj"),
            "stages": {
                "trellis": {
                    "comfyui_root": str(trellis_root),
                    "python_exe": str(trellis_py),
                    "rembg_model_path": str(bria_file),
                    "required_vram_gb": {"clutter": 4.0, "standard": 6.0, "hero": 8.0},
                    "required_ram_gb": {"clutter": 7.0, "standard": 9.0, "hero": 12.0},
                    "required_disk_gb": {"clutter": 3.0, "standard": 3.0, "hero": 3.0},
                },
                "matfuse": {
                    "python_exe": str(matfuse_py),
                    "model_dir": str(matfuse_model_dir),
                    "clip_dir": str(matfuse_clip_dir),
                },
            },
        }),
        encoding="utf-8",
    )
    target2 = tmp_path / "cfg2" / "settings.toml"
    cli_res = CliRunner().invoke(
        cli.app,
        [
            "setup",
            "--non-interactive",
            "--answers",
            str(answers_with_res),
            "--accept-reference-reservations",
            "matfuse",
            "--settings",
            str(target2),
            "--json",
        ],
    )
    assert cli_res.exit_code == setup_mod.SETUP_EXIT_INCOMPLETE, cli_res.output
    summary2 = json.loads(cli_res.output)
    by_stage2 = {row["stage"]: row for row in summary2["stages"]}
    assert by_stage2["trellis"]["status"] == "pointed"
    assert by_stage2["matfuse"]["status"] == "pointed"
    loaded2 = load_settings(target2, verify_paths=False)
    assert loaded2.trellis.enabled is True
    assert loaded2.trellis.required_vram_gb == {"clutter": 4.0, "standard": 6.0, "hero": 8.0}
    assert loaded2.matfuse.enabled is True
    assert loaded2.matfuse.required_vram_gb == 3.0

    # 4. Interactive mode: declining leaves disabled, confirming enables with reference values.
    target3 = tmp_path / "cfg3" / "settings.toml"
    decline_inputs = "\n".join([
        str(tmp_path / "proj"),
        "skip",  # blender
        "skip",  # ffmpeg
        "skip",  # comfyui
        "point", str(trellis_root), str(trellis_py), str(bria_file), "n",  # trellis: decline reservations
        "point", str(matfuse_model_dir), str(matfuse_clip_dir), str(matfuse_py), "n",  # matfuse: decline
        *(["skip"] * 7),  # remaining stages
    ]) + "\n"
    res_decline = CliRunner().invoke(
        cli.app,
        ["setup", "--settings", str(target3)],
        input=decline_inputs,
    )
    assert res_decline.exit_code == setup_mod.SETUP_EXIT_INCOMPLETE, res_decline.output
    assert "Suggested reference-machine admission reservations" in res_decline.output
    loaded3 = load_settings(target3, verify_paths=False)
    assert loaded3.trellis.enabled is False and loaded3.trellis.required_vram_gb is None
    assert loaded3.matfuse.enabled is False and loaded3.matfuse.required_vram_gb is None

    target4 = tmp_path / "cfg4" / "settings.toml"
    accept_inputs = "\n".join([
        str(tmp_path / "proj"),
        "skip",  # blender
        "skip",  # ffmpeg
        "skip",  # comfyui
        "point", str(trellis_root), str(trellis_py), str(bria_file), "y",  # trellis: accept reservations
        "point", str(matfuse_model_dir), str(matfuse_clip_dir), str(matfuse_py), "y",  # matfuse: accept
        *(["skip"] * 7),  # remaining stages
    ]) + "\n"
    res_accept = CliRunner().invoke(
        cli.app,
        ["setup", "--settings", str(target4)],
        input=accept_inputs,
    )
    assert res_accept.exit_code == setup_mod.SETUP_EXIT_INCOMPLETE, res_accept.output
    loaded4 = load_settings(target4, verify_paths=False)
    assert loaded4.trellis.enabled is True and loaded4.trellis.required_vram_gb is not None
    assert loaded4.matfuse.enabled is True and loaded4.matfuse.required_vram_gb is not None


def test_accept_reference_reservations_preserves_explicit_and_existing_values_in_both_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding 3: accepting reference reservations fills only missing fields in both modes."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "d" * 64)

    trellis_root = tmp_path / "trellis_comfy"
    trellis_py = trellis_root / "python_embeded" / "python.exe"
    trellis_py.parent.mkdir(parents=True)
    trellis_py.write_bytes(b"")
    trellis_pin_bytes = b"trellis-pin"
    trellis_model_file = trellis_root / "ComfyUI" / "models" / "Trellis2" / "model.gguf"
    trellis_model_file.parent.mkdir(parents=True)
    trellis_model_file.write_bytes(trellis_pin_bytes)
    bria_bytes = b"bria-pin"
    bria_file = tmp_path / "bria.onnx"
    bria_file.write_bytes(bria_bytes)

    matfuse_py = tmp_path / "matfuse_py" / "python.exe"
    matfuse_py.parent.mkdir(parents=True)
    matfuse_py.write_bytes(b"")
    matfuse_model_dir = tmp_path / "matfuse_models"
    matfuse_clip_dir = tmp_path / "matfuse_clip"
    (matfuse_model_dir / "matfuse.safetensors").parent.mkdir(parents=True)
    (matfuse_clip_dir / "clip.safetensors").parent.mkdir(parents=True)
    mf_bytes = b"mf-pin"
    clip_bytes = b"clip-pin"
    (matfuse_model_dir / "matfuse.safetensors").write_bytes(mf_bytes)
    (matfuse_clip_dir / "clip.safetensors").write_bytes(clip_bytes)

    monkeypatch.setattr(
        setup_mod,
        "_trellis_model_pins",
        lambda: [setup_mod.WeightPinSpec("t", "model.gguf", hashlib.sha256(trellis_pin_bytes).hexdigest(), len(trellis_pin_bytes))],
    )
    monkeypatch.setattr(
        setup_mod,
        "_trellis_bria_pin",
        lambda: setup_mod.WeightPinSpec("bria", "bria.onnx", hashlib.sha256(bria_bytes).hexdigest(), len(bria_bytes)),
    )
    monkeypatch.setattr(
        setup_mod,
        "_matfuse_model_pins",
        lambda: [setup_mod.WeightPinSpec("mf", "matfuse.safetensors", hashlib.sha256(mf_bytes).hexdigest(), len(mf_bytes))],
    )
    monkeypatch.setattr(
        setup_mod,
        "_matfuse_clip_pins",
        lambda: [setup_mod.WeightPinSpec("clip", "clip.safetensors", hashlib.sha256(clip_bytes).hexdigest(), len(clip_bytes))],
    )
    monkeypatch.setattr(
        doctor,
        "check_trellis",
        lambda s, run_probe=True: {
            "name": "trellis",
            "status": "ready" if (s.trellis.comfyui_root and s.trellis.rembg_model_path) else "blocked",
            "message": "TRELLIS ok",
            "missing": [] if (s.trellis.comfyui_root and s.trellis.rembg_model_path) else ["missing"],
        },
    )
    monkeypatch.setattr(
        doctor,
        "check_matfuse",
        lambda s, run_probe=True: {
            "name": "matfuse",
            "status": "ready" if (s.matfuse.model_dir and s.matfuse.clip_dir and s.matfuse.python_exe) else "blocked",
            "message": "MatFuse ok",
            "missing": [] if (s.matfuse.model_dir and s.matfuse.clip_dir and s.matfuse.python_exe) else ["missing"],
        },
    )

    # 1. Non-interactive: explicit partial reservations in answers file must not be overwritten.
    explicit_trellis_vram = {"clutter": 4.5, "standard": 6.5, "hero": 9.5}
    answers_partial = tmp_path / "answers_partial.json"
    answers_partial.write_text(
        json.dumps({
            "project_root": str(tmp_path / "proj"),
            "stages": {
                "trellis": {
                    "comfyui_root": str(trellis_root),
                    "python_exe": str(trellis_py),
                    "rembg_model_path": str(bria_file),
                    "required_vram_gb": explicit_trellis_vram,
                    "accept_reference_reservations": True,
                },
                "matfuse": {
                    "python_exe": str(matfuse_py),
                    "model_dir": str(matfuse_model_dir),
                    "clip_dir": str(matfuse_clip_dir),
                    "required_vram_gb": 10.0,
                    "accept_reference_reservations": True,
                },
            },
        }),
        encoding="utf-8",
    )
    non_int_target = tmp_path / "non_int" / "settings.toml"
    _code, _summary = setup_mod.run_setup(
        settings_path=non_int_target,
        non_interactive=True,
        answers_path=answers_partial,
        repo_root=tmp_path / "empty-repo",
        run_probes=False,
    )
    loaded_ni = load_settings(non_int_target, verify_paths=False)
    assert loaded_ni.matfuse.enabled is True
    assert loaded_ni.matfuse.required_vram_gb == 10.0
    assert loaded_ni.matfuse.required_ram_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_ram_gb"]
    assert loaded_ni.matfuse.required_disk_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_disk_gb"]
    assert loaded_ni.trellis.enabled is True
    assert loaded_ni.trellis.required_vram_gb == explicit_trellis_vram
    assert loaded_ni.trellis.required_ram_gb == setup_mod._TRELLIS_REFERENCE_RAM
    assert loaded_ni.trellis.required_disk_gb == setup_mod._TRELLIS_REFERENCE_DISK

    # 2. Interactive: existing partial reservations in settings.toml must be preserved when accepting.
    int_target = tmp_path / "interactive" / "settings.toml"
    _write_toml(
        int_target,
        f'project_root = {json.dumps(str(tmp_path / "proj"))}\n\n'
        "[trellis]\n"
        "enabled = false\n"
        "[trellis.required_vram_gb]\n"
        "clutter = 4.5\n"
        "standard = 6.5\n"
        "hero = 9.5\n\n"
        "[matfuse]\n"
        "enabled = false\n"
        "required_vram_gb = 10.0\n",
    )
    accept_inputs = "\n".join([
        str(tmp_path / "proj"),
        "skip",  # blender
        "skip",  # ffmpeg
        "skip",  # comfyui
        "point", str(trellis_root), str(trellis_py), str(bria_file), "y",
        "point", str(matfuse_model_dir), str(matfuse_clip_dir), str(matfuse_py), "y",
        *(["skip"] * 7),
    ]) + "\n"
    cli_int = CliRunner().invoke(
        cli.app,
        ["setup", "--settings", str(int_target)],
        input=accept_inputs,
    )
    assert cli_int.exit_code == setup_mod.SETUP_EXIT_INCOMPLETE, cli_int.output
    assert "required_vram_gb =" not in cli_int.output
    assert "required_ram_gb =" in cli_int.output
    loaded_int = load_settings(int_target, verify_paths=False)
    assert loaded_int.matfuse.enabled is True
    assert loaded_int.matfuse.required_vram_gb == 10.0
    assert loaded_int.matfuse.required_ram_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_ram_gb"]
    assert loaded_int.matfuse.required_disk_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_disk_gb"]
    assert loaded_int.trellis.enabled is True
    assert loaded_int.trellis.required_vram_gb == explicit_trellis_vram
    assert loaded_int.trellis.required_ram_gb == setup_mod._TRELLIS_REFERENCE_RAM
    assert loaded_int.trellis.required_disk_gb == setup_mod._TRELLIS_REFERENCE_DISK


def test_run_setup_creates_new_env_settings_file_with_containment_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding 4: SHOTWRIGHT_SETTINGS pointing to a nonexistent file initializes it with link checks."""
    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "e" * 64)

    env_target = tmp_path / "env_cfg" / "settings.toml"
    assert not env_target.exists()
    monkeypatch.setenv(SETTINGS_ENV, str(env_target))

    proj = tmp_path / "env_proj"
    code, summary = setup_mod.run_setup(
        project_root=proj,
        non_interactive=True,
        repo_root=tmp_path / "empty-repo",
        run_probes=False,
    )
    assert code == setup_mod.SETUP_EXIT_INCOMPLETE
    assert env_target.is_file()
    assert summary["settings_path"] == str(env_target.resolve())
    assert summary["backup_path"] is None
    assert summary["mcp_config"]["mcpServers"]["shotwright"]["args"] == [
        "--settings", str(env_target.resolve())
    ]
    loaded = load_settings(env_target, verify_paths=False)
    assert loaded.project_root == proj.resolve()

    # Symlink / junction check still rejects linked SHOTWRIGHT_SETTINGS targets.
    guarded = tmp_path / "guarded_env" / "settings.toml"
    guarded.parent.mkdir(parents=True)
    guarded.write_text("# sentinel\n", encoding="utf-8")
    monkeypatch.setenv(SETTINGS_ENV, str(guarded))
    monkeypatch.setattr(setup_mod, "is_symlink_or_junction", lambda p: p == guarded)
    with pytest.raises(ContainmentError):
        setup_mod.run_setup(
            project_root=proj,
            non_interactive=True,
            repo_root=tmp_path / "empty-repo",
            run_probes=False,
        )
    assert guarded.read_text(encoding="utf-8") == "# sentinel\n"
    assert not [p for p in guarded.parent.iterdir() if ".bak." in p.name]


def test_indextts2_completeness_requires_all_pinned_and_auxiliary_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """IndexTTS-2 status checks presence/size (no weight hashing), config.yaml hash, and commit."""
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.indextts2 as indextts2_mod

    _isolate_env(monkeypatch, tmp_path)

    cfg_bytes = b"cfg: 1\n"
    gpt_bytes = b"gpt-weights-1234"
    aux_bytes = b"aux-weights-5678"
    pins = (
        tts_core.IndexTTS2WeightPin(
            path="gpt.pth",
            size=len(gpt_bytes),
            sha256=hashlib.sha256(gpt_bytes).hexdigest(),
            source="test:gpt.pth",
        ),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_WEIGHT_PINS", pins)
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_CONFIG_SHA256", hashlib.sha256(cfg_bytes).hexdigest())
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ("hf_cache/extra.bin",))

    def fail_weight_hash(path: Path) -> str:
        if path.name != "config.yaml":
            raise AssertionError("setup_status must not hash weights")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(indextts2_mod, "sha256_file", fail_weight_hash)

    settings = _isolated_settings(
        tmp_path,
        indextts2={
            "enabled": True,
            "required_vram_gb": 8.0,
            "required_ram_gb": 12.0,
            "required_disk_gb": 1.0,
        },
    )

    # 0. Absent runtime -> missing.
    empty_repo = tmp_path / "empty_repo_for_it2"
    empty_repo.mkdir()
    missing_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=empty_repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert missing_row["status"] == "missing"
    assert "config.yaml" in missing_row["next_step"] or "python.exe" in missing_row["next_step"]

    # Seed complete fake IndexTTS-2 install.
    repo = tmp_path / "repo_it2"
    py_path = repo / tts_core.INDEXTTS2_PYTHON
    py_path.parent.mkdir(parents=True)
    py_path.write_bytes(b"py")
    ckpt_dir = repo / tts_core.INDEXTTS2_CHECKPOINTS
    (ckpt_dir / "hf_cache").mkdir(parents=True)
    (ckpt_dir / "config.yaml").write_bytes(cfg_bytes)
    (ckpt_dir / "gpt.pth").write_bytes(gpt_bytes)
    (ckpt_dir / "hf_cache/extra.bin").write_bytes(aux_bytes)
    git_dir = repo / tts_core.INDEXTTS2_REPOSITORY / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text(f"{tts_core.INDEXTTS2_COMMIT}\n", encoding="utf-8")

    # 1. Complete install -> ready in setup_status (no weight hashing), found & valid in setup.
    ready_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert ready_row["status"] == "ready"
    assert ready_row["next_step"] == "None."

    hashed: list[Path] = []
    ctx = setup_mod.SetupContext(
        settings=settings,
        repo_root=repo,
        run_probes=False,
        hasher=lambda p: (hashed.append(p), setup_mod.sha256_file(p))[1],
    )
    assert setup_mod._detect_indextts2(ctx) is not None
    assert setup_mod._validate_indextts2(ctx, {"present": True}).ok
    assert (ckpt_dir / "gpt.pth") in hashed
    assert len(hashed) == 4

    # 2. One pinned file missing -> misconfigured naming the absent file, not detected.
    (ckpt_dir / "gpt.pth").unlink()
    missing_pin_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert missing_pin_row["status"] == "misconfigured"
    assert "1 issue(s)" in missing_pin_row["next_step"]
    assert "gpt.pth" in missing_pin_row["next_step"]
    assert setup_mod._detect_indextts2(ctx) is None
    val_missing = setup_mod._validate_indextts2(ctx, {"present": True})
    assert not val_missing.ok
    assert "gpt.pth" in val_missing.message

    # 3. Wrong size -> misconfigured naming the file, and setup detection skips hashing on size mismatch.
    (ckpt_dir / "gpt.pth").write_bytes(b"short")
    hashed.clear()
    wrong_size_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert wrong_size_row["status"] == "misconfigured"
    assert "gpt.pth" in wrong_size_row["next_step"]
    assert setup_mod._detect_indextts2(ctx) is None
    assert (ckpt_dir / "gpt.pth") not in hashed
    (ckpt_dir / "gpt.pth").write_bytes(gpt_bytes)

    # 4. Missing auxiliary -> misconfigured naming the absent auxiliary.
    (ckpt_dir / "hf_cache/extra.bin").unlink()
    missing_aux_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert missing_aux_row["status"] == "misconfigured"
    assert "hf_cache/extra.bin" in missing_aux_row["next_step"]
    assert setup_mod._detect_indextts2(ctx) is None
    (ckpt_dir / "hf_cache/extra.bin").write_bytes(aux_bytes)

    # 5. Wrong config.yaml -> misconfigured in setup_status and not ready in setup, naming config.yaml.
    (ckpt_dir / "config.yaml").write_bytes(b"cfg: tampered\n")
    bad_cfg_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert bad_cfg_row["status"] == "misconfigured"
    assert "config.yaml" in bad_cfg_row["reason"]
    assert "SHA-256" in bad_cfg_row["reason"]
    assert setup_mod._detect_indextts2(ctx) is None
    val_bad_cfg = setup_mod._validate_indextts2(ctx, {"present": True})
    assert not val_bad_cfg.ok
    assert "config.yaml" in val_bad_cfg.message
    (ckpt_dir / "config.yaml").write_bytes(cfg_bytes)

    # 6. Wrong or missing commit -> misconfigured in setup_status and not ready in setup.
    (git_dir / "HEAD").write_text("0" * 40 + "\n", encoding="utf-8")
    bad_commit_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert bad_commit_row["status"] == "misconfigured"
    assert "0" * 40 in bad_commit_row["reason"]
    assert setup_mod._detect_indextts2(ctx) is None
    assert not setup_mod._validate_indextts2(ctx, {"present": True}).ok

    (git_dir / "HEAD").unlink()
    missing_commit_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert missing_commit_row["status"] == "misconfigured"
    assert "commit" in missing_commit_row["reason"].lower()
    assert setup_mod._detect_indextts2(ctx) is None


def test_piper_completeness_checks_sizes_and_hashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Piper readiness checks onnx byte size without hashing; setup detection checks size then hash."""
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.piper as piper_mod

    _isolate_env(monkeypatch, tmp_path)

    onnx_bytes = b"fake-piper-onnx-model"
    cfg_bytes = b'{"sample_rate": 22050}'
    fake_voice = tts_core.PiperVoice(
        voice_id="test_voice",
        gender="female",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(),
        onnx_bytes=len(onnx_bytes),
        config_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
        sample_rate=22050,
    )
    monkeypatch.setattr(piper_mod, "load_piper_catalog", lambda: {"test_voice": fake_voice})

    def fail_hash(_path: Path) -> str:
        raise AssertionError("setup_status must not hash Piper weights")

    monkeypatch.setattr(piper_mod, "sha256_file", fail_hash)

    settings = _isolated_settings(tmp_path, piper={"enabled": True})

    # 0. Empty repo -> missing.
    empty_repo = tmp_path / "empty_piper"
    empty_repo.mkdir()
    missing_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=empty_repo)["stages"]
        if row["stage"] == "piper"
    )
    assert missing_row["status"] == "missing"

    # Seed complete fake Piper install.
    repo = tmp_path / "repo_piper"
    py_path = repo / tts_core.PIPER_PYTHON
    py_path.parent.mkdir(parents=True)
    py_path.write_bytes(b"py")
    onnx_path = repo / fake_voice.onnx_relative
    cfg_path = repo / fake_voice.config_relative
    onnx_path.write_bytes(onnx_bytes)
    cfg_path.write_bytes(cfg_bytes)

    # 1. Complete -> ready.
    ready_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "piper"
    )
    assert ready_row["status"] == "ready"
    assert ready_row["next_step"] == "None."

    hashed: list[Path] = []
    ctx = setup_mod.SetupContext(
        settings=settings,
        repo_root=repo,
        run_probes=False,
        hasher=lambda p: (hashed.append(p), setup_mod.sha256_file(p))[1],
    )
    assert setup_mod._detect_piper(ctx) is not None
    assert setup_mod._validate_piper(ctx, {"present": True}).ok
    assert onnx_path in hashed and cfg_path in hashed

    # 2. One pinned file missing -> misconfigured naming the missing file.
    onnx_path.unlink()
    missing_onnx_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "piper"
    )
    assert missing_onnx_row["status"] == "misconfigured"
    assert "test_voice.onnx" in missing_onnx_row["next_step"]
    assert setup_mod._detect_piper(ctx) is None

    # 3. Wrong size -> misconfigured naming the file; setup skips hashing onnx on size mismatch.
    onnx_path.write_bytes(b"short")
    hashed.clear()
    wrong_size_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "piper"
    )
    assert wrong_size_row["status"] == "misconfigured"
    assert "test_voice.onnx" in wrong_size_row["next_step"]
    assert setup_mod._detect_piper(ctx) is None
    assert onnx_path not in hashed


def test_stable_audio_status_reports_missing_and_wrong_size_pins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Stable Audio status names absent or wrong-size pins in reason and next_step."""
    import orchestrator.service.stable_audio as sa_service
    from orchestrator.adapters.comfyui.profiles import PinSpec

    _isolate_env(monkeypatch, tmp_path)

    ckpt_data = b"tiny-sa-ckpt"
    enc_data = b"tiny-sa-enc"
    fake_pins = (
        PinSpec(
            role="checkpoint",
            category="checkpoints",
            file_name="stable_audio_3_medium.safetensors",
            sha256=hashlib.sha256(ckpt_data).hexdigest(),
            source="test:ckpt",
            license_id="test",
            bytes=len(ckpt_data),
        ),
        PinSpec(
            role="text_encoder",
            category="text_encoders",
            file_name="t5gemma_b_b_ul2.safetensors",
            sha256=hashlib.sha256(enc_data).hexdigest(),
            source="test:enc",
            license_id="test",
            bytes=len(enc_data),
        ),
    )
    monkeypatch.setattr(sa_service, "STABLE_AUDIO_PINS", fake_pins)

    ckpt_path = tmp_path / "sa" / "stable_audio_3_medium.safetensors"
    enc_path = tmp_path / "sa" / "t5gemma_b_b_ul2.safetensors"
    ckpt_path.parent.mkdir(parents=True)
    ckpt_path.write_bytes(ckpt_data)
    enc_path.write_bytes(enc_data)

    settings = _isolated_settings(
        tmp_path,
        stable_audio={
            "enabled": True,
            "required_vram_gb": 6.0,
            "required_ram_gb": 8.0,
            "required_disk_gb": 1.0,
            "checkpoint_path": ckpt_path,
            "text_encoder_path": enc_path,
        },
    )

    ready_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=tmp_path)["stages"]
        if row["stage"] == "stable_audio"
    )
    assert ready_row["status"] == "ready"
    assert ready_row["next_step"] == "None."

    # Missing text encoder
    enc_path.unlink()
    missing_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=tmp_path)["stages"]
        if row["stage"] == "stable_audio"
    )
    assert missing_row["status"] == "misconfigured"
    assert "t5gemma_b_b_ul2.safetensors" in missing_row["next_step"]

    # Wrong size text encoder
    enc_path.write_bytes(b"bad")
    wrong_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=tmp_path)["stages"]
        if row["stage"] == "stable_audio"
    )
    assert wrong_row["status"] == "misconfigured"
    assert "t5gemma_b_b_ul2.safetensors" in wrong_row["next_step"]


def test_dump_and_write_settings_toml_roundtrip_quotes_non_bare_keys(tmp_path: Path) -> None:
    """TOML serializer emits bare keys only for [A-Za-z0-9_-]+ and quotes/escapes everything else."""
    creds = {
        "café": "CAFE_TOKEN",
        "my provider": "SPACE_TOKEN",
        "a.b": "DOT_TOKEN",
        'q"uote\\key': "QUOTE_TOKEN",
        "del\x7fkey": "CTRL_TOKEN",
        "ascii_ok-1": "ASCII_TOKEN",
    }
    settings = _isolated_settings(tmp_path, credentials=creds)
    toml_text = setup_mod.dump_settings_toml(settings)

    assert '\n"café" = "CAFE_TOKEN"' in toml_text
    assert '\n"my provider" = "SPACE_TOKEN"' in toml_text
    assert '\n"a.b" = "DOT_TOKEN"' in toml_text
    assert '\n"q\\"uote\\\\key" = "QUOTE_TOKEN"' in toml_text
    assert '\n"del\\u007fkey" = "CTRL_TOKEN"' in toml_text
    assert '\nascii_ok-1 = "ASCII_TOKEN"' in toml_text

    parsed = tomllib.loads(toml_text)
    assert parsed["credentials"] == creds

    target = tmp_path / "cfg" / "settings.toml"
    setup_mod.write_settings_atomically(settings, target)
    reloaded = load_settings(target, verify_paths=False)
    assert reloaded.credentials == creds


def _mock_windows_junction(monkeypatch: pytest.MonkeyPatch, junction_path: Path) -> None:
    """Mock ``os.lstat`` so ``junction_path`` carries ``IO_REPARSE_TAG_MOUNT_POINT`` while staying a dir."""
    real_lstat = os.lstat
    target_norm = os.path.normcase(str(junction_path))

    def fake_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(os.fspath(path)) == target_norm:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_size=st.st_size,
                st_reparse_tag=getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS junction reparse tags")
def test_tts_runtime_inspection_rejects_mocked_junction_component(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Windows directory junction component makes IndexTTS-2 and Piper inspection report not ready."""
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.indextts2 as indextts2_mod
    import orchestrator.adapters.tts.piper as piper_mod

    _isolate_env(monkeypatch, tmp_path)

    # 1. Seed a complete fake IndexTTS-2 runtime with real typed weight pin + config sha + commit.
    cfg_bytes = b"cfg: 1\n"
    gpt_bytes = b"gpt-weights"
    pins = (
        tts_core.IndexTTS2WeightPin(
            path="gpt.pth",
            size=len(gpt_bytes),
            sha256=hashlib.sha256(gpt_bytes).hexdigest(),
            source="test:gpt.pth",
        ),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_WEIGHT_PINS", pins)
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_CONFIG_SHA256", hashlib.sha256(cfg_bytes).hexdigest())
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ())
    monkeypatch.setattr(indextts2_mod, "sha256_file", lambda p: hashlib.sha256(p.read_bytes()).hexdigest())

    it2_repo = tmp_path / "repo_it2_junc"
    it2_py = it2_repo / tts_core.INDEXTTS2_PYTHON
    it2_py.parent.mkdir(parents=True)
    it2_py.write_bytes(b"py")
    ckpt_dir = it2_repo / tts_core.INDEXTTS2_CHECKPOINTS
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.yaml").write_bytes(cfg_bytes)
    (ckpt_dir / "gpt.pth").write_bytes(gpt_bytes)
    it2_git = it2_repo / tts_core.INDEXTTS2_REPOSITORY / ".git"
    it2_git.mkdir(parents=True)
    (it2_git / "HEAD").write_text(f"{tts_core.INDEXTTS2_COMMIT}\n", encoding="utf-8")

    # 2. Seed a complete fake Piper runtime.
    onnx_bytes = b"piper-onnx"
    piper_cfg_bytes = b'{"sample_rate": 22050}'
    voice = tts_core.PiperVoice(
        voice_id="voice_a",
        gender="female",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(),
        onnx_bytes=len(onnx_bytes),
        config_sha256=hashlib.sha256(piper_cfg_bytes).hexdigest(),
        sample_rate=22050,
    )
    monkeypatch.setattr(piper_mod, "load_piper_catalog", lambda: {"voice_a": voice})

    piper_repo = tmp_path / "repo_piper_junc"
    piper_py = piper_repo / tts_core.PIPER_PYTHON
    piper_py.parent.mkdir(parents=True)
    piper_py.write_bytes(b"py")
    (piper_repo / voice.onnx_relative).write_bytes(onnx_bytes)
    (piper_repo / voice.config_relative).write_bytes(piper_cfg_bytes)

    settings = _isolated_settings(
        tmp_path,
        piper={"enabled": True},
        indextts2={
            "enabled": True,
            "required_vram_gb": 8.0,
            "required_ram_gb": 12.0,
            "required_disk_gb": 1.0,
        },
    )

    # Sanity check: both are ready before junction mocking.
    assert indextts2_mod.inspect_indextts2_runtime(it2_repo).complete is True
    assert piper_mod.inspect_piper_runtime(piper_repo).complete is True

    # Mock checkpoints as a Windows junction (is_symlink() remains False).
    _mock_windows_junction(monkeypatch, ckpt_dir)
    assert not ckpt_dir.is_symlink()
    it2_status = indextts2_mod.inspect_indextts2_runtime(it2_repo)
    assert it2_status.complete is False
    it2_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=it2_repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert it2_row["status"] == "misconfigured"
    assert "junction" in it2_row["reason"].lower()
    assert "checkpoints" in it2_row["reason"]
    assert setup_mod._detect_indextts2(setup_mod.SetupContext(settings=settings, repo_root=it2_repo, run_probes=False)) is None

    # Mock piper_env as a Windows junction.
    piper_env_dir = piper_repo / tts_core.WORK_DIRECTORY / "piper_env"
    _mock_windows_junction(monkeypatch, piper_env_dir)
    assert not piper_env_dir.is_symlink()
    piper_status = piper_mod.inspect_piper_runtime(piper_repo)
    assert piper_status.complete is False
    assert len(piper_status.issues) == 1
    assert "junction" in piper_status.issues[0].lower()
    assert not any(item.startswith("missing ") for item in piper_status.issues)
    piper_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=piper_repo)["stages"]
        if row["stage"] == "piper"
    )
    assert piper_row["status"] == "misconfigured"
    assert "junction" in piper_row["reason"].lower()
    assert "piper_env" in piper_row["reason"]
    assert setup_mod._detect_piper(setup_mod.SetupContext(settings=settings, repo_root=piper_repo, run_probes=False)) is None


def test_piper_ready_with_one_complete_voice_and_partial_second_voice_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One complete verified voice makes Piper ready even if another catalog voice is partial."""
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.piper as piper_mod

    _isolate_env(monkeypatch, tmp_path)
    _fast_doctor_io(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "a" * 64)

    onnx_a = b"piper-voice-a-onnx"
    cfg_a = b'{"sample_rate": 22050, "voice": "A"}'
    onnx_b = b"piper-voice-b-onnx"
    cfg_b = b'{"sample_rate": 22050, "voice": "B"}'
    voice_a = tts_core.PiperVoice(
        voice_id="voice_a",
        gender="female",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_a).hexdigest(),
        onnx_bytes=len(onnx_a),
        config_sha256=hashlib.sha256(cfg_a).hexdigest(),
        sample_rate=22050,
    )
    voice_b = tts_core.PiperVoice(
        voice_id="voice_b",
        gender="male",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_b).hexdigest(),
        onnx_bytes=len(onnx_b),
        config_sha256=hashlib.sha256(cfg_b).hexdigest(),
        sample_rate=22050,
    )
    monkeypatch.setattr(
        piper_mod,
        "load_piper_catalog",
        lambda: {"voice_a": voice_a, "voice_b": voice_b},
    )

    repo = tmp_path / "repo_piper_partial_b"
    py_path = repo / tts_core.PIPER_PYTHON
    py_path.parent.mkdir(parents=True)
    py_path.write_bytes(b"py")
    (repo / voice_a.onnx_relative).write_bytes(onnx_a)
    (repo / voice_a.config_relative).write_bytes(cfg_a)
    # Stray JSON only for voice_b; voice_b.onnx is missing.
    (repo / voice_b.config_relative).write_bytes(cfg_b)

    settings = _isolated_settings(tmp_path, piper={"enabled": True})

    # Status must be ready (not misconfigured) with a warning naming voice_b.
    monkeypatch.setattr(piper_mod, "sha256_file", lambda _p: (_ for _ in ()).throw(AssertionError("no hash in status")))
    rt_status = piper_mod.inspect_piper_runtime(repo)
    assert rt_status.complete is True
    assert rt_status.valid_voices == ("voice_a",)
    assert any("voice_b" in item for item in rt_status.voice_issues)

    ready_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "piper"
    )
    assert ready_row["status"] == "ready"
    assert "warning" in ready_row["reason"].lower()
    assert "voice_b" in ready_row["reason"]
    assert "warning" in ready_row["next_step"].lower()
    assert "voice_b" in ready_row["next_step"]

    # Detection, validation, and run_setup treat Piper as ready and surface the warning.
    ctx = setup_mod.SetupContext(
        settings=settings,
        repo_root=repo,
        run_probes=False,
        hasher=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    candidate = setup_mod._detect_piper(ctx)
    assert candidate is not None
    assert "voice_b" in candidate.summary
    validation = setup_mod._validate_piper(ctx, {"present": True})
    assert validation.ok is True
    assert "voice_b" in validation.message

    target = tmp_path / "cfg" / "settings.toml"
    _code, summary = setup_mod.run_setup(
        settings_path=target,
        project_root=tmp_path / "proj",
        non_interactive=True,
        accept_found=True,
        repo_root=repo,
        run_probes=False,
        hasher=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    piper_summary = next(row for row in summary["stages"] if row["stage"] == "piper")
    assert piper_summary["status"] == "ready"
    assert "voice_b" in piper_summary["detail"]
    assert "voice_b" in piper_summary["next_action"]

    # Nothing complete -> not ready (misconfigured).
    (repo / voice_a.onnx_relative).unlink()
    not_ready_status = piper_mod.inspect_piper_runtime(repo)
    assert not_ready_status.complete is False
    assert not_ready_status.valid_voices == ()
    not_ready_row = next(
        row for row in setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
        if row["stage"] == "piper"
    )
    assert not_ready_row["status"] == "misconfigured"
    assert setup_mod._detect_piper(ctx) is None
    assert setup_mod._validate_piper(ctx, {"present": True}).ok is False


def test_tts_inspectors_report_single_specific_issue_and_keep_oserror_strerror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Interpreter non-regular/link issues are never duplicated as missing, and OSError keeps strerror."""
    import errno
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.indextts2 as indextts2_mod
    import orchestrator.adapters.tts.piper as piper_mod

    _isolate_env(monkeypatch, tmp_path)

    cfg_bytes = b"cfg: 1\n"
    gpt_bytes = b"gpt"
    monkeypatch.setattr(
        indextts2_mod,
        "INDEXTTS2_WEIGHT_PINS",
        (
            tts_core.IndexTTS2WeightPin(
                path="gpt.pth",
                size=len(gpt_bytes),
                sha256=hashlib.sha256(gpt_bytes).hexdigest(),
                source="test:gpt.pth",
            ),
        ),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_CONFIG_SHA256", hashlib.sha256(cfg_bytes).hexdigest())
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ())

    it2_repo = tmp_path / "it2_issues"
    it2_py = it2_repo / tts_core.INDEXTTS2_PYTHON
    it2_py.mkdir(parents=True)  # directory instead of regular file
    (it2_repo / tts_core.INDEXTTS2_CHECKPOINTS).mkdir(parents=True)
    (it2_repo / tts_core.INDEXTTS2_CONFIG).write_bytes(cfg_bytes)
    (it2_repo / tts_core.INDEXTTS2_CHECKPOINTS / "gpt.pth").write_bytes(gpt_bytes)
    it2_git = it2_repo / tts_core.INDEXTTS2_REPOSITORY / ".git"
    it2_git.mkdir(parents=True)
    (it2_git / "HEAD").write_text(f"{tts_core.INDEXTTS2_COMMIT}\n", encoding="utf-8")

    it2_status = indextts2_mod.inspect_indextts2_runtime(it2_repo)
    assert it2_status.complete is False
    assert it2_status.issues == (f"not a regular file {tts_core.INDEXTTS2_PYTHON}",)

    onnx_bytes = b"onnx"
    piper_cfg_bytes = b"{}"
    voice = tts_core.PiperVoice(
        voice_id="voice_a",
        gender="female",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(),
        onnx_bytes=len(onnx_bytes),
        config_sha256=hashlib.sha256(piper_cfg_bytes).hexdigest(),
        sample_rate=22050,
    )
    monkeypatch.setattr(piper_mod, "load_piper_catalog", lambda: {"voice_a": voice})

    piper_repo = tmp_path / "piper_issues"
    piper_py = piper_repo / tts_core.PIPER_PYTHON
    piper_py.mkdir(parents=True)  # directory instead of regular file
    (piper_repo / voice.onnx_relative).write_bytes(onnx_bytes)
    (piper_repo / voice.config_relative).write_bytes(piper_cfg_bytes)

    piper_status = piper_mod.inspect_piper_runtime(piper_repo)
    assert piper_status.complete is False
    assert piper_status.issues == (f"not a regular file {tts_core.PIPER_PYTHON}",)

    # Mock PermissionError from stat() on interpreter and weight/voice files -> unreadable with strerror, not missing.
    real_stat = Path.stat
    denied_targets = {
        os.path.normcase(str(it2_py)),
        os.path.normcase(str(it2_repo / tts_core.INDEXTTS2_CHECKPOINTS / "gpt.pth")),
        os.path.normcase(str(piper_py)),
        os.path.normcase(str(piper_repo / voice.onnx_relative)),
    }

    def failing_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(str(self)) in denied_targets:
            raise PermissionError(errno.EACCES, "Mocked access denied", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)

    it2_perm = indextts2_mod.inspect_indextts2_runtime(it2_repo)
    assert it2_perm.complete is False
    assert it2_perm.missing_files == ()
    assert len(it2_perm.issues) == 2
    assert all("unreadable" in item and "Mocked access denied" in item for item in it2_perm.issues)
    assert not any(item.startswith("missing ") for item in it2_perm.issues)

    piper_perm = piper_mod.inspect_piper_runtime(piper_repo)
    assert piper_perm.complete is False
    assert piper_perm.missing_files == ()
    assert len(piper_perm.issues) == 2
    assert all("unreadable" in item and "Mocked access denied" in item for item in piper_perm.issues)
    assert not any(item.startswith("missing ") for item in piper_perm.issues)

    # Restore Path.stat and mock PermissionError from os.lstat / Path.is_symlink during link checks:
    # inspectors, setup_status, and inspect_runtime_file report "unreadable ...: <strerror>" without crashing.
    monkeypatch.setattr(Path, "stat", real_stat)
    real_lstat = os.lstat
    real_is_symlink = Path.is_symlink

    def failing_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(os.fspath(path)) in denied_targets:
            raise PermissionError(errno.EACCES, "Mocked link stat denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    def failing_is_symlink(self: Path) -> bool:
        if os.path.normcase(str(self)) in denied_targets:
            raise PermissionError(errno.EACCES, "Mocked link stat denied", str(self))
        return real_is_symlink(self)

    monkeypatch.setattr(os, "lstat", failing_lstat)
    monkeypatch.setattr(Path, "is_symlink", failing_is_symlink)

    it2_link_err = indextts2_mod.inspect_indextts2_runtime(it2_repo)
    assert it2_link_err.complete is False
    assert it2_link_err.missing_files == ()
    assert len(it2_link_err.issues) == 2
    assert all("unreadable" in item and "Mocked link stat denied" in item for item in it2_link_err.issues)

    piper_link_err = piper_mod.inspect_piper_runtime(piper_repo)
    assert piper_link_err.complete is False
    assert piper_link_err.missing_files == ()
    assert len(piper_link_err.issues) == 2
    assert all("unreadable" in item and "Mocked link stat denied" in item for item in piper_link_err.issues)

    py_link_check = tts_core.inspect_runtime_file(it2_repo, tts_core.INDEXTTS2_PYTHON, tts_core.INDEXTTS2_PYTHON)
    assert py_link_check.kind == "unreadable"
    assert py_link_check.issue == f"unreadable {tts_core.INDEXTTS2_PYTHON}: Mocked link stat denied"

    it2_settings = _isolated_settings(
        tmp_path,
        indextts2={
            "enabled": True,
            "required_vram_gb": 8.0,
            "required_ram_gb": 12.0,
            "required_disk_gb": 1.0,
        },
        piper={"enabled": True},
    )
    it2_row = next(
        row for row in setup_mod.get_setup_status(it2_settings, repo_root=it2_repo)["stages"]
        if row["stage"] == "indextts2"
    )
    assert it2_row["status"] == "misconfigured"
    assert "unreadable" in it2_row["reason"]
    assert "Mocked link stat denied" in it2_row["reason"]

    piper_row = next(
        row for row in setup_mod.get_setup_status(it2_settings, repo_root=piper_repo)["stages"]
        if row["stage"] == "piper"
    )
    assert piper_row["status"] == "misconfigured"
    assert "unreadable" in piper_row["reason"]
    assert "Mocked link stat denied" in piper_row["reason"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS junction reparse tags")
def test_tts_generation_verification_rejects_mocked_junction_on_non_pin_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """IndexTTS2Adapter._verify_runtime and PiperAdapter._verified_voice reject junctions on non-pin runtime files."""
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.indextts2 as indextts2_mod
    import orchestrator.adapters.tts.piper as piper_mod
    from orchestrator.domain.entities import Job
    from orchestrator.platform.containment import ProjectRoot
    from orchestrator.platform.errors import JobError, JobErrorKind

    _isolate_env(monkeypatch, tmp_path)

    cfg_bytes = b"cfg: 1\n"
    gpt_bytes = b"gpt"
    monkeypatch.setattr(
        indextts2_mod,
        "INDEXTTS2_WEIGHT_PINS",
        (
            tts_core.IndexTTS2WeightPin(
                path="gpt.pth",
                size=len(gpt_bytes),
                sha256=hashlib.sha256(gpt_bytes).hexdigest(),
                source="test:gpt.pth",
            ),
        ),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_CONFIG_SHA256", hashlib.sha256(cfg_bytes).hexdigest())
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ())

    it2_repo = tmp_path / "it2_gen_junc"
    it2_py = it2_repo / tts_core.INDEXTTS2_PYTHON
    it2_py.parent.mkdir(parents=True)
    it2_py.write_bytes(b"py")
    (it2_repo / tts_core.INDEXTTS2_CHECKPOINTS).mkdir(parents=True)
    (it2_repo / tts_core.INDEXTTS2_CONFIG).write_bytes(cfg_bytes)
    (it2_repo / tts_core.INDEXTTS2_CHECKPOINTS / "gpt.pth").write_bytes(gpt_bytes)
    it2_git = it2_repo / tts_core.INDEXTTS2_REPOSITORY / ".git"
    it2_git.mkdir(parents=True)
    (it2_git / "HEAD").write_text(f"{tts_core.INDEXTTS2_COMMIT}\n", encoding="utf-8")

    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    settings = _isolated_settings(tmp_path)
    job = Job(job_id="j1", type="tts")

    it2_adapter = indextts2_mod.IndexTTS2Adapter(
        ProjectRoot(project_dir), settings, repository=ProjectRoot(it2_repo)
    )
    _mock_windows_junction(monkeypatch, it2_py.parent)
    with pytest.raises(JobError) as it2_exc:
        it2_adapter._verify_runtime(None, job)  # type: ignore[arg-type]
    assert it2_exc.value.kind == JobErrorKind.MISSING_MODEL_ARTIFACT
    assert "junction" in str(it2_exc.value).lower()
    assert tts_core.INDEXTTS2_PYTHON in str(it2_exc.value).replace("\\", "/")

    # Piper: _verified_voice rejects junction on voice files.
    onnx_bytes = b"piper-onnx"
    piper_cfg_bytes = b'{"sample_rate": 22050}'
    voice = tts_core.PiperVoice(
        voice_id="voice_a",
        gender="female",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(),
        onnx_bytes=len(onnx_bytes),
        config_sha256=hashlib.sha256(piper_cfg_bytes).hexdigest(),
        sample_rate=22050,
    )
    monkeypatch.setattr(piper_mod, "load_piper_catalog", lambda: {"voice_a": voice})

    piper_repo = tmp_path / "piper_gen_junc"
    piper_py = piper_repo / tts_core.PIPER_PYTHON
    piper_py.parent.mkdir(parents=True)
    piper_py.write_bytes(b"py")
    (piper_repo / voice.onnx_relative).write_bytes(onnx_bytes)
    (piper_repo / voice.config_relative).write_bytes(piper_cfg_bytes)

    piper_adapter = piper_mod.PiperAdapter(
        ProjectRoot(project_dir), settings, repository=ProjectRoot(piper_repo)
    )
    _mock_windows_junction(monkeypatch, piper_repo / voice.onnx_relative)
    with pytest.raises(JobError) as piper_exc:
        piper_adapter._verified_voice("voice_a", job)
    assert piper_exc.value.kind == JobErrorKind.MISSING_MODEL_ARTIFACT
    assert "junction" in str(piper_exc.value).lower()
    assert voice.onnx_relative in str(piper_exc.value).replace("\\", "/")


def test_tts_inspectors_setup_status_and_generation_handle_directory_permission_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PermissionError on index-tts, checkpoints, or piper_env directories reports unreadable instead of escaping."""
    import errno
    import orchestrator.adapters.tts.core as tts_core
    import orchestrator.adapters.tts.indextts2 as indextts2_mod
    import orchestrator.adapters.tts.piper as piper_mod
    from orchestrator.domain.entities import Job
    from orchestrator.platform.containment import ProjectRoot
    from orchestrator.platform.errors import JobError, JobErrorKind

    _isolate_env(monkeypatch, tmp_path)

    cfg_bytes = b"cfg: 1\n"
    gpt_bytes = b"gpt"
    monkeypatch.setattr(
        indextts2_mod,
        "INDEXTTS2_WEIGHT_PINS",
        (
            tts_core.IndexTTS2WeightPin(
                path="gpt.pth",
                size=len(gpt_bytes),
                sha256=hashlib.sha256(gpt_bytes).hexdigest(),
                source="test:gpt.pth",
            ),
        ),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_CONFIG_SHA256", hashlib.sha256(cfg_bytes).hexdigest())
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ())

    it2_repo = tmp_path / "it2_dir_perm"
    it2_py = it2_repo / tts_core.INDEXTTS2_PYTHON
    it2_py.parent.mkdir(parents=True)
    it2_py.write_bytes(b"py")
    (it2_repo / tts_core.INDEXTTS2_CHECKPOINTS).mkdir(parents=True)
    (it2_repo / tts_core.INDEXTTS2_CONFIG).write_bytes(cfg_bytes)
    (it2_repo / tts_core.INDEXTTS2_CHECKPOINTS / "gpt.pth").write_bytes(gpt_bytes)
    it2_git = it2_repo / tts_core.INDEXTTS2_REPOSITORY / ".git"
    it2_git.mkdir(parents=True)
    (it2_git / "HEAD").write_text(f"{tts_core.INDEXTTS2_COMMIT}\n", encoding="utf-8")

    onnx_bytes = b"piper-onnx"
    piper_cfg_bytes = b'{"sample_rate": 22050}'
    voice = tts_core.PiperVoice(
        voice_id="voice_a",
        gender="female",
        license="CC0-1.0",
        license_source="test",
        reuse_scope="ok",
        onnx_sha256=hashlib.sha256(onnx_bytes).hexdigest(),
        onnx_bytes=len(onnx_bytes),
        config_sha256=hashlib.sha256(piper_cfg_bytes).hexdigest(),
        sample_rate=22050,
    )
    monkeypatch.setattr(piper_mod, "load_piper_catalog", lambda: {"voice_a": voice})

    piper_repo = tmp_path / "piper_dir_perm"
    piper_py = piper_repo / tts_core.PIPER_PYTHON
    piper_py.parent.mkdir(parents=True)
    piper_py.write_bytes(b"py")
    (piper_repo / voice.onnx_relative).write_bytes(onnx_bytes)
    (piper_repo / voice.config_relative).write_bytes(piper_cfg_bytes)

    project_dir = tmp_path / "proj_dir_perm"
    project_dir.mkdir()
    settings = _isolated_settings(
        tmp_path,
        indextts2={
            "enabled": True,
            "required_vram_gb": 8.0,
            "required_ram_gb": 12.0,
            "required_disk_gb": 1.0,
        },
        piper={"enabled": True},
    )
    job = Job(job_id="j_perm", type="tts")
    it2_adapter = indextts2_mod.IndexTTS2Adapter(
        ProjectRoot(project_dir), settings, repository=ProjectRoot(it2_repo)
    )

    real_stat = Path.stat
    real_lstat = os.lstat
    real_is_symlink = Path.is_symlink

    # 1. Mock PermissionError from Path.stat() (which Path.exists() calls) on the directories themselves.
    denied_dirs = {
        os.path.normcase(str(it2_repo / tts_core.INDEXTTS2_REPOSITORY)),
        os.path.normcase(str(piper_repo / tts_core.WORK_DIRECTORY / "piper_env")),
    }

    def failing_dir_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(str(self)) in denied_dirs:
            raise PermissionError(errno.EACCES, "Mocked dir stat denied", str(self))
        return real_stat(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "stat", failing_dir_stat)

        it2_status = indextts2_mod.inspect_indextts2_runtime(it2_repo)
        assert it2_status.complete is False
        assert it2_status.partial_present is True
        assert any("unreadable" in item and "Mocked dir stat denied" in item for item in it2_status.issues)

        piper_status = piper_mod.inspect_piper_runtime(piper_repo)
        assert piper_status.complete is False
        assert piper_status.partial_present is True
        assert any("unreadable" in item and "Mocked dir stat denied" in item for item in piper_status.issues)

        it2_row = next(
            row for row in setup_mod.get_setup_status(settings, repo_root=it2_repo)["stages"]
            if row["stage"] == "indextts2"
        )
        assert it2_row["status"] == "misconfigured"
        assert "unreadable" in it2_row["reason"]
        assert "Mocked dir stat denied" in it2_row["reason"]

        piper_row = next(
            row for row in setup_mod.get_setup_status(settings, repo_root=piper_repo)["stages"]
            if row["stage"] == "piper"
        )
        assert piper_row["status"] == "misconfigured"
        assert "unreadable" in piper_row["reason"]
        assert "Mocked dir stat denied" in piper_row["reason"]

        with pytest.raises(JobError) as it2_gen_exc:
            it2_adapter._verify_runtime(None, job)  # type: ignore[arg-type]
        assert it2_gen_exc.value.kind == JobErrorKind.MISSING_MODEL_ARTIFACT

        # Also cover checkpoints directory itself raising PermissionError on stat().
        denied_dirs.clear()
        denied_dirs.add(os.path.normcase(str(it2_repo / tts_core.INDEXTTS2_CHECKPOINTS)))
        ckpt_status = indextts2_mod.inspect_indextts2_runtime(it2_repo)
        assert ckpt_status.complete is False
        assert ckpt_status.partial_present is True
        assert any("unreadable" in item and "Mocked dir stat denied" in item for item in ckpt_status.issues)
        with pytest.raises(JobError) as ckpt_gen_exc:
            it2_adapter._verify_runtime(None, job)  # type: ignore[arg-type]
        assert ckpt_gen_exc.value.kind == JobErrorKind.MISSING_MODEL_ARTIFACT

    # 2. Mock PermissionError from os.lstat / Path.is_symlink on the directories themselves.
    denied_link_dirs = {
        os.path.normcase(str(it2_repo / tts_core.INDEXTTS2_REPOSITORY)),
        os.path.normcase(str(piper_repo / tts_core.WORK_DIRECTORY / "piper_env")),
    }

    def failing_dir_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(os.fspath(path)) in denied_link_dirs:
            raise PermissionError(errno.EACCES, "Mocked dir link denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    def failing_dir_is_symlink(self: Path) -> bool:
        if os.path.normcase(str(self)) in denied_link_dirs:
            raise PermissionError(errno.EACCES, "Mocked dir link denied", str(self))
        return real_is_symlink(self)

    with monkeypatch.context() as mp:
        mp.setattr(os, "lstat", failing_dir_lstat)
        mp.setattr(Path, "is_symlink", failing_dir_is_symlink)

        it2_link_status = indextts2_mod.inspect_indextts2_runtime(it2_repo)
        assert it2_link_status.complete is False
        assert it2_link_status.partial_present is True
        assert any("unreadable" in item and "Mocked dir link denied" in item for item in it2_link_status.issues)

        piper_link_status = piper_mod.inspect_piper_runtime(piper_repo)
        assert piper_link_status.complete is False
        assert piper_link_status.partial_present is True
        assert any("unreadable" in item and "Mocked dir link denied" in item for item in piper_link_status.issues)

        it2_row = next(
            row for row in setup_mod.get_setup_status(settings, repo_root=it2_repo)["stages"]
            if row["stage"] == "indextts2"
        )
        assert it2_row["status"] == "misconfigured"
        assert "unreadable" in it2_row["reason"]
        assert "Mocked dir link denied" in it2_row["reason"]

        piper_row = next(
            row for row in setup_mod.get_setup_status(settings, repo_root=piper_repo)["stages"]
            if row["stage"] == "piper"
        )
        assert piper_row["status"] == "misconfigured"
        assert "unreadable" in piper_row["reason"]
        assert "Mocked dir link denied" in piper_row["reason"]

        with pytest.raises(JobError) as it2_link_gen_exc:
            it2_adapter._verify_runtime(None, job)  # type: ignore[arg-type]
        assert it2_link_gen_exc.value.kind == JobErrorKind.MISSING_MODEL_ARTIFACT
