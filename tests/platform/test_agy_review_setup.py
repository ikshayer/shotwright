"""Setup readiness and explicit-consent tests for agy review."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import orchestrator.platform.setup as setup_under_test
from orchestrator.platform.settings import Settings, SettingsError, parse_settings


def _stage(settings: Settings, repo_root: Path) -> dict:
    rows = setup_under_test.get_setup_status(settings, repo_root=repo_root)["stages"]
    return next(row for row in rows if row["stage"] == "agy_review")


def _fake_executable(tmp_path: Path) -> Path:
    executable = tmp_path / "agy.exe"
    executable.write_text("test sentinel; never executed", encoding="utf-8")
    executable.chmod(0o755)
    return executable


def test_agy_review_settings_defaults_and_valid_overrides() -> None:
    defaults = Settings().agy_review
    assert defaults.executable == "agy"
    assert defaults.model == "gemini-4-hydrogen-high"
    assert not hasattr(defaults, "timeout_sec")
    assert defaults.upload_consent is False

    configured = parse_settings({"agy_review": {
        "executable": "D:/tools/agy.exe",
        "model": "gemini-4-hydrogen-high",
        "upload_consent": True,
    }})
    assert configured.agy_review.executable == "D:/tools/agy.exe"
    assert configured.agy_review.upload_consent is True


@pytest.mark.parametrize("section", [
    {"upload_consent": "yes"},
    {"unknown_setting": True},
])
def test_agy_review_settings_reject_invalid_overrides(section: dict) -> None:
    with pytest.raises(SettingsError):
        parse_settings({"agy_review": section})


def test_stage_is_ready_only_after_help_succeeds_and_consent_is_true(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    executable = _fake_executable(tmp_path)
    probes: list[Path] = []
    monkeypatch.setattr(
        setup_under_test, "probe_agy_help",
        lambda path, *, timeout_sec=10: (probes.append(path) or True, "help succeeded"),
    )

    no_consent = Settings(agy_review={"executable": str(executable), "upload_consent": False})
    row = _stage(no_consent, tmp_path)
    assert row["status"] != "ready"
    assert "consent" in (row["reason"] + row["next_step"]).lower()
    assert probes == [executable]

    probes.clear()
    consented = Settings(agy_review={"executable": str(executable), "upload_consent": True})
    row = _stage(consented, tmp_path)
    assert row["status"] == "ready"
    assert probes == [executable]


def test_failed_help_probe_keeps_stage_not_ready_and_reports_the_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    executable = _fake_executable(tmp_path)
    monkeypatch.setattr(
        setup_under_test, "probe_agy_help", lambda _path, *, timeout_sec=10: (False, "exit code 3"),
    )
    settings = Settings(agy_review={"executable": str(executable), "upload_consent": True})
    row = _stage(settings, tmp_path)
    assert row["status"] != "ready"
    assert "exit code 3" in row["reason"] or "help" in row["next_step"].lower()


def test_setup_status_does_not_check_login_or_quota(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    executable = _fake_executable(tmp_path)
    calls: list[Path] = []

    def only_help(path: Path, *, timeout_sec: float = 10) -> tuple[bool, str]:
        calls.append(path)
        return True, "help only"

    monkeypatch.setattr(setup_under_test, "probe_agy_help", only_help)
    settings = Settings(agy_review={"executable": str(executable), "upload_consent": True})
    _stage(settings, tmp_path)
    assert calls == [executable]


def test_help_probe_uses_only_the_help_argument_with_a_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    executable = _fake_executable(tmp_path)
    calls: list[tuple[list[str], dict]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, dict(kwargs)))
        return SimpleNamespace(returncode=0, stdout="Usage: agy", stderr="")

    monkeypatch.setattr(setup_under_test.subprocess, "run", fake_run)
    ok, message = setup_under_test.probe_agy_help(executable)
    assert ok is True
    assert "agy" in message.lower()
    assert len(calls) == 1
    assert calls[0][0] == [str(executable), "--help"]
    assert calls[0][1].get("timeout") is not None
    assert calls[0][1].get("shell", False) is False


def test_missing_executable_does_not_run_help_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    missing_executable = tmp_path / "missing-agy.exe"
    monkeypatch.setattr(
        setup_under_test, "probe_agy_help",
        lambda *_args, **_kwargs: pytest.fail("help probe must not run without a resolved executable"),
    )
    settings = Settings(agy_review={"executable": str(missing_executable)})
    row = _stage(settings, tmp_path)
    assert row["status"] != "ready"
    assert "agy" in (row["reason"] + row["next_step"]).lower()

def test_legacy_agy_timeout_is_ignored_not_enforced() -> None:
    configured = parse_settings({"agy_review": {"timeout_sec": 90}})
    assert not hasattr(configured.agy_review, "timeout_sec")
