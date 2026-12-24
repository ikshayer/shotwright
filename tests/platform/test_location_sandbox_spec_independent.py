"""Independent spec tests: Location sandbox settings, readiness and non-Windows fail-closed.

No test creates an AppContainer profile, changes an ACL or launches a process.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from orchestrator.adapters.blender import appcontainer
from orchestrator.platform import setup
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings, SettingsError, parse_settings


def _posix_os(module):
    """A stand-in for ``module.os`` that reports a non-Windows platform."""
    proxy = types.SimpleNamespace(**{name: getattr(os, name) for name in dir(os)})
    proxy.name = "posix"
    return proxy


# --- settings -------------------------------------------------------------------

def test_defaults_are_the_contracted_values() -> None:
    sandbox = Settings().location_sandbox
    assert sandbox.profile_name == "Shotwright.LocationBuilds"


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_legacy_wall_clock_values_are_ignored(seconds: float) -> None:
    sandbox = parse_settings({"location_sandbox": {"wall_clock_seconds": seconds}}).location_sandbox
    assert not hasattr(sandbox, "wall_clock_seconds")


@pytest.mark.parametrize("name", ["", "has space", "a/b", "x" * 65, "ünï"])
def test_profile_name_must_be_a_safe_name(name: str) -> None:
    with pytest.raises((SettingsError, ValueError)):
        parse_settings({"location_sandbox": {"profile_name": name}})


def test_legacy_wall_clock_is_ignored_and_profile_name_can_be_overridden() -> None:
    sandbox = parse_settings(
        {"location_sandbox": {"wall_clock_seconds": 30, "profile_name": "Other.Profile-1"}}
    ).location_sandbox
    assert sandbox.profile_name == "Other.Profile-1"
    assert not hasattr(sandbox, "wall_clock_seconds")


@pytest.mark.parametrize("key", ["memory_limit_mb", "memory_limit_bytes", "max_memory", "memory_mb"])
def test_there_is_no_memory_limit_setting(key: str) -> None:
    assert not any("mem" in field for field in Settings().location_sandbox.model_fields)
    with pytest.raises(SettingsError):
        parse_settings({"location_sandbox": {key: 1024}})


# --- fail closed off Windows ----------------------------------------------------

def test_every_sandbox_entry_point_refuses_off_windows(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(appcontainer, "os", _posix_os(appcontainer))
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"x")

    calls = [
        lambda: appcontainer.ensure_appcontainer_profile("Shotwright.LocationBuilds"),
        lambda: appcontainer.check_blender_appcontainer_readiness(exe),
        lambda: appcontainer.launch_appcontainer_process(
            ["blender"], profile_sid=0, cwd=tmp_path, environment={},
            stdout_path=tmp_path / "o", stderr_path=tmp_path / "e",
        ),
    ]
    for call in calls:
        with pytest.raises(JobError) as caught:
            call()
        assert caught.value.kind is JobErrorKind.WORKER_UNREACHABLE
        assert "unavailable on this platform" in str(caught.value)
    assert not (tmp_path / "o").exists(), "a refused launch must not create output files"


def test_readiness_reports_not_ready_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(setup, "os", _posix_os(setup))
    ready, reason, next_step = setup._location_sandbox_readiness(Settings())
    assert ready is False
    assert "unavailable on this platform" in reason
    assert next_step


# --- readiness is read-only -----------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="exercises the Windows readiness path")
@pytest.mark.parametrize("acl_text, expect_ready", [
    ("C:\\Blender ALL APPLICATION PACKAGES:(OI)(CI)(RX)\n", True),
    ("C:\\Blender BUILTIN\\Users:(OI)(CI)(RX)\n", False),
])
def test_readiness_only_reads_the_acl_and_never_creates_profiles_or_grants(
    monkeypatch, tmp_path: Path, acl_text: str, expect_ready: bool,
) -> None:
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"x")
    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen.append([str(item) for item in argv])
        return types.SimpleNamespace(returncode=0, stdout=acl_text, stderr="")

    def forbidden(*args, **kwargs):
        raise AssertionError("readiness must not touch AppContainer profiles or ACLs")

    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    for name in ("ensure_appcontainer_profile", "grant_run_access",
                 "launch_appcontainer_process", "prepare_profile_caches"):
        monkeypatch.setattr(appcontainer, name, forbidden)

    settings = parse_settings({"binaries": {"blender_exe": str(exe)}})
    ready, _reason, next_step = setup._location_sandbox_readiness(settings)

    assert ready is expect_ready
    assert seen, "readiness should inspect the Blender directory ACL"
    for argv in seen:
        assert argv[0].lower().startswith("icacls")
        lowered = " ".join(argv).lower()
        assert "/grant" not in lowered and "/deny" not in lowered
        assert "/remove" not in lowered and "/setowner" not in lowered
        assert "/reset" not in lowered and "/inheritance" not in lowered
    if not expect_ready:
        assert "icacls" in next_step, "the fix is advised to the operator, not applied"
