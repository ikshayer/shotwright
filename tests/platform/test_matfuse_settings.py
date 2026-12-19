"""MatFuse runtime settings from PROP_GENERATION_CONTRACT.md §5."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.platform.settings import Settings, SettingsError, check_paths_exist, parse_settings


RESERVATIONS = {
    "required_vram_gb": 3.0,
    "required_ram_gb": 4.0,
    "required_disk_gb": 0.1,
}
PATH_FIELDS = ("python_exe", "model_dir", "clip_dir")


def _enabled(tmp_path: Path, **overrides: object) -> dict[str, object]:
    python_exe = tmp_path / "matfuse-python.exe"
    python_exe.write_bytes(b"test executable")
    model_dir = tmp_path / "model"
    clip_dir = tmp_path / "clip"
    model_dir.mkdir(exist_ok=True)
    clip_dir.mkdir(exist_ok=True)
    return {
        "enabled": True,
        **RESERVATIONS,
        "python_exe": str(python_exe),
        "model_dir": str(model_dir),
        "clip_dir": str(clip_dir),
        **overrides,
    }


def _parse(section: dict[str, object]) -> Settings:
    return parse_settings({"matfuse": section})


def test_matfuse_is_disabled_without_paths_or_reservations() -> None:
    settings = Settings()

    assert settings.matfuse.enabled is False
    assert all(getattr(settings.matfuse, key) is None for key in PATH_FIELDS)
    assert all(getattr(settings.matfuse, key) is None for key in RESERVATIONS)


def test_complete_enabled_matfuse_section_uses_contract_values(tmp_path: Path) -> None:
    section = _parse(_enabled(tmp_path)).matfuse

    assert section.enabled is True
    assert (section.required_vram_gb, section.required_ram_gb, section.required_disk_gb) == (3, 4, 0.1)
    assert section.python_exe == tmp_path / "matfuse-python.exe"
    assert section.model_dir == tmp_path / "model"
    assert section.clip_dir == tmp_path / "clip"
    assert not hasattr(section, "execution_timeout_seconds")


@pytest.mark.parametrize("key", [*PATH_FIELDS, *RESERVATIONS])
def test_enabled_matfuse_requires_each_path_and_reservation(tmp_path: Path, key: str) -> None:
    section = _enabled(tmp_path)
    del section[key]

    with pytest.raises(SettingsError):
        _parse(section)


@pytest.mark.parametrize("key", RESERVATIONS)
@pytest.mark.parametrize("bad", [True, "3", 0, -1, float("nan"), float("inf"), float("-inf")])
def test_matfuse_reservations_are_strict_finite_positive_numbers(
    tmp_path: Path, key: str, bad: object,
) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **{key: bad}))


@pytest.mark.parametrize("key", PATH_FIELDS)
@pytest.mark.parametrize("relative", ["runtime/python.exe", "model", "..\\clip"])
def test_enabled_matfuse_paths_must_be_absolute(
    tmp_path: Path, key: str, relative: str,
) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **{key: relative}))


@pytest.mark.parametrize("key", PATH_FIELDS)
def test_matfuse_verify_paths_reports_missing_configured_paths(tmp_path: Path, key: str) -> None:
    section = _enabled(tmp_path)
    missing = tmp_path / f"missing-{key}"
    section[key] = str(missing)
    settings = _parse(section)

    issues = [item for item in check_paths_exist(settings) if item.key.startswith("matfuse.")]

    assert issues and any(key in item.key for item in issues), (
        f"verify_paths did not report missing MatFuse {key}: {issues!r}"
    )


@pytest.mark.parametrize("bad", [0, -1, True, "300", float("nan"), float("inf")])
def test_legacy_matfuse_timeout_is_ignored(tmp_path: Path, bad: object) -> None:
    section = _parse(_enabled(tmp_path, execution_timeout_seconds=bad)).matfuse
    assert not hasattr(section, "execution_timeout_seconds")


def test_disabled_matfuse_needs_no_runtime_configuration() -> None:
    assert _parse({"enabled": False}).matfuse.enabled is False

