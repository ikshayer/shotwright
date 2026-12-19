"""Opt-in TRELLIS ComfyUI settings, reservations and path verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.platform.settings import Settings, SettingsError, check_paths_exist, parse_settings

DETAILS = ("clutter", "standard", "hero")
RESERVATIONS = {
    "required_vram_gb": {"clutter": 3.0, "standard": 5.0, "hero": 7.0},
    "required_ram_gb": {"clutter": 6.0, "standard": 8.0, "hero": 11.0},
    "required_disk_gb": {"clutter": 2.0, "standard": 2.0, "hero": 2.0},
}


def _enabled(tmp_path: Path, **overrides: object) -> dict[str, object]:
    return {
        "enabled": True,
        "comfyui_root": str(tmp_path / "trellis-comfy"),
        "python_exe": str(tmp_path / "trellis-comfy" / ".venv" / "Scripts" / "python.exe"),
        "rembg_model_path": str(tmp_path / "weights" / "bria-rmbg.onnx"),
        "port": 8189,
        **RESERVATIONS,
        **overrides,
    }


def _parse(section: dict[str, object], *, tmp_path: Path | None = None):
    values: dict[str, object] = {"trellis": section}
    if tmp_path is not None:
        values["project_root"] = str(tmp_path / "projects")
    return parse_settings(values)


def test_trellis_defaults_disabled_without_job_deadlines() -> None:
    settings = Settings()
    section = settings.trellis
    assert section.enabled is False
    assert section.port == 8189
    assert not hasattr(section, "startup_allowance_seconds")
    assert not hasattr(section, "execution_timeout_seconds")


def test_complete_enabled_section_preserves_paths_and_per_detail_reservations(tmp_path: Path) -> None:
    settings = _parse(_enabled(tmp_path), tmp_path=tmp_path)
    section = settings.trellis
    assert section.enabled is True
    assert section.comfyui_root == Path(_enabled(tmp_path)["comfyui_root"])
    assert section.python_exe == Path(_enabled(tmp_path)["python_exe"])
    assert section.rembg_model_path == Path(_enabled(tmp_path)["rembg_model_path"])
    assert section.port == 8189
    for key, values in RESERVATIONS.items():
        assert getattr(section, key) == values


@pytest.mark.parametrize("missing", [
    "comfyui_root", "python_exe", "rembg_model_path", "required_vram_gb",
    "required_ram_gb", "required_disk_gb",
])
def test_enabled_trellis_requires_every_path_and_reservation(tmp_path: Path, missing: str) -> None:
    section = _enabled(tmp_path)
    del section[missing]
    with pytest.raises(SettingsError):
        _parse(section)


@pytest.mark.parametrize("field", tuple(RESERVATIONS))
@pytest.mark.parametrize("detail", DETAILS)
@pytest.mark.parametrize("bad", [0, -0.1, True, "5", float("nan"), float("inf")])
def test_each_detail_reservation_is_strict_finite_and_positive(
    tmp_path: Path, field: str, detail: str, bad: object,
) -> None:
    values = {name: dict(per_detail) for name, per_detail in RESERVATIONS.items()}
    values[field][detail] = bad
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **values))


@pytest.mark.parametrize("field", tuple(RESERVATIONS))
@pytest.mark.parametrize("missing_detail", DETAILS)
def test_each_detail_level_must_have_an_explicit_reservation(
    tmp_path: Path, field: str, missing_detail: str,
) -> None:
    values = {name: dict(per_detail) for name, per_detail in RESERVATIONS.items()}
    del values[field][missing_detail]
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **values))


@pytest.mark.parametrize("field", ["comfyui_root", "python_exe", "rembg_model_path"])
@pytest.mark.parametrize("relative", ["weights/model.onnx", "./python.exe", "..\\runtime\\ComfyUI"])
def test_enabled_trellis_paths_must_be_absolute(
    tmp_path: Path, field: str, relative: str,
) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **{field: relative}))


def test_trellis_port_must_not_collide_with_the_main_comfyui_port(tmp_path: Path) -> None:
    with pytest.raises(SettingsError):
        parse_settings({
            "binaries": {"comfyui_port": 8189},
            "trellis": _enabled(tmp_path, port=8189),
        })
    assert _parse(_enabled(tmp_path, port=8190)).trellis.port == 8190


def test_verify_paths_reports_missing_trellis_install_python_and_bria_file(tmp_path: Path) -> None:
    # Settings parsing remains pure; path existence is a startup check.
    settings = _parse(_enabled(tmp_path), tmp_path=tmp_path)
    issues = check_paths_exist(settings)
    keys = {issue.key for issue in issues}
    assert {"trellis.comfyui_root", "trellis.python_exe", "trellis.rembg_model_path"} <= keys


def test_verify_paths_accepts_existing_absolute_trellis_install_and_model(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    main_comfy = tmp_path / "main-comfy"
    main_comfy.mkdir()
    weights = tmp_path / "image-weights"
    weights.mkdir()
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fixture binary")
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"fixture binary")
    trellis_root = tmp_path / "trellis-comfy"
    trellis_root.mkdir()
    python_exe = trellis_root / ".venv" / "Scripts" / "python.exe"
    python_exe.parent.mkdir(parents=True)
    python_exe.write_bytes(b"fixture interpreter")
    rembg = tmp_path / "weights" / "bria-rmbg.onnx"
    rembg.parent.mkdir()
    rembg.write_bytes(b"fixture model")
    section = _enabled(
        tmp_path,
        comfyui_root=str(trellis_root), python_exe=str(python_exe), rembg_model_path=str(rembg),
    )
    settings = parse_settings({
        "project_root": str(projects),
        "binaries": {
            "blender_exe": str(blender), "ffmpeg_exe": str(ffmpeg),
            "comfyui_root": str(main_comfy), "comfyui_port": 8188,
        },
        "image_models": {"weights_dir": str(weights)},
        "trellis": section,
    })
    issues = check_paths_exist(settings)
    trellis_issues = [issue for issue in issues if issue.key.startswith("trellis.")]
    assert trellis_issues == []
