"""Settings contract for the opt-in local Stable Audio 3 Medium generator ([stable_audio]).

Written from AUDIO_SOURCES_CONTRACT.md section 3 as amended by A1.4 and A1.5.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from orchestrator.platform.settings import Settings, SettingsError, parse_settings

RESERVATIONS = {"required_vram_gb": 6.5, "required_ram_gb": 6.0, "required_disk_gb": 12.0}


def _enabled(tmp_path: Path, **overrides: object) -> dict[str, object]:
    return {
        "enabled": True, **RESERVATIONS,
        "checkpoint_path": str(tmp_path / "checkpoints" / "stable_audio_3_medium.safetensors"),
        "text_encoder_path": str(tmp_path / "text_encoders" / "t5gemma_b_b_ul2.safetensors"),
        **overrides,
    }


def _parse(section: dict[str, object]) -> Settings:
    return parse_settings({"stable_audio": section})


def test_stable_audio_is_disabled_by_default_with_no_paths() -> None:
    section = Settings().stable_audio
    assert section.enabled is False
    assert section.checkpoint_path is None and section.text_encoder_path is None


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(SettingsError):
        _parse({"not_a_setting": 1})


def test_a_complete_enabled_section_is_accepted(tmp_path: Path) -> None:
    section = _parse(_enabled(tmp_path)).stable_audio
    assert section.enabled is True
    assert (section.required_vram_gb, section.required_ram_gb, section.required_disk_gb) == (6.5, 6.0, 12.0)
    assert section.checkpoint_path == tmp_path / "checkpoints" / "stable_audio_3_medium.safetensors"
    assert section.text_encoder_path == tmp_path / "text_encoders" / "t5gemma_b_b_ul2.safetensors"


@pytest.mark.parametrize("absent", RESERVATIONS)
def test_enabled_requires_each_reservation(tmp_path: Path, absent: str) -> None:
    section = _enabled(tmp_path)
    del section[absent]
    with pytest.raises(SettingsError):
        _parse(section)


@pytest.mark.parametrize("key", RESERVATIONS)
@pytest.mark.parametrize("bad", [True, "6", float("nan"), float("inf"), float("-inf"), 0, -0.1])
def test_reservations_are_strict_finite_positive_numbers(tmp_path: Path, key: str, bad: object) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **{key: bad}))


@pytest.mark.parametrize("key", ["checkpoint_path", "text_encoder_path"])
def test_enabled_requires_each_weight_path(tmp_path: Path, key: str) -> None:
    section = _enabled(tmp_path)
    del section[key]
    with pytest.raises(SettingsError):
        _parse(section)
    section[key] = None
    with pytest.raises(SettingsError):
        _parse(section)


@pytest.mark.parametrize("key", ["checkpoint_path", "text_encoder_path"])
@pytest.mark.parametrize("relative", ["weights/model.safetensors", "model.safetensors", "./model.safetensors",
                                      "..\\model.safetensors"])
def test_weight_paths_must_be_absolute(tmp_path: Path, key: str, relative: str) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **{key: relative}))


@pytest.mark.parametrize("key", ["checkpoint_path", "text_encoder_path"])
def test_a_relative_weight_path_is_refused_even_while_disabled(tmp_path: Path, key: str) -> None:
    """ASSUMPTION: 'Both must be absolute' (A1.4) applies whenever a path is given, enabled or not."""
    with pytest.raises(SettingsError):
        _parse({"enabled": False, key: "weights/model.safetensors"})


def test_a_disabled_section_needs_no_reservations_or_paths() -> None:
    assert _parse({"enabled": False}).stable_audio.enabled is False


@pytest.mark.parametrize("key", ["startup_allowance_seconds", "execution_timeout_seconds"])
@pytest.mark.parametrize("bad", [0, -0.1, float("nan"), float("inf"), True, "30"])
def test_timeouts_are_strict_finite_positive_numbers(tmp_path: Path, key: str, bad: object) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, **{key: bad}))


def test_timeout_defaults_follow_the_contract() -> None:
    section = Settings().stable_audio
    assert section.execution_timeout_seconds == 600
    # A1.5: derived from verification.json as total wall (169.328 s) minus summed per-clip
    # generation (13.3 + 8.05 + 6.25 = 27.6 s) = 141.7 s, so a default below it would be
    # shorter than the measured pin hashing plus boot. ASSUMPTION: anything from the
    # derivation up to the execution timeout is a faithful reading of the amendment.
    assert math.isfinite(section.startup_allowance_seconds)
    assert 141.7 <= section.startup_allowance_seconds <= section.execution_timeout_seconds


def test_max_seconds_defaults_to_30() -> None:
    assert Settings().stable_audio.max_seconds == 30


@pytest.mark.parametrize("seconds", [1, 5.5, 30, 30.0])
def test_max_seconds_accepts_sensible_values(tmp_path: Path, seconds: float) -> None:
    assert _parse(_enabled(tmp_path, max_seconds=seconds)).stable_audio.max_seconds == seconds


@pytest.mark.parametrize("bad", [0, -1, -0.5, float("nan"), float("inf"), True, "30", None])
def test_max_seconds_rejects_non_positive_or_non_numeric(tmp_path: Path, bad: object) -> None:
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, max_seconds=bad))


def test_max_seconds_has_a_ceiling_the_model_cannot_exceed(tmp_path: Path) -> None:
    """Section 3: validated <= the measured model maximum.

    ASSUMPTION: the maximum is not yet measured (section 1), so only an absurd value is
    asserted to be refused; the exact ceiling is the parent's to set after live verification.
    """
    with pytest.raises(SettingsError):
        _parse(_enabled(tmp_path, max_seconds=1e9))
