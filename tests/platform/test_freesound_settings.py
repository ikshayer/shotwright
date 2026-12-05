"""[freesound] settings are bounded, explicit and never hold secrets (contract §3, A1.7)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from orchestrator.platform.settings import Settings, SettingsError, parse_settings

MIB = 1024 * 1024


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake user home, so absolute token paths are valid wherever the suite runs."""
    fake = tmp_path / "home"
    (fake / ".freesound").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake))
    return fake


def _enabled(home: Path, **overrides: Any) -> dict[str, Any]:
    return {
        "freesound": {
            "enabled": True,
            "api_terms_basis": "non_commercial",
            "token_file": str(home / ".freesound" / "token.json"),
            **overrides,
        }
    }


def test_defaults_are_disabled_and_operationally_bounded() -> None:
    section = parse_settings({}).freesound
    assert section.enabled is False
    assert section.api_terms_basis is None, "the terms basis has no default"
    assert section.token_file is None
    assert section.user_agent == "cctv-pipeline/0.1"
    assert section.request_timeout_seconds == 30
    assert section.max_attempts == 3
    assert section.max_download_bytes == 100 * MIB


def test_a_fully_specified_enabled_section_parses(home: Path) -> None:
    section = parse_settings(_enabled(home)).freesound
    assert section.enabled is True
    assert section.api_terms_basis == "non_commercial"
    assert section.token_file == home / ".freesound" / "token.json"


@pytest.mark.parametrize("basis", ["non_commercial", "commercial_licence"])
def test_both_documented_terms_bases_are_accepted(home: Path, basis: str) -> None:
    assert parse_settings(_enabled(home, api_terms_basis=basis)).freesound.api_terms_basis == basis


@pytest.mark.parametrize("basis", ["commercial", "free", "NON_COMMERCIAL", "", "none", 1, True])
def test_an_unknown_terms_basis_is_rejected(home: Path, basis: object) -> None:
    with pytest.raises(SettingsError):
        parse_settings(_enabled(home, api_terms_basis=basis))


def test_enabled_requires_a_terms_basis(home: Path) -> None:
    raw = _enabled(home)
    del raw["freesound"]["api_terms_basis"]
    with pytest.raises(SettingsError):
        parse_settings(raw)
    raw["freesound"]["api_terms_basis"] = None
    with pytest.raises(SettingsError):
        parse_settings(raw)


def test_enabled_requires_a_token_file(home: Path) -> None:
    raw = _enabled(home)
    del raw["freesound"]["token_file"]
    with pytest.raises(SettingsError):
        parse_settings(raw)
    raw["freesound"]["token_file"] = None
    with pytest.raises(SettingsError):
        parse_settings(raw)


@pytest.mark.parametrize("relative", ["token.json", "./token.json", "../token.json", "tokens/t"])
def test_a_relative_token_file_is_rejected(home: Path, relative: str) -> None:
    with pytest.raises(SettingsError):
        parse_settings(_enabled(home, token_file=relative))


def test_a_disabled_section_needs_no_terms_basis_or_token_file() -> None:
    assert parse_settings({"freesound": {"enabled": False}}).freesound.enabled is False


@pytest.mark.parametrize(
    "value", ["other/1.0", "agent", "cctv-pipeline/1\rX", "cctv-pipeline/1\nX"]
)
def test_user_agent_must_name_the_application_and_reject_line_breaks(
    home: Path, value: str
) -> None:
    with pytest.raises(SettingsError):
        parse_settings(_enabled(home, user_agent=value))


@pytest.mark.parametrize(("field", "value"), [
    ("request_timeout_seconds", 0),
    ("request_timeout_seconds", -1),
    ("request_timeout_seconds", math.inf),
    ("request_timeout_seconds", math.nan),
    ("max_attempts", 0),
    ("max_attempts", 6),
    ("max_download_bytes", 0),
    ("max_download_bytes", MIB - 1),
    ("max_download_bytes", -1),
])
def test_bounds_reject_invalid_values(home: Path, field: str, value: object) -> None:
    with pytest.raises(SettingsError):
        parse_settings(_enabled(home, **{field: value}))


@pytest.mark.parametrize(("field", "value"), [
    ("request_timeout_seconds", 0.5),
    ("max_attempts", 1),
    ("max_attempts", 5),
    ("max_download_bytes", MIB),
])
def test_bounds_accept_their_edges(home: Path, field: str, value: object) -> None:
    assert getattr(parse_settings(_enabled(home, **{field: value})).freesound, field) == value


def test_unknown_setting_is_rejected_without_echoing_its_value(home: Path) -> None:
    secret = "never-print-this-freesound-secret"
    with pytest.raises(SettingsError) as caught:
        parse_settings(_enabled(home, unexpected=secret))
    assert secret not in str(caught.value)


def test_credential_keys_hold_environment_variable_names(home: Path) -> None:
    configured = parse_settings({
        **_enabled(home),
        "credentials": {
            "freesound_client_id": "FREESOUND_CLIENT_ID",
            "freesound_client_secret": "FREESOUND_API",
        },
    })
    assert configured.credentials["freesound_client_id"] == "FREESOUND_CLIENT_ID"
    assert configured.credentials["freesound_client_secret"] == "FREESOUND_API"


def test_a_credential_value_that_looks_like_a_secret_is_rejected_unechoed(home: Path) -> None:
    secret = "abc def=not-an-env-name!"
    with pytest.raises(SettingsError) as caught:
        parse_settings({**_enabled(home), "credentials": {"freesound_client_secret": secret}})
    assert secret not in str(caught.value)


def test_credential_values_never_reach_settings_serialisation(
    home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client_secret, token = "client-secret-value-0001", "runtime-token-value-0002"
    monkeypatch.setenv("TEST_FS_SECRET", client_secret)
    settings = Settings(
        project_root=tmp_path / "project",
        credentials={"freesound_client_secret": "TEST_FS_SECRET"},
        freesound=_enabled(home)["freesound"],
    )
    settings.register_runtime_secret(token)
    dumped = settings.model_dump_json()
    assert client_secret not in dumped and token not in dumped
    assert client_secret not in repr(settings) and token not in repr(settings)
    assert json.dumps(settings.model_dump(mode="json"))
    assert {client_secret, token} <= set(settings.diagnostic_secrets())
