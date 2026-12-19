from __future__ import annotations

import pytest

from orchestrator.platform.settings import Settings, SettingsError, parse_settings


def test_location_sandbox_has_wall_clock_and_persistent_profile_defaults() -> None:
    settings = Settings()
    sandbox = getattr(settings, "location_sandbox", None)

    assert sandbox is not None, (
        "Settings omitted the Location sandbox section; "
        f"observed fields {sorted(Settings.model_fields)!r}"
    )
    assert not any("wall_clock" in name.casefold() for name in sandbox.model_fields), (
        "Location sandbox retained a fixed wall-clock setting; "
        f"observed fields {sorted(sandbox.model_fields)!r}"
    )
    assert isinstance(sandbox.profile_name, str) and sandbox.profile_name.strip(), (
        "Location sandbox did not configure a persistent AppContainer profile name; "
        f"observed {sandbox.profile_name!r}"
    )
    assert not any("memory_limit" in name.casefold() for name in sandbox.model_fields), (
        "Location sandbox introduced a memory limit setting; "
        f"observed fields {sorted(sandbox.model_fields)!r}"
    )


def test_location_sandbox_rejects_unknown_memory_limit_setting() -> None:
    with pytest.raises(SettingsError) as caught:
        parse_settings({"location_sandbox": {"memory_limit_mb": 4096}})

    assert "location_sandbox.memory_limit_mb" in str(caught.value), (
        "unknown memory-limit setting was not identified as a rejected key; "
        f"observed {caught.value!s}"
    )

