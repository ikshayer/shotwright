"""S2a items 5 (Sketchfab token hint, setup_status) and 6 (lighting guidance).

Written from the S2a brief only. Provider HTTP is faked; no sockets, Blender or GPU.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters.assets.models import AssetSearchRequest
from orchestrator.api import mcp
from orchestrator.domain.entities import Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import get_setup_status
from orchestrator.service.sourcing import search_assets
from orchestrator.store.json_store import ProjectStore

MODEL_UID = "a" * 32
CC0_UID = "7c23a1ba438d4306920229c12afcb5f9"
SECRET = "sf-SECRET-token-0123456789abcdef"
ENV_NAME = "S2A_TEST_SKETCHFAB_TOKEN"


class FakeSketchfabHTTP:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def get_json(self, url: str, *, authenticated: bool = False) -> dict[str, Any]:
        self.calls.append((url, authenticated))
        if url.endswith("/v3/licenses"):
            return {"results": [{
                "uri": f"https://api.sketchfab.com/v3/licenses/{CC0_UID}", "slug": "cc0",
                "url": "https://creativecommons.org/publicdomain/zero/1.0/",
            }]}
        if "/v3/search" in url:
            return {"results": [{
                "uid": MODEL_UID, "name": "Synthetic stove", "isDownloadable": True,
                "user": {"displayName": "Example Artist", "profileUrl": "https://sketchfab.com/example"},
                "license": {"uid": CC0_UID, "slug": "cc0"},
            }], "next": None}
        raise AssertionError(f"unexpected Sketchfab request: {url}")

    def get_bytes(self, url: str, **_kwargs: Any) -> bytes:  # pragma: no cover - never reached
        raise AssertionError(f"search must not download: {url}")


def _store(settings: Settings) -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="Sketchfab", output_profile="dvr-2005"), expected_version=0)
    return store


def _search(settings: Settings):
    request = AssetSearchRequest(provider="sketchfab", q="stove", asset_type="model")
    return search_assets(_store(settings), settings, request, http=FakeSketchfabHTTP())


@pytest.fixture
def bare_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv(ENV_NAME, raising=False)
    root = tmp_path / "project"
    root.mkdir()
    return Settings(project_root=root)


@pytest.fixture
def token_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv(ENV_NAME, SECRET)
    root = tmp_path / "project"
    root.mkdir()
    return Settings(project_root=root, credentials={"sketchfab": ENV_NAME})


# --- Sketchfab results without a credential --------------------------------------------------


def test_sketchfab_results_without_a_token_say_a_token_is_needed(bare_settings: Settings) -> None:
    result = _search(bare_settings)

    assert result.results, "the fake catalogue returned one downloadable model"
    dumped = json.dumps(result.model_dump(mode="json")).casefold()
    assert "needs a sketchfab token" in dumped or "needs a token" in dumped
    for item in result.model_dump(mode="json")["results"]:
        assert "token" in json.dumps(item).casefold(), "every result must carry the hint"


def test_sketchfab_hint_says_how_to_set_the_token_without_leaking_a_value(
    bare_settings: Settings,
) -> None:
    dumped = json.dumps(_search(bare_settings).model_dump(mode="json")).casefold()

    assert "credentials" in dumped or "token_file" in dumped or "environment variable" in dumped


def test_sketchfab_results_with_a_token_do_not_carry_the_needs_a_token_hint(
    token_settings: Settings,
) -> None:
    dumped = json.dumps(_search(token_settings).model_dump(mode="json")).casefold()

    assert "needs a sketchfab token" not in dumped
    assert "needs a token" not in dumped


def test_no_credential_value_appears_in_search_output(token_settings: Settings) -> None:
    assert SECRET not in json.dumps(_search(token_settings).model_dump(mode="json"))


# --- setup_status lists Sketchfab as optional ------------------------------------------------


def _rows(settings: Settings, tmp_path: Path) -> dict[str, dict[str, Any]]:
    status = get_setup_status(settings, repo_root=tmp_path)
    return {row["stage"]: row for row in status["stages"]}


def test_setup_status_lists_sketchfab_as_an_optional_stage(
    bare_settings: Settings, tmp_path: Path,
) -> None:
    rows = _rows(bare_settings, tmp_path)

    assert "sketchfab" in rows
    assert rows["sketchfab"]["optional"] is True
    assert rows["sketchfab"]["status"] != "ready"
    assert "token" in json.dumps(rows["sketchfab"]).casefold()


def test_a_missing_sketchfab_token_does_not_block_required_setup(
    bare_settings: Settings, tmp_path: Path,
) -> None:
    with_row = get_setup_status(bare_settings, repo_root=tmp_path)
    without = [row for row in with_row["stages"] if row["stage"] != "sketchfab"]
    required_without = all(
        row["status"] in {"ready", "unverified"} for row in without if not row["optional"]
    )
    required_with = all(
        row["status"] in {"ready", "unverified"}
        for row in with_row["stages"] if not row["optional"]
    )
    assert required_with == required_without


def test_setup_status_is_ready_for_sketchfab_with_a_token_and_never_shows_it(
    token_settings: Settings, tmp_path: Path,
) -> None:
    status = get_setup_status(token_settings, repo_root=tmp_path)
    rows = {row["stage"]: row for row in status["stages"]}

    assert rows["sketchfab"]["status"] == "ready"
    assert SECRET not in json.dumps(status)


def test_the_http_setup_status_operation_mentions_sketchfab_optional(client: Any) -> None:
    from .conftest import TOKEN, TOKEN_HEADER

    response = client.get("/setup-status", headers={TOKEN_HEADER: TOKEN})

    assert response.status_code == 200, response.text
    rows = {row["stage"]: row for row in response.json()["stages"]}
    assert rows["sketchfab"]["optional"] is True


# --- 6. scene_realism lighting guidance -------------------------------------------------------


def _guide() -> str:
    resources_dir = Path(mcp.__file__).resolve().parent / "mcp_resources"
    entry = next(r for r in mcp.REFERENCE_RESOURCES if r.slug == "scene-realism")
    return (resources_dir / entry.file).read_text(encoding="utf-8")


def test_guide_no_longer_recommends_a_1000_w_per_m2_sun() -> None:
    text = _guide()
    for line in re.split(r"(?<=[.!?])\s+|\n", text):
        if re.search(r"\b1000\s*W\s*/\s*m", line, re.IGNORECASE):
            lowered = line.casefold()
            recommends = re.search(
                r"\b(start|begin|try|use|set|default)\b", lowered,
            ) and not re.search(r"overexpos|too bright|rendered|measured|blown|0\.9", lowered)
            assert not recommends, f"guide still recommends a 1000 W/m^2 sun: {line!r}"


def test_guide_drops_the_old_weather_ladder() -> None:
    text = _guide()
    assert not re.search(r"1000\s*W/m.{0,40}clear weather", text, re.IGNORECASE | re.DOTALL)
    assert not re.search(r"500\s*W/m.{0,10}cloudy", text, re.IGNORECASE)
    assert not re.search(r"200\s*W/m.{0,10}overcast", text, re.IGNORECASE)


def test_guide_mentions_cycles_portals_and_eevee_ray_tracing_with_denoise() -> None:
    lowered = _guide().casefold()
    assert "portal" in lowered
    assert "cycles" in lowered
    assert "eevee" in lowered
    assert "ray tracing" in lowered
    assert "denois" in lowered


def test_guide_covers_the_light_types_the_brief_lists() -> None:
    lowered = _guide().casefold()
    for needle in ("sun", "world", "window", "40 w", "60 w", "100 w", "moon"):
        assert needle in lowered, f"lighting guidance does not cover {needle!r}"

