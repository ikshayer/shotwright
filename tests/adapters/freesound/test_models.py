"""Freesound public types: request validation and the configuration error (contract §2, A1.7)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.adapters.assets.models import ProviderConfigurationError
from orchestrator.api.errors import describe
from tests.adapters.freesound._support import configuration_error_cls, models


def _search(**overrides: object):
    return models().FreesoundSearchRequest(**{"q": "rain", **overrides})


def test_search_defaults() -> None:
    request = _search()
    assert request.licence == "any"
    assert request.min_duration_sec == 0
    assert request.max_duration_sec == 60
    assert request.page == 1
    assert request.limit == 15
    assert request.sort == "score"


@pytest.mark.parametrize("payload", [
    {"q": ""}, {"q": "   "}, {"q": "x" * 201},
    {"q": "x", "licence": "cc-by-nc"}, {"q": "x", "licence": "by-nc"},
    {"q": "x", "licence": "sampling+"}, {"q": "x", "licence": "CC0"},
    {"q": "x", "min_duration_sec": -0.1},
    {"q": "x", "max_duration_sec": 0}, {"q": "x", "max_duration_sec": 600.5},
    {"q": "x", "min_duration_sec": 10, "max_duration_sec": 10},
    {"q": "x", "min_duration_sec": 20, "max_duration_sec": 10},
    {"q": "x", "page": 0}, {"q": "x", "page": 11},
    {"q": "x", "limit": 0}, {"q": "x", "limit": 51},
    {"q": "x", "sort": "created_desc"}, {"q": "x", "sort": "random"},
    {"q": "x", "unexpected": True},
])
def test_search_rejects_invalid_values(payload: dict) -> None:
    with pytest.raises(ValidationError):
        models().FreesoundSearchRequest.model_validate(payload)


@pytest.mark.parametrize("payload", [
    {"q": "x" * 200}, {"q": "x", "licence": "cc0"}, {"q": "x", "licence": "cc-by"},
    {"q": "x", "max_duration_sec": 600}, {"q": "x", "page": 10}, {"q": "x", "limit": 50},
    {"q": "x", "min_duration_sec": 0.5, "max_duration_sec": 0.75},
    {"q": "x", "sort": "duration_asc"}, {"q": "x", "sort": "duration_desc"},
    {"q": "x", "sort": "downloads_desc"}, {"q": "x", "sort": "rating_desc"},
])
def test_search_accepts_boundary_values(payload: dict) -> None:
    assert models().FreesoundSearchRequest.model_validate(payload)


def test_search_request_is_frozen() -> None:
    request = _search()
    with pytest.raises(ValidationError):
        request.q = "other"


def test_acquire_requires_sound_id_and_expected_version() -> None:
    types = models()
    with pytest.raises(ValidationError):
        types.FreesoundAcquireRequest.model_validate({"sound_id": 7})
    with pytest.raises(ValidationError):
        types.FreesoundAcquireRequest.model_validate({"expected_version": 0})
    assert types.FreesoundAcquireRequest(sound_id=7, expected_version=0)


@pytest.mark.parametrize("sound_id", [0, -1, "7", 7.5, None, True])
def test_acquire_sound_id_is_a_positive_integer(sound_id: object) -> None:
    with pytest.raises(ValidationError):
        models().FreesoundAcquireRequest.model_validate(
            {"sound_id": sound_id, "expected_version": 0}
        )


@pytest.mark.parametrize("value", ["0", 0.0, True, False, None, "zero"])
def test_acquire_expected_version_is_a_strict_integer(value: object) -> None:
    with pytest.raises(ValidationError):
        models().FreesoundAcquireRequest.model_validate(
            {"sound_id": 7, "expected_version": value}
        )


@pytest.mark.parametrize("asset_id", [
    "Upper", "-leading", "_leading", "has space", "dot.dot", "", "a" * 65, "slash/slash",
    "..", "tab\tid",
])
def test_acquire_asset_id_must_be_a_safe_id(asset_id: str) -> None:
    with pytest.raises(ValidationError):
        models().FreesoundAcquireRequest.model_validate(
            {"sound_id": 7, "asset_id": asset_id, "expected_version": 0}
        )


@pytest.mark.parametrize("asset_id", ["a", "0", "freesound-7", "a_b-c9", "a" * 64])
def test_acquire_accepts_safe_asset_ids(asset_id: str) -> None:
    request = models().FreesoundAcquireRequest(
        sound_id=7, asset_id=asset_id, expected_version=0
    )
    assert request.asset_id == asset_id


def test_acquire_rejects_unknown_fields_and_is_frozen() -> None:
    types = models()
    with pytest.raises(ValidationError):
        types.FreesoundAcquireRequest.model_validate(
            {"sound_id": 7, "expected_version": 0, "licence": "CC0-1.0"}
        )
    request = types.FreesoundAcquireRequest(sound_id=7, expected_version=0)
    with pytest.raises(ValidationError):
        request.sound_id = 8


def test_configuration_error_is_a_provider_configuration_error_mapped_to_422() -> None:
    error_cls = configuration_error_cls()
    assert issubclass(error_cls, ValueError)
    assert issubclass(error_cls, ProviderConfigurationError)
    error = error_cls("run cctv-pipeline freesound-login")
    assert error.provider == "freesound"
    mapped = describe(error)
    assert mapped is not None
    status, body = mapped
    assert status == 422
    assert body["error"] == "provider_configuration_error"
    assert body["details"]["provider"] == "freesound"


def test_result_constants_and_licence_vocabulary_are_pinned() -> None:
    result_cls = models().FreesoundSearchResult
    result = result_cls(
        results=[], page=1, has_more=False, total=0, api_terms_basis="non_commercial",
    )
    assert result.credit == "Sounds from Freesound"
    assert result.credit_url == "https://freesound.org"
    assert result.api_terms_basis == "non_commercial"
