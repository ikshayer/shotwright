"""CC-BY-3.0 in episode credits (contract §5); CC-BY-4.0 and CC0 behaviour is unchanged.

Reuses the real-store fixtures of ``test_episode_credits`` (actual registered Assets and an
actual persisted scene), so nothing here fakes the credits traversal itself.
"""

from __future__ import annotations

import hashlib

import pytest

from orchestrator.domain.entities import Asset
from orchestrator.platform.errors import JobError, JobErrorKind

from .test_episode_credits import _make_built_scene, _register, _store

BY3_URL = "https://creativecommons.org/licenses/by/3.0/"
BY4_URL = "https://creativecommons.org/licenses/by/4.0/"
CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"


def _credits(store):
    from orchestrator.service.credits import collect_episode_credits

    return collect_episode_credits(store, episode_id="ep1")


def _entries(result) -> dict:
    return {item["asset_id"]: item for item in result["entries"]}


@pytest.mark.parametrize("spelling", ["CC-BY-3.0", "CCBY3.0", "CC BY 3.0", "cc-by-3.0"])
def test_cc_by_3_requires_publication_credit_with_its_canonical_url(spelling: str) -> None:
    store = _store()
    by3 = _register(
        store, "used-by", license_name=spelling, provider="freesound",
        attribution='"Rain" by rainman (https://freesound.org/people/rainman/sounds/1/), '
                    "licensed under CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)",
    )
    _register(store, "used-cc0", license_name="CC0-1.0", provider="freesound", attribution="x")
    _make_built_scene(store)
    result = _credits(store)
    entry = _entries(result)["used-by"]
    assert entry["publication_required"] is True
    assert entry["license_url"] == BY3_URL
    assert entry["license"] == spelling, "the stored licence string is reported as registered"
    assert entry["attribution"] == by3.attribution
    assert result["publication_blockers"] == []
    assert "Publication credit required: yes" in result["plain_text"]
    assert f"License URL: {BY3_URL}" in result["plain_text"]


@pytest.mark.parametrize("attribution", ["", "   "])
def test_cc_by_3_with_incomplete_attribution_raises(attribution: str) -> None:
    store = _store()
    _register(store, "used-by", license_name="CC-BY-3.0", provider="freesound",
              attribution=attribution)
    _register(store, "used-cc0", license_name="CC0-1.0", provider="freesound", attribution="x")
    _make_built_scene(store)
    with pytest.raises(JobError) as caught:
        _credits(store)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST
    assert "CC-BY-3.0" in caught.value.message


def test_cc_by_3_with_a_missing_source_url_raises() -> None:
    store = _store()
    payload = b"licensed fixture bytes:used-by"
    store._root.write_bytes("assets/used-by.glb", payload)
    store.save(Asset(
        asset_id="used-by", type="model", generated=False, file_path="assets/used-by.glb",
        checksum=hashlib.sha256(payload).hexdigest(), provider="freesound",
        license="CC-BY-3.0", attribution="Creator, Title", source_url=None,
    ), expected_version=0)
    _register(store, "used-cc0", license_name="CC0-1.0", provider="freesound", attribution="x")
    _make_built_scene(store)
    with pytest.raises(JobError) as caught:
        _credits(store)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


def test_cc_by_4_and_cc0_behaviour_is_unchanged_beside_cc_by_3() -> None:
    store = _store()
    _register(store, "used-by", license_name="CC-BY-4.0", provider="sketchfab",
              attribution="Creator Name, Model Title; licensed CC BY 4.0")
    _register(store, "used-cc0", license_name="CC0-1.0", provider="polyhaven",
              attribution="Poly Haven", flag=True)
    _make_built_scene(store)
    entries = _entries(_credits(store))
    assert entries["used-by"]["publication_required"] is True
    assert entries["used-by"]["license_url"] == BY4_URL
    assert entries["used-cc0"]["publication_required"] is False
    assert entries["used-cc0"]["license_url"] == CC0_URL


def test_cc_by_4_with_a_missing_attribution_still_raises() -> None:
    store = _store()
    _register(store, "used-by", license_name="CC-BY-4.0", provider="sketchfab", attribution="")
    _register(store, "used-cc0", license_name="CC0-1.0", provider="polyhaven",
              attribution="Poly Haven")
    _make_built_scene(store)
    with pytest.raises(JobError) as caught:
        _credits(store)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST
    assert "CC-BY-4.0" in caught.value.message


@pytest.mark.parametrize("restricted", ["CC-BY-NC-3.0", "CC-BY-2.0", "CC-BY-SA-3.0"])
def test_other_creative_commons_versions_are_not_cleared_as_cc_by_3(restricted: str) -> None:
    store = _store()
    _register(store, "used-by", license_name=restricted, provider="freesound",
              attribution="Creator, Title")
    _register(store, "used-cc0", license_name="CC0-1.0", provider="polyhaven",
              attribution="Poly Haven")
    _make_built_scene(store)
    result = _credits(store)
    entry = _entries(result)["used-by"]
    assert entry["publication_required"] is False and entry["license_url"] is None
    assert any(restricted in blocker for blocker in result["publication_blockers"])
