"""Freesound search and acquisition service tests (contract §4, §5 and A1.8, A1.10).

Network is replaced only at the ``http=`` seam; FFmpeg is real and audio fixtures are
generated at run time. All Assets go through the real ``register_asset`` and are reopened
from a fresh store.
"""

from __future__ import annotations

import collections
import hashlib
import importlib
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.domain.entities import Asset
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.assets import AssetRegistrationInvalid
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict
from tests.adapters.freesound import _support as sup
from tests.adapters.freesound._support import (
    BY3_URL_HTTP,
    BY3_URL_HTTPS,
    BY4_URL_HTTP,
    BY4_URL_HTTPS,
    CC0_URL_HTTP,
    CC0_URL_HTTPS,
    FakeFreesound,
    make_env,
    make_wav_bytes,
    parse_wav,
    project_files,
    project_store,
    requires_ffmpeg,
    sound_meta,
)

ACCEPTED_LICENCES = [
    (CC0_URL_HTTP, "CC0-1.0", CC0_URL_HTTPS),
    (CC0_URL_HTTPS, "CC0-1.0", CC0_URL_HTTPS),
    (BY4_URL_HTTPS, "CC-BY-4.0", BY4_URL_HTTPS),
    (BY4_URL_HTTP, "CC-BY-4.0", BY4_URL_HTTPS),
    (BY3_URL_HTTP, "CC-BY-3.0", BY3_URL_HTTPS),
    (BY3_URL_HTTPS, "CC-BY-3.0", BY3_URL_HTTPS),
]

REFUSED_LICENCES = [
    "http://creativecommons.org/licenses/by-nc/4.0/",
    "https://creativecommons.org/licenses/by-nc/4.0/",
    "http://creativecommons.org/licenses/by-nc/3.0/",
    "https://creativecommons.org/licenses/by-nc/3.0/",
    "http://creativecommons.org/licenses/sampling+/1.0/",
    "https://creativecommons.org/licenses/sampling+/1.0/",
    "http://creativecommons.org/licenses/by/2.0/",
    "https://creativecommons.org/licenses/by-sa/4.0/",
    "https://creativecommons.org/licenses/by-nd/4.0/",
    # Exact match only: no substring, prefix, suffix, case or host tricks.
    "https://creativecommons.org/licenses/by/4.0/legalcode",
    "https://creativecommons.org/licenses/by/4.0",
    "https://creativecommons.org/publicdomain/zero/1.0",
    "https://creativecommons.org/licenses/by/4.0/?x=creativecommons.org/licenses/by-nc/4.0/",
    "https://evil.example/creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org.evil.example/licenses/by/4.0/",
    "ftp://creativecommons.org/licenses/by/4.0/",
    "Attribution",
    "CC-BY-4.0",
    "https://example.com/license",
    "",
]

BY4_ATTRIBUTION = (
    '"Rain on roof" by rainman (https://freesound.org/people/rainman/sounds/1234/), '
    "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
)


def svc() -> Any:
    return importlib.import_module("orchestrator.service.freesound")


def search_request(**overrides: object) -> Any:
    return sup.models().FreesoundSearchRequest(**{"q": "rain", **overrides})


def acquire_request(sound_id: int = 1234, **overrides: object) -> Any:
    values = {"sound_id": sound_id, "expected_version": 0, **overrides}
    return sup.models().FreesoundAcquireRequest(**values)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> sup.Env:
    return make_env(tmp_path, monkeypatch)


@pytest.fixture
def store(env: sup.Env) -> ProjectStore:
    return project_store(env.settings)


def _wav_http(
    *,
    sound_id: int = 1234,
    license_url: str = BY4_URL_HTTPS,
    wav: bytes | None = None,
    **meta: Any,
) -> FakeFreesound:
    wav = wav if wav is not None else make_wav_bytes()
    meta.setdefault("filesize", len(wav))
    return FakeFreesound(
        [sound_meta(sound_id, license_url=license_url, **meta)],
        {sound_id: (wav, "wav")},
    )


def _reopen(env: sup.Env) -> ProjectStore:
    return ProjectStore(ProjectRoot(env.settings.project_root))


# --------------------------------------------------------------------------- search


def test_search_returns_typed_results_with_credit_and_terms_basis(env, store) -> None:
    http = FakeFreesound(
        [
            sound_meta(1, license_url=CC0_URL_HTTP, name="Zero", username="alice"),
            sound_meta(2, license_url=BY4_URL_HTTPS, name="Four", username="bob"),
            sound_meta(3, license_url=BY3_URL_HTTP, name="Three", username="carol"),
        ],
        search_payload=None,
    )
    result = svc().search_freesound(store, env.settings, search_request(), http=http)
    assert result.credit == "Sounds from Freesound" and result.credit_url == "https://freesound.org"
    assert result.api_terms_basis == "non_commercial"
    assert result.page == 1 and result.has_more is False and result.total == 3
    by_id = {item.sound_id: item for item in result.results}
    assert [(i.licence, i.licence_url) for i in (by_id[1], by_id[2], by_id[3])] == [
        ("CC0-1.0", CC0_URL_HTTPS), ("CC-BY-4.0", BY4_URL_HTTPS), ("CC-BY-3.0", BY3_URL_HTTPS),
    ]
    first = by_id[2]
    assert (first.name, first.username) == ("Four", "bob")
    assert first.source_url == "https://freesound.org/people/bob/sounds/2/"
    assert first.preview_url == "https://cdn.freesound.org/previews/1/2_1-hq.mp3"
    assert (first.samplerate, first.channels, first.bitdepth) == (22050.0, 1, 16)
    assert first.original_format == "wav" and first.filesize == 22_094
    assert first.duration_sec == pytest.approx(0.25)
    assert first.attribution == (
        '"Four" by bob (https://freesound.org/people/bob/sounds/2/), '
        "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
    )
    assert "?" not in first.preview_url, "previews are public and carry no token or signature"


def test_search_reports_the_commercial_licence_basis_from_settings(tmp_path, monkeypatch) -> None:
    env = make_env(tmp_path, monkeypatch, freesound={"api_terms_basis": "commercial_licence"})
    store = project_store(env.settings)
    result = svc().search_freesound(store, env.settings, search_request(), http=FakeFreesound())
    assert result.api_terms_basis == "commercial_licence"


def test_search_pagination_flags_come_from_the_provider_payload(env, store) -> None:
    payload = {
        "count": 40, "next": "https://freesound.org/apiv2/search/text/?page=2",
        "previous": None, "results": [sound_meta(5, license_url=CC0_URL_HTTP)],
    }
    result = svc().search_freesound(
        store, env.settings, search_request(limit=15), http=FakeFreesound(search_payload=payload)
    )
    assert result.has_more is True and result.total == 40 and result.page == 1


@pytest.mark.parametrize(("licence", "must_have", "must_lack"), [
    ("cc0", ['license:"Creative Commons 0"'], ["Attribution"]),
    ("cc-by", ['license:"Attribution"'], ["Creative Commons 0"]),
    ("any", ['license:"Creative Commons 0"', 'license:"Attribution"', " OR "], []),
])
def test_search_sends_the_licence_filter_server_side(
    env, store, licence, must_have, must_lack
) -> None:
    http = FakeFreesound()
    svc().search_freesound(
        store, env.settings,
        search_request(licence=licence, min_duration_sec=0.5, max_duration_sec=30), http=http,
    )
    (params,) = http.search_calls
    flt = params["filter"]
    for needle in must_have:
        assert needle in flt, f"{needle!r} missing from {flt!r}"
    for needle in must_lack:
        assert needle not in flt, f"{needle!r} must not be in {flt!r}"
    assert "NonCommercial" not in flt and "Sampling" not in flt
    assert re.search(r"duration:\[\s*0\.5\s+TO\s+30(\.0+)?\s*\]", flt), flt


def test_search_duration_filter_uses_the_default_bounds(env, store) -> None:
    http = FakeFreesound()
    svc().search_freesound(store, env.settings, search_request(), http=http)
    flt = http.search_calls[0]["filter"]
    assert re.search(r"duration:\[\s*0(\.0+)?\s+TO\s+60(\.0+)?\s*\]", flt), flt


def test_search_sends_query_paging_sort_and_the_documented_fields(env, store) -> None:
    http = FakeFreesound()
    svc().search_freesound(
        store, env.settings,
        search_request(q="door slam", page=3, limit=20, sort="duration_desc"), http=http,
    )
    (params,) = http.search_calls
    assert params["query"] == "door slam"
    assert int(params["page"]) == 3 and int(params["page_size"]) == 20
    assert params["sort"] == "duration_desc"
    requested = set(str(params["fields"]).split(","))
    assert {
        "id", "name", "username", "license", "url", "type", "samplerate", "channels",
        "bitdepth", "duration", "filesize", "previews",
    } <= requested


@pytest.mark.parametrize(("provider_url", "canonical_id", "canonical_url"), ACCEPTED_LICENCES)
def test_search_maps_exactly_the_three_licences_in_both_spellings(
    env, store, provider_url, canonical_id, canonical_url
) -> None:
    http = FakeFreesound([sound_meta(9, license_url=provider_url)])
    (found,) = svc().search_freesound(store, env.settings, search_request(), http=http).results
    assert (found.licence, found.licence_url) == (canonical_id, canonical_url)


def test_search_reclassifies_client_side_and_drops_everything_else(env, store, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    sounds = [sound_meta(100, license_url=CC0_URL_HTTP, name="keep-me")]
    sounds += [
        sound_meta(200 + i, license_url=url, name=f"DROPPED-NAME-{i}", username=f"dropped{i}")
        for i, url in enumerate(REFUSED_LICENCES)
    ]
    http = FakeFreesound(sounds)
    result = svc().search_freesound(store, env.settings, search_request(), http=http)
    assert [item.sound_id for item in result.results] == [100]
    assert "DROPPED-NAME" not in caplog.text, "dropped results are logged as a count only"
    assert "dropped0" not in caplog.text


def test_search_writes_nothing_to_the_project(env, store) -> None:
    before = project_files(env.settings.project_root)
    svc().search_freesound(store, env.settings, search_request(), http=FakeFreesound(
        [sound_meta(1, license_url=CC0_URL_HTTP)]
    ))
    assert project_files(env.settings.project_root) == before


def test_search_requires_an_existing_project_before_any_network_call(env) -> None:
    empty = ProjectStore(ProjectRoot(env.settings.project_root))
    http = FakeFreesound()
    with pytest.raises((RecordNotFound, ValueError)):
        svc().search_freesound(empty, env.settings, search_request(), http=http)
    assert http.json_calls == []


# --------------------------------------------------------------------------- acquire: happy path


@requires_ffmpeg
@pytest.mark.parametrize(("provider_url", "canonical_id", "canonical_url"), ACCEPTED_LICENCES)
def test_acquire_registers_an_audio_asset_that_survives_reopening(
    env, store, provider_url, canonical_id, canonical_url
) -> None:
    http = _wav_http(license_url=provider_url)
    asset = svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    reopened = _reopen(env).load(Asset, "freesound-1234")
    assert reopened.model_dump(mode="json") == asset.model_dump(mode="json")
    assert reopened.type == "audio" and reopened.generated is False
    assert reopened.provider == "freesound"
    assert reopened.license == canonical_id
    assert reopened.reuse_scope == "project"
    assert reopened.source_url == "https://freesound.org/people/rainman/sounds/1234/"
    assert reopened.attribution_surface_required is (canonical_id != "CC0-1.0")
    assert reopened.file_path.startswith("assets/audio/freesound-1234/")
    assert reopened.file_path.endswith(".wav")
    data = _reopen(env)._root.read_bytes(reopened.file_path)
    assert hashlib.sha256(data).hexdigest() == reopened.checksum
    assert parse_wav(data).riff_size_ok
    assert http.original_calls and http.original_calls[0][0] == 1234


@requires_ffmpeg
@pytest.mark.parametrize(("provider_url", "label", "canonical_url"), [
    (CC0_URL_HTTP, "CC0 1.0", CC0_URL_HTTPS),
    (BY4_URL_HTTPS, "CC BY 4.0", BY4_URL_HTTPS),
    (BY3_URL_HTTP, "CC BY 3.0", BY3_URL_HTTPS),
])
def test_acquire_attribution_string_has_the_contract_format(
    env, store, provider_url, label, canonical_url
) -> None:
    asset = svc().acquire_freesound_sound(
        store, env.settings, acquire_request(), http=_wav_http(license_url=provider_url)
    )
    assert asset.attribution == (
        '"Rain on roof" by rainman (https://freesound.org/people/rainman/sounds/1234/), '
        f"licensed under {label} ({canonical_url})"
    )


@requires_ffmpeg
def test_acquire_uses_a_caller_asset_id_and_a_fresh_metadata_fetch(env, store) -> None:
    http = _wav_http()
    asset = svc().acquire_freesound_sound(
        store, env.settings, acquire_request(asset_id="rain-loop"), http=http
    )
    assert asset.asset_id == "rain-loop"
    assert asset.file_path.startswith("assets/audio/rain-loop/")
    paths = [path for path, _params in http.json_calls]
    assert any("sounds/1234" in path for path in paths), "metadata must be fetched fresh"


@requires_ffmpeg
def test_acquire_passes_the_download_cap_to_the_transport(env, store) -> None:
    http = _wav_http()
    svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    (_sound_id, max_bytes) = http.original_calls[0]
    assert 0 < max_bytes <= env.settings.freesound.max_download_bytes


# --------------------------------------------------------------------------- normalisation


def _normalised(env, store, original: bytes, ext: str, **meta: Any) -> tuple[Asset, sup.WavFacts]:
    http = FakeFreesound(
        [sound_meta(1234, license_url=CC0_URL_HTTP, filesize=len(original), **meta)],
        {1234: (original, ext)},
    )
    asset = svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    return asset, parse_wav(_reopen(env)._root.read_bytes(asset.file_path))


@requires_ffmpeg
@pytest.mark.parametrize(("rate", "channels"), [(22050, 1), (44100, 2), (11025, 2)])
def test_wav_16_bit_is_copied_as_pcm_s16le_preserving_rate_channels_and_samples(
    env, store, rate, channels
) -> None:
    source = make_wav_bytes(rate=rate, channels=channels, sampwidth=2, seconds=0.2)
    _asset, out = _normalised(
        env, store, source, "wav", samplerate=float(rate), channels=channels, bitdepth=16
    )
    original = parse_wav(source)
    assert (out.format_tag, out.bits, out.rate, out.channels) == (1, 16, rate, channels)
    assert out.data == original.data, "16-bit WAV must be copied, not re-quantised"
    assert out.riff_size_ok


@requires_ffmpeg
@pytest.mark.parametrize(("rate", "channels"), [(8000, 2), (11025, 1)])
def test_wav_8_bit_becomes_pcm_s16le_with_rate_and_channels_preserved(
    env, store, rate, channels
) -> None:
    source = make_wav_bytes(rate=rate, channels=channels, sampwidth=1, seconds=0.2)
    _asset, out = _normalised(
        env, store, source, "wav", samplerate=float(rate), channels=channels, bitdepth=8
    )
    assert (out.format_tag, out.bits, out.rate, out.channels) == (1, 16, rate, channels)
    assert out.frames == parse_wav(source).frames


@requires_ffmpeg
def test_wav_24_bit_is_copied_as_pcm_s24le(env, store, tmp_path) -> None:
    source = sup.ffmpeg_convert(
        make_wav_bytes(rate=48000, channels=2), tmp_path, codec="pcm_s24le", suffix=".wav"
    )
    _asset, out = _normalised(
        env, store, source, "wav", samplerate=48000.0, channels=2, bitdepth=24
    )
    assert (out.format_tag, out.bits, out.rate, out.channels) == (1, 24, 48000, 2)
    assert out.data == parse_wav(source).data


@requires_ffmpeg
def test_wav_32_bit_float_becomes_pcm_s24le(env, store, tmp_path) -> None:
    source = sup.ffmpeg_convert(
        make_wav_bytes(rate=44100, channels=1), tmp_path, codec="pcm_f32le", suffix=".wav"
    )
    _asset, out = _normalised(
        env, store, source, "wav", samplerate=44100.0, channels=1, bitdepth=32
    )
    assert (out.format_tag, out.bits, out.rate, out.channels) == (1, 24, 44100, 1)


@requires_ffmpeg
@pytest.mark.parametrize(("rate", "channels"), [(44100, 2), (48000, 1)])
def test_16_bit_flac_becomes_pcm_s16le_preserving_rate_and_channels(
    env, store, tmp_path, rate, channels
) -> None:
    # A3.1: the codec follows the provider's bit depth, whatever the container.
    source = sup.ffmpeg_convert(
        make_wav_bytes(rate=rate, channels=channels, seconds=0.3),
        tmp_path, codec="flac", suffix=".flac",
    )
    assert source[:4] == b"fLaC"
    _asset, out = _normalised(
        env, store, source, "flac", original_type="flac",
        samplerate=float(rate), channels=channels, bitdepth=16, duration=0.3,
    )
    assert (out.format_tag, out.bits, out.rate, out.channels) == (1, 16, rate, channels)
    assert out.duration == pytest.approx(0.3, abs=0.05)


@requires_ffmpeg
def test_a_lossy_original_becomes_pcm_s24le_at_the_source_rate(env, store, tmp_path) -> None:
    try:
        source = sup.ffmpeg_convert(
            make_wav_bytes(rate=44100, channels=2, seconds=0.5),
            tmp_path, codec="libmp3lame", suffix=".mp3",
        )
    except Exception:  # noqa: BLE001 - this FFmpeg build has no MP3 encoder
        pytest.skip("FFmpeg cannot encode MP3 here")
    _asset, out = _normalised(
        env, store, source, "mp3", original_type="mp3",
        samplerate=44100.0, channels=2, bitdepth=0, duration=0.5,
    )
    assert (out.format_tag, out.bits, out.rate, out.channels) == (1, 24, 44100, 2)


@requires_ffmpeg
def test_normalised_duration_matches_the_source(env, store) -> None:
    source = make_wav_bytes(rate=22050, channels=1, seconds=1.0)
    _asset, out = _normalised(
        env, store, source, "wav", samplerate=22050.0, channels=1, bitdepth=16, duration=1.0
    )
    assert out.duration == pytest.approx(1.0, abs=0.01)


@requires_ffmpeg
def test_more_than_two_channels_is_refused_before_any_download(env, store) -> None:
    http = _wav_http(channels=6, bitdepth=16)
    with pytest.raises(Exception, match="(?i)mono or stereo") as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    assert not isinstance(caught.value, AssertionError)
    assert http.original_calls == []
    assert _no_asset(env)


@requires_ffmpeg
def test_a_wav_over_the_audio_cap_is_refused_naming_the_duration_limit(
    tmp_path, monkeypatch
) -> None:
    env = make_env(tmp_path, monkeypatch, upload={"max_audio_bytes": 20_000})
    store = project_store(env.settings)
    source = make_wav_bytes(rate=22050, channels=1, seconds=1.0)  # ~44 kB
    assert len(source) > 20_000
    http = _wav_http(wav=source, duration=1.0)
    with pytest.raises(Exception, match="(?i)duration") as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    assert not isinstance(caught.value, AssertionError)
    assert _no_asset(env), "an over-cap WAV must be refused before registration, not truncated"


@requires_ffmpeg
def test_a_payload_that_is_not_audio_is_a_corrupt_artifact_and_registers_nothing(
    env, store
) -> None:
    junk = b"this is definitely not a wav file" * 10
    http = FakeFreesound(
        [sound_meta(1234, license_url=CC0_URL_HTTP, filesize=len(junk))], {1234: (junk, "wav")}
    )
    with pytest.raises(JobError) as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    assert caught.value.kind is JobErrorKind.CORRUPT_ARTIFACT
    assert _no_asset(env)


def _no_asset(env: sup.Env) -> bool:
    root = env.settings.project_root
    return not list((root / "assets" / "registry").glob("*.json")) and not list(
        (root / "assets" / "audio").glob("**/*.wav")
    )


# --------------------------------------------------------------------------- licence refusal


@pytest.mark.parametrize("provider_url", REFUSED_LICENCES)
def test_unacceptable_licences_are_refused_before_any_download(env, store, provider_url) -> None:
    http = _wav_http(license_url=provider_url)
    with pytest.raises(JobError) as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    assert caught.value.kind is JobErrorKind.UNRESOLVED_LICENSE
    assert http.original_calls == [], "no download call may precede licence classification"
    assert _no_asset(env)
    assert not list((env.settings.project_root / "assets" / "provider_cache").glob("**/*"))


# --------------------------------------------------------------------------- manifest and cache


MANIFEST_REQUIRED = {
    "provider", "sound_id", "source_url", "username", "licence", "licence_url",
    "original_format", "original_sha256", "original_filesize", "normalised_sha256",
    "samplerate", "channels", "duration_sec", "api_terms_basis", "acquired_at",
}


@requires_ffmpeg
def test_manifest_holds_exactly_the_allowlisted_fields(env, store, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    original = make_wav_bytes(rate=22050, channels=1, seconds=0.25)
    http = _wav_http(wav=original, license_url=BY3_URL_HTTP)
    asset = svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    cache = env.settings.project_root / "assets" / "provider_cache"
    manifests = sorted((cache / "manifests").glob("freesound-1234-*.json"))
    assert len(manifests) == 1, "one <asset_id>-<uuid>.json manifest per acquisition"
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    extras = set(manifest) - MANIFEST_REQUIRED
    assert MANIFEST_REQUIRED <= set(manifest), MANIFEST_REQUIRED - set(manifest)
    assert extras and all("ffmpeg" in key for key in extras), f"unexpected fields: {extras}"
    assert manifest["provider"] == "freesound" and manifest["sound_id"] == 1234
    assert manifest["username"] == "rainman"
    assert manifest["source_url"] == "https://freesound.org/people/rainman/sounds/1234/"
    assert manifest["licence"] == "CC-BY-3.0" and manifest["licence_url"] == BY3_URL_HTTPS
    assert manifest["original_format"] == "wav"
    assert manifest["original_sha256"] == hashlib.sha256(original).hexdigest()
    assert manifest["original_filesize"] == len(original)
    assert manifest["normalised_sha256"] == asset.checksum
    assert (manifest["samplerate"], manifest["channels"]) == (22050, 1)
    assert manifest["duration_sec"] == pytest.approx(0.25, abs=0.02)
    assert manifest["api_terms_basis"] == "non_commercial"
    assert manifest["acquired_at"]
    text = manifests[0].read_text(encoding="utf-8")
    for forbidden in ("Bearer", "access_token", "refresh_token", "Signature=", "Authorization"):
        assert forbidden not in text
    for forbidden in ("Bearer", "Signature="):
        assert forbidden not in caplog.text


@requires_ffmpeg
def test_the_raw_original_is_content_addressed_in_the_provider_cache(env, store) -> None:
    original = make_wav_bytes(rate=22050, channels=1, seconds=0.25)
    svc().acquire_freesound_sound(
        store, env.settings, acquire_request(), http=_wav_http(wav=original)
    )
    digest = hashlib.sha256(original).hexdigest()
    cache = env.settings.project_root / "assets" / "provider_cache"
    cached = [p for p in cache.glob(f"{digest}*") if p.is_file()]
    assert len(cached) == 1 and cached[0].read_bytes() == original


@requires_ffmpeg
def test_a_manifest_disk_failure_is_disk_exhausted_and_registers_nothing(
    env, store, monkeypatch
) -> None:
    import errno

    real = ProjectRoot.write_bytes

    def failing(root, relative, data):
        normalised = relative.replace("\\", "/").lower()
        if "provider_cache/manifests" in normalised:
            raise OSError(errno.ENOSPC, "synthetic disk failure")
        return real(root, relative, data)

    monkeypatch.setattr(ProjectRoot, "write_bytes", failing)
    with pytest.raises(JobError) as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=_wav_http())
    assert caught.value.kind is JobErrorKind.DISK_EXHAUSTED
    assert not (env.settings.project_root / "assets" / "registry" / "freesound-1234.json").exists()


@requires_ffmpeg
def test_insufficient_free_disk_is_refused_as_disk_exhausted(env, store, monkeypatch) -> None:
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage(10**12, 10**12 - 1024, 1024))
    with pytest.raises(JobError) as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=_wav_http())
    assert caught.value.kind is JobErrorKind.DISK_EXHAUSTED
    assert _no_asset(env)


# --------------------------------------------------------------------------- guards


def test_a_wrong_expected_version_is_rejected_before_any_network_call(env, store) -> None:
    http = _wav_http()
    with pytest.raises((ValidationError, AssetRegistrationInvalid)):
        svc().acquire_freesound_sound(
            store, env.settings, acquire_request(expected_version=1), http=http
        )
    assert http.json_calls == [] and http.original_calls == []


@requires_ffmpeg
def test_a_duplicate_asset_id_is_rejected_before_any_network_call(env, store) -> None:
    first = _wav_http()
    svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=first)
    second = _wav_http()
    with pytest.raises((VersionConflict, AssetRegistrationInvalid)):
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=second)
    assert second.json_calls == [] and second.original_calls == []


def test_a_duplicate_caller_asset_id_from_another_source_is_also_rejected(env, store) -> None:
    store.save(Asset(
        asset_id="taken", type="audio", generated=True, license="x", reuse_scope="project",
    ), expected_version=0)
    http = _wav_http()
    with pytest.raises((VersionConflict, AssetRegistrationInvalid)):
        svc().acquire_freesound_sound(
            store, env.settings, acquire_request(asset_id="taken"), http=http
        )
    assert http.json_calls == [] and http.original_calls == []


def test_acquire_requires_an_existing_project_before_any_network_call(env) -> None:
    empty = ProjectStore(ProjectRoot(env.settings.project_root))
    http = _wav_http()
    with pytest.raises((RecordNotFound, ValueError)):
        svc().acquire_freesound_sound(empty, env.settings, acquire_request(), http=http)
    assert http.json_calls == [] and http.original_calls == []


def test_a_sound_larger_than_max_download_bytes_is_refused_before_download(
    tmp_path, monkeypatch
) -> None:
    env = make_env(tmp_path, monkeypatch, freesound={"max_download_bytes": 1024 * 1024})
    store = project_store(env.settings)
    http = _wav_http(filesize=2 * 1024 * 1024)
    with pytest.raises((JobError, ValueError)):
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    assert http.original_calls == []
    assert _no_asset(env)


def test_provider_errors_propagate_unchanged_and_register_nothing(env, store) -> None:
    class Failing(FakeFreesound):
        def get_json(self, path, params=None):
            raise JobError(JobErrorKind.PROVIDER_RATE_LIMIT, "Provider rate limit reached")

    with pytest.raises(JobError) as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=Failing())
    assert caught.value.kind is JobErrorKind.PROVIDER_RATE_LIMIT
    assert _no_asset(env)


@requires_ffmpeg
def test_a_provider_404_on_download_registers_nothing(env, store) -> None:
    class Missing(FakeFreesound):
        def get_original(self, sound_id, *, max_bytes):
            raise JobError(JobErrorKind.PROVIDER_HTTP_4XX, "not downloadable")

    http = Missing([sound_meta(1234, license_url=CC0_URL_HTTP)])
    with pytest.raises(JobError) as caught:
        svc().acquire_freesound_sound(store, env.settings, acquire_request(), http=http)
    assert caught.value.kind is JobErrorKind.PROVIDER_HTTP_4XX
    assert _no_asset(env)
