"""FreesoundHTTP: redirect policy, caps and error mapping (contract §4, A1.6, A1.7)."""

from __future__ import annotations

import json
import logging
import urllib.error
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from orchestrator.platform.errors import JobError, JobErrorKind
from tests.adapters.freesound import _support as sup
from tests.adapters.freesound._support import (
    ACCESS_TOKEN,
    SIGNED_QUERY,
    EndlessResponse,
    FakeResponse,
    ScriptedOpener,
    header_of,
    make_env,
    redirect,
    write_token_file,
)

API_DOWNLOAD = "https://freesound.org/apiv2/sounds/42/download/"
CDN_FILE = f"https://cdn.freesound.org/sounds/42/original.wav?{SIGNED_QUERY}"
SECRET_BODY = "RAW-PROVIDER-BODY-SECRET"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> sup.Env:
    # A token far in the future, so the real clock sees it as fresh and never refreshes.
    environment = make_env(tmp_path, monkeypatch)
    write_token_file(environment.token_file, expires_at=4_000_000_000)
    return environment


def _http(env: sup.Env, *script, sleeps: list[float] | None = None):
    opener = ScriptedOpener(*script)
    sleeps = sleeps if sleeps is not None else []
    client = sup.freesound_http_cls()(env.settings, opener=opener, sleep=sleeps.append)
    return client, opener, sleeps


def _original(final_body: bytes = b"RIFFdata") -> FakeResponse:
    return FakeResponse(
        200,
        body=final_body,
        headers={"Content-Disposition": 'attachment; filename="42__user__rain.wav"'},
    )


# --------------------------------------------------------------------------- get_json


def test_get_json_sends_bearer_only_to_the_api_base_and_encodes_params(env: sup.Env) -> None:
    client, opener, _ = _http(env, FakeResponse(200, body=json.dumps({"results": []}).encode()))
    assert client.get_json("/search/text/", {"query": "rain", "page": 2}) == {"results": []}
    request = opener.requests[0]
    parts = urlsplit(request.full_url)
    assert (parts.scheme, parts.hostname, parts.path) == (
        "https", "freesound.org", "/apiv2/search/text/",
    )
    assert parse_qs(parts.query)["query"] == ["rain"]
    assert parse_qs(parts.query)["page"] == ["2"]
    assert header_of(request, "Authorization") == f"Bearer {ACCESS_TOKEN}"
    assert "cctv-pipeline" in (header_of(request, "User-Agent") or "")


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b"", b"\xff\xfe"])
def test_get_json_bad_payload_is_corrupt_artifact(env: sup.Env, body: bytes) -> None:
    client, _, _ = _http(env, FakeResponse(200, body=body))
    with pytest.raises(JobError) as caught:
        client.get_json("/search/text/", {"query": "x"})
    assert caught.value.kind is JobErrorKind.CORRUPT_ARTIFACT


def test_get_json_response_is_capped(env: sup.Env) -> None:
    response = EndlessResponse()
    client, _, _ = _http(env, response)
    with pytest.raises(JobError):
        client.get_json("/search/text/", {"query": "x"})
    assert response.bytes_read < 16 * 1024 * 1024, "an endless JSON body must stop at a cap"


# --------------------------------------------------------------------------- errors and retries


def test_429_retries_within_max_attempts_without_real_sleeps(env: sup.Env) -> None:
    rate_limited = [FakeResponse(429, headers={"Retry-After": "999"}) for _ in range(3)]
    client, opener, sleeps = _http(env, *rate_limited)
    with pytest.raises(JobError) as caught:
        client.get_json("/search/text/", {"query": "x"})
    assert caught.value.kind is JobErrorKind.PROVIDER_RATE_LIMIT
    assert len(opener.requests) == env.settings.freesound.max_attempts == 3
    assert sleeps and all(0 <= delay <= 60 for delay in sleeps), "Retry-After must be capped at 60"


def test_429_then_success_returns_the_payload(env: sup.Env) -> None:
    client, opener, sleeps = _http(
        env,
        FakeResponse(429, headers={"Retry-After": "2"}),
        FakeResponse(200, body=b'{"ok": true}'),
    )
    assert client.get_json("/sounds/42/", {"fields": "id"}) == {"ok": True}
    assert len(opener.requests) == 2 and len(sleeps) == 1 and 0 <= sleeps[0] <= 60


@pytest.mark.parametrize("retry_after", [None, "soon", "-5", "nan"])
def test_429_without_a_usable_retry_after_still_backs_off_boundedly(
    env: sup.Env, retry_after: str | None
) -> None:
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    client, _, sleeps = _http(env, *[FakeResponse(429, headers=headers) for _ in range(3)])
    with pytest.raises(JobError):
        client.get_json("/search/text/", {"query": "x"})
    assert all(0 <= delay <= 60 for delay in sleeps)


def test_404_is_terminal_not_retried_and_leaks_no_body(env: sup.Env) -> None:
    client, opener, sleeps = _http(env, sup.http_error(API_DOWNLOAD, 404, SECRET_BODY.encode()))
    with pytest.raises(JobError) as caught:
        client.get_json("/sounds/42/", {"fields": "id"})
    assert caught.value.kind is JobErrorKind.PROVIDER_HTTP_4XX
    assert len(opener.requests) == 1 and sleeps == []
    assert SECRET_BODY not in sup.error_chain_text(caught.value)


def test_a_404_response_object_is_terminal_and_body_is_not_in_the_error(env: sup.Env) -> None:
    client, opener, _ = _http(env, FakeResponse(404, body=SECRET_BODY.encode()))
    with pytest.raises(JobError) as caught:
        client.get_json("/sounds/42/", {"fields": "id"})
    assert caught.value.kind is JobErrorKind.PROVIDER_HTTP_4XX
    assert len(opener.requests) == 1
    assert SECRET_BODY not in sup.error_chain_text(caught.value)


@pytest.mark.parametrize("status", [500, 502, 503])
def test_5xx_is_worker_unreachable_and_leaks_no_body(env: sup.Env, status: int) -> None:
    client, opener, _ = _http(
        env, *[FakeResponse(status, body=SECRET_BODY.encode()) for _ in range(5)]
    )
    with pytest.raises(JobError) as caught:
        client.get_json("/sounds/42/", {"fields": "id"})
    assert caught.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert 1 <= len(opener.requests) <= env.settings.freesound.max_attempts
    assert SECRET_BODY not in sup.error_chain_text(caught.value)


def test_network_errors_are_worker_unreachable_and_leak_no_url(env: sup.Env) -> None:
    boom = urllib.error.URLError(f"unreachable {CDN_FILE}")
    client, _, _ = _http(env, *[boom for _ in range(5)])
    with pytest.raises(JobError) as caught:
        client.get_json("/sounds/42/", {"fields": "id"})
    assert caught.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert SIGNED_QUERY not in sup.error_chain_text(caught.value)


def test_a_401_after_refresh_is_a_configuration_error(
    env: sup.Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refresh succeeds but the API still answers 401, so login is needed (A2.3)."""
    from orchestrator.adapters.freesound import oauth

    refreshed: list[str] = []

    def refresh(self, *, expected_access_token: str) -> str:
        refreshed.append(expected_access_token)
        return "refreshed-access-token"

    monkeypatch.setattr(oauth.FreesoundTokens, "refresh", refresh)
    client, _, _ = _http(env, *[FakeResponse(401, body=SECRET_BODY.encode()) for _ in range(3)])
    with pytest.raises(sup.configuration_error_cls()) as caught:
        client.get_json("/sounds/42/", {"fields": "id"})
    text = sup.error_chain_text(caught.value)
    assert SECRET_BODY not in text and ACCESS_TOKEN not in text
    assert refreshed == [ACCESS_TOKEN], "exactly one refresh per 401"


# --------------------------------------------------------------------------- get_original


def test_original_follows_the_signed_redirect_without_authorization(
    env: sup.Env, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    client, opener, _ = _http(env, redirect(CDN_FILE), _original(b"RIFFpayload"))
    data, ext = client.get_original(42, max_bytes=1024)
    assert data == b"RIFFpayload"
    assert ext.lstrip(".").lower() == "wav"
    first, second = opener.requests
    assert first.full_url == API_DOWNLOAD
    assert header_of(first, "Authorization") == f"Bearer {ACCESS_TOKEN}"
    assert second.full_url == CDN_FILE
    assert header_of(second, "Authorization") is None, "Authorization must be stripped on redirect"
    assert SIGNED_QUERY not in caplog.text and ACCESS_TOKEN not in caplog.text


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_every_redirect_status_is_followed_manually(env: sup.Env, status: int) -> None:
    client, opener, _ = _http(env, redirect(CDN_FILE, status), _original())
    assert client.get_original(42, max_bytes=1024)[0] == b"RIFFdata"
    assert len(opener.requests) == 2


@pytest.mark.parametrize("location", [
    "http://cdn.freesound.org/sounds/42/original.wav",
    "https://evil.example/sounds/42/original.wav",
    "https://cdn.freesound.org.evil.example/original.wav",
    "https://freesound.org.evil.example/original.wav",
    "https://evil.example/@cdn.freesound.org/original.wav",
    "https://user:pw@cdn.freesound.org/original.wav",
    "https://cdn.freesound.org:8443/original.wav",
    "https://cdn.freesound.org:80/original.wav",
    "https://api.freesound.org/original.wav",
    "https://preview.freesound.org/original.wav",
    "https://127.0.0.1/original.wav",
    "https://localhost/original.wav",
    "https://[::1]/original.wav",
    "ftp://cdn.freesound.org/original.wav",
    "file:///C:/Windows/win.ini",
    "//evil.example/original.wav",
])
def test_unapproved_redirect_targets_are_refused_before_opening(
    env: sup.Env, location: str
) -> None:
    client, opener, _ = _http(env, redirect(location), _original())
    with pytest.raises(JobError) as caught:
        client.get_original(42, max_bytes=1024)
    assert len(opener.requests) == 1, f"{location} must not be opened"
    assert SIGNED_QUERY not in sup.error_chain_text(caught.value)


def test_a_redirect_without_location_is_refused(env: sup.Env) -> None:
    client, opener, _ = _http(env, FakeResponse(302), _original())
    with pytest.raises(JobError):
        client.get_original(42, max_bytes=1024)
    assert len(opener.requests) == 1


def test_three_redirects_are_followed_and_a_fourth_is_refused(env: sup.Env) -> None:
    hops = [
        redirect("https://cdn.freesound.org/a?x=1"),
        redirect("https://freesound.org/apiv2/b"),
        redirect("https://cdn.freesound.org/c?x=2"),
    ]
    client, opener, _ = _http(env, *hops, _original())
    assert client.get_original(42, max_bytes=1024)[0] == b"RIFFdata"
    assert len(opener.requests) == 4

    too_many = [*hops, redirect("https://cdn.freesound.org/d?x=3"), _original()]
    client, opener, _ = _http(env, *too_many)
    with pytest.raises(JobError):
        client.get_original(42, max_bytes=1024)
    assert len(opener.requests) == 4, "the fourth redirect must not be followed"


def test_authorization_is_never_sent_after_returning_to_freesound_org(env: sup.Env) -> None:
    hops = [redirect("https://cdn.freesound.org/a?x=1"), redirect("https://freesound.org/apiv2/b")]
    client, opener, _ = _http(env, *hops, _original())
    client.get_original(42, max_bytes=1024)
    assert [header_of(r, "Authorization") for r in opener.requests[1:]] == [None, None]


def test_the_byte_cap_is_enforced_while_streaming(env: sup.Env) -> None:
    endless = EndlessResponse()
    client, _, _ = _http(env, redirect(CDN_FILE), endless)
    with pytest.raises(JobError) as caught:
        client.get_original(42, max_bytes=1000)
    assert endless.bytes_read < 1000 + 256 * 1024, "an endless body must stop near the cap"
    assert SIGNED_QUERY not in sup.error_chain_text(caught.value)


def test_a_body_exactly_at_the_cap_is_accepted_and_one_over_is_refused(env: sup.Env) -> None:
    client, _, _ = _http(env, redirect(CDN_FILE), FakeResponse(200, body=b"a" * 100))
    assert len(client.get_original(42, max_bytes=100)[0]) == 100
    client, _, _ = _http(env, redirect(CDN_FILE), FakeResponse(200, body=b"a" * 101))
    with pytest.raises(JobError):
        client.get_original(42, max_bytes=100)


@pytest.mark.parametrize("max_bytes", [0, -1, 1.5, "10", None, True])
def test_original_requires_a_positive_integer_cap(env: sup.Env, max_bytes: object) -> None:
    client, opener, _ = _http(env, redirect(CDN_FILE), _original())
    with pytest.raises((ValueError, TypeError, JobError)):
        client.get_original(42, max_bytes=max_bytes)
    assert opener.requests == []


@pytest.mark.parametrize("sound_id", ["42/../../oauth2", "42?x=1", -1, 0, 1.5, None, True, ""])
def test_original_requires_a_positive_integer_sound_id(env: sup.Env, sound_id: object) -> None:
    client, opener, _ = _http(env, _original())
    with pytest.raises((ValueError, TypeError, JobError)):
        client.get_original(sound_id, max_bytes=1024)
    assert opener.requests == []


def test_original_404_is_terminal(env: sup.Env) -> None:
    client, opener, _ = _http(env, FakeResponse(404))
    with pytest.raises(JobError) as caught:
        client.get_original(42, max_bytes=1024)
    assert caught.value.kind is JobErrorKind.PROVIDER_HTTP_4XX
    assert len(opener.requests) == 1


def test_signed_url_is_not_in_the_error_for_a_cdn_failure(env: sup.Env) -> None:
    client, _, _ = _http(env, redirect(CDN_FILE), *[FakeResponse(503) for _ in range(5)])
    with pytest.raises(JobError) as caught:
        client.get_original(42, max_bytes=1024)
    assert caught.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert SIGNED_QUERY not in sup.error_chain_text(caught.value)
