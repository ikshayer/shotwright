"""Freesound tokens and login (contract §3, §6 and Amendment 1 A1.6, A1.7)."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.adapters.freesound import _support as sup
from tests.adapters.freesound._support import (
    ACCESS_TOKEN,
    FAKE_CLIENT_ID,
    FAKE_CLIENT_SECRET,
    NEW_ACCESS_TOKEN,
    NEW_REFRESH_TOKEN,
    NOW,
    REFRESH_TOKEN,
    TOKEN_URL,
    FakePost,
    OAuthResponse,
    error_chain_text,
    make_env,
    token_payload,
    write_token_file,
)

ALL_SECRETS = (
    ACCESS_TOKEN, REFRESH_TOKEN, NEW_ACCESS_TOKEN, NEW_REFRESH_TOKEN, FAKE_CLIENT_SECRET,
)
TOKEN_KEYS = {"schema_version", "access_token", "refresh_token", "expires_at", "scope"}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> sup.Env:
    return make_env(tmp_path, monkeypatch)


def _tokens(env: sup.Env, post: FakePost | None = None, now: float = NOW):
    return sup.freesound_tokens_cls()(env.settings, now=lambda: now, post=post or FakePost())


def _saved(env: sup.Env) -> dict:
    return json.loads(env.token_file.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- token reads


def test_a_fresh_token_is_returned_without_any_oauth_call(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW + 301)
    post = FakePost()
    assert _tokens(env, post).access_token() == ACCESS_TOKEN
    assert post.calls == []


def test_loaded_tokens_are_registered_as_runtime_secrets(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW + 3600)
    _tokens(env).access_token()
    secrets = env.settings.diagnostic_secrets()
    assert ACCESS_TOKEN in secrets and REFRESH_TOKEN in secrets


def test_a_token_with_fewer_than_300_seconds_left_is_refreshed_and_rotated(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW + 299)
    post = FakePost(OAuthResponse(200, token_payload(expires_in=86_400)))
    assert _tokens(env, post).access_token() == NEW_ACCESS_TOKEN
    assert len(post.calls) == 1
    url, form = post.calls[0]
    assert url == TOKEN_URL
    assert form["grant_type"] == "refresh_token"
    assert form["refresh_token"] == REFRESH_TOKEN
    assert form["client_id"] == FAKE_CLIENT_ID
    assert form["client_secret"] == FAKE_CLIENT_SECRET
    saved = _saved(env)
    assert set(saved) == TOKEN_KEYS
    assert saved["access_token"] == NEW_ACCESS_TOKEN
    assert saved["refresh_token"] == NEW_REFRESH_TOKEN, "the rotated refresh token must persist"
    assert saved["expires_at"] == pytest.approx(NOW + 86_400, abs=5)


def test_an_already_expired_token_is_refreshed(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW - 10)
    post = FakePost()
    assert _tokens(env, post).access_token() == NEW_ACCESS_TOKEN
    assert len(post.calls) == 1


def test_a_second_call_reuses_the_refreshed_token(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW + 10)
    post = FakePost()
    tokens = _tokens(env, post)
    tokens.access_token()
    assert tokens.access_token() == NEW_ACCESS_TOKEN
    assert len(post.calls) == 1


def test_rotation_is_written_atomically_by_temp_then_replace(
    env: sup.Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_token_file(env.token_file, expires_at=NOW + 10)
    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy(src, dst, *args, **kwargs):
        replaced.append((str(src), str(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", spy)
    _tokens(env).access_token()
    targets = [Path(dst).resolve() for _src, dst in replaced]
    assert env.token_file.resolve() in targets, "token file was not replaced atomically"
    leftovers = {
        item.name for item in env.token_file.parent.iterdir()
        if item.name not in {env.token_file.name, env.token_file.name + ".lock"}
    }
    assert leftovers == set(), f"stray temp files beside the token file: {leftovers}"


def test_new_tokens_are_registered_as_secrets_before_they_are_written(
    env: sup.Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_token_file(env.token_file, expires_at=NOW + 10)

    def failing_replace(*_args, **_kwargs):
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises((OSError, ValueError)) as caught:
        _tokens(env).access_token()
    secrets = env.settings.diagnostic_secrets()
    assert NEW_ACCESS_TOKEN in secrets and NEW_REFRESH_TOKEN in secrets
    assert NEW_ACCESS_TOKEN not in error_chain_text(caught.value)
    assert _saved(env)["refresh_token"] == REFRESH_TOKEN, "a failed write must keep the old file"


# --------------------------------------------------------------------------- configuration errors


def test_a_missing_token_file_is_a_configuration_error_with_the_login_hint(env: sup.Env) -> None:
    error_cls = sup.configuration_error_cls()
    with pytest.raises(error_cls, match="freesound-login"):
        _tokens(env).access_token()


@pytest.mark.parametrize("content", [
    "", "not json", "[]", "null", "{}", '{"schema_version": 1}',
    json.dumps({"schema_version": 1, "access_token": "", "refresh_token": "r",
                "expires_at": 1, "scope": "read"}),
    json.dumps({"schema_version": 1, "access_token": "a", "refresh_token": "r",
                "expires_at": "tomorrow", "scope": "read"}),
    json.dumps({"schema_version": 1, "access_token": 7, "refresh_token": "r",
                "expires_at": 1, "scope": "read"}),
])
def test_a_corrupt_token_file_is_a_configuration_error(env: sup.Env, content: str) -> None:
    env.token_file.write_text(content, encoding="utf-8")
    with pytest.raises(sup.configuration_error_cls(), match="freesound-login"):
        _tokens(env).access_token()


def test_configuration_errors_do_not_echo_token_file_contents(env: sup.Env) -> None:
    env.token_file.write_text(f'{{"access_token": "{ACCESS_TOKEN}", broken', encoding="utf-8")
    with pytest.raises(sup.configuration_error_cls()) as caught:
        _tokens(env).access_token()
    assert ACCESS_TOKEN not in error_chain_text(caught.value)


@pytest.mark.parametrize("failure", [
    OAuthResponse(400, {"error": "invalid_grant"}, raw=b'{"error": "invalid_grant"}'),
    OAuthResponse(401, {}, raw=f"denied {REFRESH_TOKEN}".encode()),
    OAuthResponse(200, {}, raw=b"not json"),
    OAuthResponse(200, {"refresh_token": "x"}),
    OAuthResponse(200, {"access_token": "x"}),
])
def test_an_unrefreshable_expired_token_is_a_configuration_error_and_leaks_nothing(
    env: sup.Env, failure: OAuthResponse
) -> None:
    write_token_file(env.token_file, expires_at=NOW - 1)
    before = env.token_file.read_text(encoding="utf-8")
    with pytest.raises(sup.configuration_error_cls(), match="freesound-login") as caught:
        _tokens(env, FakePost(failure)).access_token()
    text = error_chain_text(caught.value)
    assert all(secret not in text for secret in ALL_SECRETS)
    assert env.token_file.read_text(encoding="utf-8") == before


def test_a_network_failure_during_refresh_leaks_no_url_or_token(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW - 1)
    boom = OSError(f"connect failed to {TOKEN_URL}?refresh_token={REFRESH_TOKEN}")
    with pytest.raises(Exception) as caught:  # noqa: B017 - the error family is unspecified
        _tokens(env, FakePost(boom)).access_token()
    text = error_chain_text(caught.value)
    assert REFRESH_TOKEN not in text and FAKE_CLIENT_SECRET not in text
    assert caught.value.__cause__ is None, "raise ... from None when the cause may carry a token"


def test_oauth_post_redirects_are_refused_as_configuration_errors(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW - 1)
    for status in (301, 302, 303, 307, 308):
        redirecting = OAuthResponse(
            status, {}, raw=b"", headers={"Location": "https://evil.example/steal"}
        )
        with pytest.raises(sup.configuration_error_cls()):
            _tokens(env, FakePost(redirecting)).access_token()


def test_oauth_responses_are_capped_at_64_kib(env: sup.Env) -> None:
    write_token_file(env.token_file, expires_at=NOW - 1)
    padding = " " * (64 * 1024 + 1)
    huge = json.dumps(token_payload()).encode() + padding.encode()
    with pytest.raises(sup.configuration_error_cls()):
        _tokens(env, FakePost(OAuthResponse(200, token_payload(), raw=huge))).access_token()


# --------------------------------------------------------------------------- token file location


def test_a_token_file_inside_the_repository_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Path(__file__).resolve().parents[3]
    target = repo / "orchestrator" / "freesound-token-test-never-created.json"
    # The repository counts as "under home", so only the repository rule can refuse it.
    with pytest.raises((sup.configuration_error_cls(), ValueError)):
        env = make_env(
            tmp_path, monkeypatch, freesound={"token_file": target}, home=repo.parent
        )
        _tokens(env).access_token()
    assert not target.exists()


def test_a_token_file_inside_the_configured_project_root_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = home / "myproject"
    project.mkdir(parents=True)
    target = project / "token.json"
    write_token_file(target)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TEST_FS_CLIENT_ID", FAKE_CLIENT_ID)
    monkeypatch.setenv("TEST_FS_CLIENT_SECRET", FAKE_CLIENT_SECRET)
    sup.block_network(monkeypatch)
    from orchestrator.platform.settings import Settings

    with pytest.raises((sup.configuration_error_cls(), ValueError)) as caught:
        settings = Settings(
            project_root=project,
            credentials={"freesound_client_id": "TEST_FS_CLIENT_ID",
                         "freesound_client_secret": "TEST_FS_CLIENT_SECRET"},
            freesound={"enabled": True, "api_terms_basis": "non_commercial",
                       "token_file": target},
        )
        sup.freesound_tokens_cls()(settings, now=lambda: NOW, post=FakePost()).access_token()
    assert ACCESS_TOKEN not in error_chain_text(caught.value)


def test_a_token_file_outside_the_user_home_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    target = outside / "token.json"
    write_token_file(target)
    with pytest.raises((sup.configuration_error_cls(), ValueError)):
        env = make_env(tmp_path, monkeypatch, freesound={"token_file": target})
        _tokens(env).access_token()


def test_a_token_file_under_the_user_home_and_outside_every_project_is_accepted(
    env: sup.Env,
) -> None:
    write_token_file(env.token_file, expires_at=NOW + 3600)
    assert _tokens(env).access_token() == ACCESS_TOKEN


# --------------------------------------------------------------------------- login


def _credentials_present(env: sup.Env) -> None:
    assert env.settings.resolve_credential("freesound_client_id") == FAKE_CLIENT_ID


def test_begin_login_builds_a_pkce_authorize_url(env: sup.Env) -> None:
    _credentials_present(env)
    start = sup.begin_login()(env.settings)
    parts = urlsplit(start.authorize_url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == sup.AUTHORIZE_URL
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert query["client_id"] == FAKE_CLIENT_ID
    assert query["response_type"] == "code"
    assert query["state"] == start.state
    assert query["code_challenge_method"] == "S256"
    digest = hashlib.sha256(start.code_verifier.encode("ascii")).digest()
    expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    assert query["code_challenge"] == expected
    assert start.code_verifier not in start.authorize_url
    assert FAKE_CLIENT_SECRET not in start.authorize_url


def test_login_state_and_verifier_are_random_urlsafe_and_unique(env: sup.Env) -> None:
    first, second = sup.begin_login()(env.settings), sup.begin_login()(env.settings)
    assert first.state != second.state and first.code_verifier != second.code_verifier
    assert len(first.state) >= 43 and re.fullmatch(r"[A-Za-z0-9_-]+", first.state)
    assert 43 <= len(first.code_verifier) <= 128
    assert re.fullmatch(r"[A-Za-z0-9._~-]+", first.code_verifier)


def test_login_start_expires_after_600_seconds_and_is_frozen(env: sup.Env) -> None:
    before = time.time()
    start = sup.begin_login()(env.settings)
    assert before + 590 <= start.expires_at <= time.time() + 610
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError, ValueError, AttributeError)):
        start.state = "other"


def test_the_code_verifier_is_never_written_to_disk(env: sup.Env, tmp_path: Path) -> None:
    start = sup.begin_login()(env.settings)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert start.code_verifier.encode() not in path.read_bytes(), path


def _replace(start, **changes):
    if dataclasses.is_dataclass(start):
        return dataclasses.replace(start, **changes)
    return start.model_copy(update=changes)


def test_complete_login_exchanges_the_code_and_saves_the_token_file(env: sup.Env) -> None:
    start = sup.begin_login()(env.settings)
    post = FakePost(OAuthResponse(200, token_payload()))
    sup.complete_login()(env.settings, start, "the-auth-code", post=post)
    assert len(post.calls) == 1
    url, form = post.calls[0]
    assert url == TOKEN_URL
    assert form["grant_type"] == "authorization_code"
    assert form["code"] == "the-auth-code"
    assert form["code_verifier"] == start.code_verifier
    assert form["client_id"] == FAKE_CLIENT_ID
    assert form["client_secret"] == FAKE_CLIENT_SECRET
    saved = _saved(env)
    assert set(saved) == TOKEN_KEYS
    assert saved["access_token"] == NEW_ACCESS_TOKEN
    assert saved["refresh_token"] == NEW_REFRESH_TOKEN
    secrets = env.settings.diagnostic_secrets()
    assert NEW_ACCESS_TOKEN in secrets and NEW_REFRESH_TOKEN in secrets


def test_a_login_start_is_single_use(env: sup.Env) -> None:
    start = sup.begin_login()(env.settings)
    post = FakePost()
    sup.complete_login()(env.settings, start, "code-one", post=post)
    with pytest.raises(ValueError):
        sup.complete_login()(env.settings, start, "code-two", post=post)
    assert len(post.calls) == 1


def test_an_expired_login_start_is_refused_before_any_exchange(env: sup.Env) -> None:
    start = _replace(sup.begin_login()(env.settings), expires_at=time.time() - 1)
    post = FakePost()
    with pytest.raises(ValueError):
        sup.complete_login()(env.settings, start, "late-code", post=post)
    assert post.calls == []
    assert not env.token_file.exists()


@pytest.mark.parametrize("code", ["", "has space", "tab\tseparated", "line\nbreak", "x" * 513])
def test_an_invalid_code_is_refused_before_any_exchange(env: sup.Env, code: str) -> None:
    start = sup.begin_login()(env.settings)
    post = FakePost()
    with pytest.raises(ValueError):
        sup.complete_login()(env.settings, start, code, post=post)
    assert post.calls == []


def test_a_512_character_code_is_accepted(env: sup.Env) -> None:
    start = sup.begin_login()(env.settings)
    post = FakePost()
    sup.complete_login()(env.settings, start, "c" * 512, post=post)
    assert len(post.calls) == 1


def test_a_failed_exchange_is_a_configuration_error_that_leaks_nothing(env: sup.Env) -> None:
    start = sup.begin_login()(env.settings)
    secret_code = "very-secret-auth-code"
    post = FakePost(OAuthResponse(400, {}, raw=f"bad code {secret_code}".encode()))
    with pytest.raises(sup.configuration_error_cls()) as caught:
        sup.complete_login()(env.settings, start, secret_code, post=post)
    text = error_chain_text(caught.value)
    assert secret_code not in text
    assert start.code_verifier not in text
    assert FAKE_CLIENT_SECRET not in text
    assert not env.token_file.exists()


def test_login_exchange_redirects_are_refused(env: sup.Env) -> None:
    start = sup.begin_login()(env.settings)
    redirecting = OAuthResponse(302, {}, raw=b"", headers={"Location": "https://evil.example/"})
    with pytest.raises(sup.configuration_error_cls()):
        sup.complete_login()(env.settings, start, "code", post=FakePost(redirecting))
    assert not env.token_file.exists()


def test_missing_client_credentials_are_a_configuration_error(
    env: sup.Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEST_FS_CLIENT_ID")
    with pytest.raises(sup.configuration_error_cls()):
        sup.begin_login()(env.settings)


def test_empty_client_secret_is_a_configuration_error(
    env: sup.Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_token_file(env.token_file, expires_at=NOW - 1)
    monkeypatch.setenv("TEST_FS_CLIENT_SECRET", "")
    with pytest.raises(sup.configuration_error_cls()):
        _tokens(env, FakePost()).access_token()
