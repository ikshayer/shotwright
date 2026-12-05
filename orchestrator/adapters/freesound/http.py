"""Bounded Freesound HTTPS transport with explicit download redirect handling."""

from __future__ import annotations

import http.client
import json
import math
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import PurePosixPath
from typing import Any

from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings

from .models import FreesoundConfigurationError

API_BASE = "https://freesound.org/apiv2"
_CHUNK_BYTES = 64 * 1024
_JSON_MAX_BYTES = 4 * 1024 * 1024
_DOWNLOAD_HOSTS = frozenset({"freesound.org", "cdn.freesound.org"})


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class FreesoundHTTP:
    def __init__(self, settings: Settings, *, opener=None, sleep=None) -> None:
        self.settings = settings
        self.sleep = sleep or time.sleep
        self.opener = opener or urllib.request.build_opener(_NoRedirect()).open

    def get_json(self, path: str, params: dict[str, Any]) -> dict:
        url = self._api_url(path, params)
        if not self.settings.freesound.enabled:
            raise FreesoundConfigurationError(
                "freesound is disabled; set [freesound] enabled = true"
            )
        from .oauth import FreesoundTokens

        tokens = FreesoundTokens(self.settings)
        token = tokens.access_token()
        transport_failed = False
        try:
            raw = self._get_api_json(url, tokens, token)
        except (OSError, TimeoutError, urllib.error.URLError, http.client.HTTPException):
            transport_failed = True
        if transport_failed:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "Freesound search request failed") from None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound returned malformed JSON") from None
        if not isinstance(payload, dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound JSON response is not an object")
        return payload

    def get_original(self, sound_id: int, *, max_bytes: int) -> tuple[bytes, str]:
        if type(sound_id) is not int or sound_id < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("sound_id and max_bytes must be positive integers")
        if not self.settings.freesound.enabled:
            raise FreesoundConfigurationError(
                "freesound is disabled; set [freesound] enabled = true"
            )
        from .oauth import FreesoundTokens

        tokens = FreesoundTokens(self.settings)
        original_url = f"{API_BASE}/sounds/{sound_id}/download/"
        refreshed = False
        for attempt in range(1, self.settings.freesound.max_attempts + 1):
            token = tokens.access_token()
            current = original_url
            auth = True
            redirects = 0
            refreshing = False
            try:
                while True:
                    try:
                        parsed = _validate_download_url(current)
                    except ValueError:
                        raise JobError(JobErrorKind.INVALID_MANIFEST,
                                       "Freesound download URL is disallowed") from None
                    if auth and (parsed.hostname != "freesound.org" or not parsed.path.startswith("/apiv2/")):
                        raise JobError(JobErrorKind.INVALID_MANIFEST, "Freesound authenticated URL is disallowed")
                    headers = {
                        "User-Agent": self.settings.freesound.user_agent,
                        "Accept": "*/*",
                    }
                    if auth:
                        headers["Authorization"] = f"Bearer {token}"
                    request = urllib.request.Request(current, headers=headers, method="GET")
                    response = self._open(request)
                    status = _status(response)
                    if status == 401 and current == original_url:
                        _close(response)
                        if refreshed:
                            raise FreesoundConfigurationError(
                                "Freesound rejected the refreshed token; run cctv-pipeline freesound-login"
                            )
                        refreshing = True
                        token = tokens.refresh(expected_access_token=token)
                        refreshed = True
                        refreshing = False
                        current, auth, redirects = original_url, True, 0
                        continue
                    if status in {301, 302, 303, 307, 308}:
                        location = _header(response, "Location")
                        _close(response)
                        if redirects >= 3 or not location:
                            raise JobError(JobErrorKind.PROVIDER_HTTP_4XX, "Freesound download redirect was refused")
                        target = urllib.parse.urljoin(current, location)
                        try:
                            _validate_download_url(target)
                        except ValueError:
                            raise JobError(JobErrorKind.INVALID_MANIFEST, "Freesound download redirect target is disallowed") from None
                        current, auth = target, False
                        redirects += 1
                        continue
                    if status == 429:
                        retry_after = _retry_after(response)
                        _close(response)
                        error = JobError(JobErrorKind.PROVIDER_RATE_LIMIT, "Freesound rate limit reached")
                        error.retry_after = retry_after
                        raise error
                    if status >= 500:
                        _close(response)
                        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "Freesound service is unavailable")
                    if status >= 400:
                        _close(response)
                        raise JobError(
                            JobErrorKind.PROVIDER_HTTP_4XX,
                            "Freesound sound does not exist or is not downloadable" if status == 404
                            else f"Freesound rejected the download request (HTTP {status})",
                        )
                    try:
                        data = _read_bounded(response, max_bytes)
                        extension = _filename_extension(response, current)
                    finally:
                        _close(response)
                    if not data:
                        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound returned an empty original file")
                    return data, extension
            except FreesoundConfigurationError:
                raise
            except JobError as exc:
                if refreshing:
                    raise
                if (exc.kind not in {JobErrorKind.PROVIDER_RATE_LIMIT, JobErrorKind.WORKER_UNREACHABLE}
                        or attempt >= self.settings.freesound.max_attempts):
                    raise
                self.sleep(_retry_delay(exc, attempt))
            except (OSError, TimeoutError, urllib.error.URLError, http.client.HTTPException):
                if attempt >= self.settings.freesound.max_attempts:
                    break
                self.sleep(min(2.0 ** (attempt - 1), 60.0))
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "Freesound download failed") from None

    def _get_api_json(self, url: str, tokens, token: str) -> bytes:
        refreshed = False
        attempt = 1
        while attempt <= self.settings.freesound.max_attempts:
            request = urllib.request.Request(url, headers={
                "User-Agent": self.settings.freesound.user_agent,
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            }, method="GET")
            try:
                response = self._open(request)
            except (OSError, TimeoutError, urllib.error.URLError, http.client.HTTPException):
                if attempt >= self.settings.freesound.max_attempts:
                    break
                else:
                    self.sleep(min(2.0 ** (attempt - 1), 60.0))
                    attempt += 1
                    continue
            status = _status(response)
            if status == 401:
                _close(response)
                if refreshed:
                    raise FreesoundConfigurationError(
                        "Freesound rejected the refreshed token; run cctv-pipeline freesound-login"
                    )
                token = tokens.refresh(expected_access_token=token)
                refreshed = True
                continue
            if status == 429:
                retry_after = _retry_after(response)
                _close(response)
                error = JobError(JobErrorKind.PROVIDER_RATE_LIMIT, "Freesound rate limit reached")
                error.retry_after = retry_after
                if attempt >= self.settings.freesound.max_attempts:
                    raise error
                self.sleep(_retry_delay(error, attempt))
                attempt += 1
                continue
            if status >= 500:
                _close(response)
                if attempt >= self.settings.freesound.max_attempts:
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "Freesound service is unavailable")
                self.sleep(min(2.0 ** (attempt - 1), 60.0))
                attempt += 1
                continue
            if status >= 300:
                _close(response)
                if status == 404 and urllib.parse.urlsplit(url).path.startswith("/apiv2/sounds/"):
                    raise JobError(
                        JobErrorKind.PROVIDER_HTTP_4XX,
                        "Freesound sound does not exist or is not downloadable",
                    )
                raise JobError(JobErrorKind.PROVIDER_HTTP_4XX, f"Freesound rejected the request (HTTP {status})")
            try:
                return _read_bounded(response, _JSON_MAX_BYTES)
            finally:
                _close(response)
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "Freesound search request failed") from None

    def _api_url(self, path: str, params: dict[str, Any]) -> str:
        if (not isinstance(path, str) or not path.startswith("/") or path.startswith("//")
                or "\\" in path or ":" in path or ".." in path.split("/")
                or not isinstance(params, dict)):
            raise ValueError("Freesound API paths must be safe relative paths")
        query = urllib.parse.urlencode(params, doseq=True, quote_via=urllib.parse.quote)
        return f"{API_BASE}{path}" + (f"?{query}" if query else "")

    def _open(self, request):
        try:
            _reject_unsafe_url_characters(request.full_url)
        except (AttributeError, ValueError):
            raise JobError(JobErrorKind.INVALID_MANIFEST,
                           "Freesound URL contains disallowed whitespace or control characters") from None
        try:
            if callable(getattr(self.opener, "open", None)):
                return self.opener.open(request, timeout=self.settings.freesound.request_timeout_seconds)
            return self.opener(request, timeout=self.settings.freesound.request_timeout_seconds)
        except urllib.error.HTTPError as exc:
            return exc


def _validate_download_url(url: str):
    try:
        _reject_unsafe_url_characters(url)
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except (TypeError, ValueError):
        raise ValueError("malformed download URL") from None
    if (parsed.scheme != "https" or host not in _DOWNLOAD_HOSTS or port not in (None, 443)
            or parsed.username or parsed.password or parsed.fragment
            ):
        raise ValueError("download URL is outside the HTTPS host allowlist")
    return parsed


def _reject_unsafe_url_characters(url: str) -> None:
    if (not isinstance(url, str)
            or any(char.isspace() or unicodedata.category(char) == "Cc" for char in url)):
        raise ValueError("URL contains disallowed whitespace or control characters")


def _read_bounded(response, max_bytes: int) -> bytes:
    chunks = bytearray()
    while True:
        block = response.read(min(_CHUNK_BYTES, max_bytes + 1 - len(chunks)))
        if not block:
            break
        if not isinstance(block, bytes):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound returned a non-binary response")
        chunks.extend(block)
        if len(chunks) > max_bytes:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound original exceeds max_download_bytes")
    return bytes(chunks)


def _filename_extension(response, final_url: str) -> str:
    header = _header(response, "Content-Disposition")
    if isinstance(header, str):
        message = Message()
        message["content-disposition"] = header
        filename = message.get_filename()
        if isinstance(filename, str):
            extension = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
            if extension and len(extension) <= 12 and extension[1:].isalnum():
                return extension[1:]
    extension = PurePosixPath(urllib.parse.urlsplit(final_url).path).suffix.lower()
    return extension[1:] if extension and len(extension) <= 12 and extension[1:].isalnum() else "bin"


def _status(response) -> int:
    status = getattr(response, "status", getattr(response, "code", 200))
    if type(status) is not int or not 100 <= status <= 599:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound response status is invalid")
    return status


def _header(response, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get(name)
    return value if isinstance(value, str) else None


def _retry_after(response) -> float | None:
    value = _header(response, "Retry-After")
    try:
        parsed = float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    return min(parsed, 60.0) if parsed is not None and math.isfinite(parsed) and parsed >= 0 else None


def _retry_delay(error: JobError, attempt: int) -> float:
    retry_after = getattr(error, "retry_after", None)
    if error.kind is JobErrorKind.PROVIDER_RATE_LIMIT and retry_after is not None:
        return min(float(retry_after), 60.0)
    policy = error.kind.policy.retry
    return min(policy.delay_before_retry(attempt), 60.0) if policy else 0.0


def _close(response) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()
