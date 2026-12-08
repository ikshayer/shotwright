"""PKCE login and race-safe Freesound OAuth token persistence."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from orchestrator.platform.containment import ATOMIC_WRITE_DIRECTORY, ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings

from .http import API_BASE
from .models import FreesoundConfigurationError

TOKEN_URL = f"{API_BASE}/oauth2/access_token/"
AUTHORIZE_URL = f"{API_BASE}/oauth2/authorize/"
_TOKEN_FIELDS = frozenset({"schema_version", "access_token", "refresh_token", "expires_at", "scope"})
_TOKEN_HINT = "run shotwright freesound-login"
_LOCK_TIMEOUT_SECONDS = 30.0
_TOKEN_RESPONSE_LIMIT = 64 * 1024


@dataclass
class _LoginUse:
    lock: threading.Lock = field(default_factory=threading.Lock)
    used: bool = False


@dataclass(frozen=True)
class LoginStart:
    authorize_url: str
    state: str
    code_verifier: str
    expires_at: float
    _use: _LoginUse = field(default_factory=_LoginUse, repr=False, compare=False)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class _TokenFileLock(AbstractContextManager["_TokenFileLock"]):
    """A bounded cross-process lock; its stable file is created through ProjectRoot."""

    def __init__(self, root: ProjectRoot, filename: str) -> None:
        self.root, self.filename = root, filename
        self.handle = None

    def __enter__(self) -> _TokenFileLock:
        lock_relative = f"{self.filename}.lock"
        lock_path = self.root.resolve(lock_relative)
        if not lock_path.exists():
            def create_lock(path: Path) -> None:
                with path.open("xb") as stream:
                    stream.write(b"0")

            try:
                self.root.write_with(lock_relative, create_lock)
            except (FileExistsError, PermissionError):
                if not self.root.resolve(lock_relative).exists():
                    raise FreesoundConfigurationError("Freesound token lock cannot be created") from None
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        while True:
            try:
                handle = lock_path.open("r+b")
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                try:
                    handle.close()
                except (UnboundLocalError, OSError):
                    pass
                if time.monotonic() >= deadline:
                    raise FreesoundConfigurationError("Freesound token file is busy; retry shortly") from None
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
                continue
            self.handle = handle
            return self

    def __exit__(self, *_: object) -> None:
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


class FreesoundTokens:
    def __init__(
        self,
        settings: Settings,
        *,
        now: Callable[[], float] = time.time,
        post: Callable[[str, dict[str, str]], Any] | None = None,
    ) -> None:
        self.settings, self.now, self.post = settings, now, post

    def access_token(self) -> str:
        root, relative = _token_root(self.settings)
        with _TokenFileLock(root, relative):
            data = _read_tokens(root, relative, self.settings)
            if data["expires_at"] - self.now() < 300:
                data = self._exchange({
                    "grant_type": "refresh_token",
                    "refresh_token": data["refresh_token"],
                }, fallback_scope=data["scope"], refresh=True)
                _write_tokens(root, relative, data)
            return data["access_token"]

    def refresh(self, *, expected_access_token: str | None = None) -> str:
        """Force a refresh after a provider 401, unless another process already rotated it."""
        root, relative = _token_root(self.settings)
        with _TokenFileLock(root, relative):
            data = _read_tokens(root, relative, self.settings)
            if expected_access_token is not None and data["access_token"] != expected_access_token:
                return data["access_token"]
            data = self._exchange({
                "grant_type": "refresh_token",
                "refresh_token": data["refresh_token"],
            }, fallback_scope=data["scope"], refresh=True)
            _write_tokens(root, relative, data)
            return data["access_token"]

    def save_authorization_code(
        self,
        start: LoginStart,
        code: str,
        *,
        post: Callable[[str, dict[str, str]], Any] | None = None,
    ) -> None:
        client_id, client_secret = _credentials(self.settings)
        root, relative = _token_root(self.settings)
        exchange = self._exchange if post is None else FreesoundTokens(
            self.settings, now=self.now, post=post,
        )._exchange
        data = exchange({
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": start.code_verifier,
            "client_id": client_id,
            "client_secret": client_secret,
        }, fallback_scope="")
        with _TokenFileLock(root, relative):
            _write_tokens(root, relative, data)

    def _exchange(
        self,
        values: dict[str, str],
        *,
        fallback_scope: str,
        refresh: bool = False,
    ) -> dict[str, str | int | float]:
        client_id, client_secret = _credentials(self.settings)
        body = {**values, "client_id": client_id, "client_secret": client_secret}
        response = None
        network_failure = False
        try:
            if self.post is not None:
                posted = self.post(TOKEN_URL, body)
                if isinstance(posted, tuple) and len(posted) == 2:
                    status, raw = posted
                else:
                    response = posted
                    status = getattr(response, "status", getattr(response, "code", None))
                    raw = response.read(_TOKEN_RESPONSE_LIMIT + 1)
            else:
                request = urllib.request.Request(
                    TOKEN_URL,
                    data=urllib.parse.urlencode(body).encode("ascii"),
                    headers={
                        "User-Agent": self.settings.freesound.user_agent,
                        "Content-Type": "application/x-www-form-urlencoded",
                        "Accept": "application/json",
                    },
                    method="POST",
                )
                opener = urllib.request.build_opener(_NoRedirect())
                try:
                    response = opener.open(request, timeout=self.settings.freesound.request_timeout_seconds)
                except urllib.error.HTTPError as exc:
                    response = exc
                status = getattr(response, "status", getattr(response, "code", None))
                raw = response.read(_TOKEN_RESPONSE_LIMIT + 1)
            if type(status) is not int:
                raise FreesoundConfigurationError(f"Freesound OAuth response is invalid; {_TOKEN_HINT}")
            if not isinstance(raw, bytes):
                raise FreesoundConfigurationError(f"Freesound OAuth response is invalid; {_TOKEN_HINT}")
            if len(raw) > _TOKEN_RESPONSE_LIMIT:
                raise FreesoundConfigurationError(f"Freesound OAuth response exceeded its size limit; {_TOKEN_HINT}")
            if 300 <= status < 400:
                raise FreesoundConfigurationError(
                    f"Freesound token endpoint answered with a redirect, which is refused; {_TOKEN_HINT}"
                )
            if status >= 400:
                if status >= 500:
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "Freesound token service is unavailable")
                if status in {400, 401}:
                    raise FreesoundConfigurationError(
                        f"Freesound OAuth rejected the request (HTTP {status}); {_TOKEN_HINT}"
                    )
                raise JobError(JobErrorKind.PROVIDER_HTTP_4XX,
                               f"Freesound token service rejected the request (HTTP {status})")
        except JobError:
            raise
        except FreesoundConfigurationError:
            raise
        except (OSError, TimeoutError, urllib.error.URLError, http.client.HTTPException):
            network_failure = True
        except Exception:
            network_failure = True
        finally:
            if response is not None:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        network_failure = True
        if network_failure:
            if refresh:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "Freesound token refresh failed") from None
            raise FreesoundConfigurationError(f"Freesound OAuth request failed; {_TOKEN_HINT}") from None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise FreesoundConfigurationError(f"Freesound OAuth returned malformed JSON; {_TOKEN_HINT}") from None
        if not isinstance(payload, dict):
            raise FreesoundConfigurationError(f"Freesound OAuth response is invalid; {_TOKEN_HINT}")
        access = payload.get("access_token")
        refresh = payload.get("refresh_token")
        expires_in = payload.get("expires_in")
        scope = payload.get("scope", fallback_scope)
        if (not _valid_token(access) or not _valid_token(refresh)
                or isinstance(expires_in, bool) or not isinstance(expires_in, (int, float))
                or not math.isfinite(expires_in) or expires_in <= 0
                or not isinstance(scope, str)):
            raise FreesoundConfigurationError(f"Freesound OAuth response lacks valid tokens; {_TOKEN_HINT}")
        # Register tokens before any attempt to persist them.
        self.settings.register_runtime_secret(access)
        self.settings.register_runtime_secret(refresh)
        return {
            "schema_version": 1,
            "access_token": access,
            "refresh_token": refresh,
            "expires_at": self.now() + float(expires_in),
            "scope": scope,
        }


def begin_login(settings: Settings) -> LoginStart:
    if not settings.freesound.enabled:
        raise FreesoundConfigurationError(
            "freesound is disabled; set [freesound] enabled = true"
        )
    client_id, _ = _credentials(settings)
    now = time.time()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    query = urllib.parse.urlencode({
        "client_id": client_id,
        "response_type": "code",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    return LoginStart(f"{AUTHORIZE_URL}?{query}", state, verifier, now + 600.0)


def complete_login(
    settings: Settings,
    start: LoginStart,
    code: str,
    *,
    post: Callable[[str, dict[str, str]], Any] | None = None,
) -> None:
    if not isinstance(start, LoginStart):
        raise FreesoundConfigurationError("Freesound login state is invalid; begin login again")
    with start._use.lock:
        if start._use.used:
            raise FreesoundConfigurationError("Freesound login state has already been used; begin login again")
        start._use.used = True
    if time.time() >= start.expires_at:
        raise FreesoundConfigurationError("Freesound login expired; begin login again")
    if (not isinstance(code, str) or not code or len(code) > 512
            or any(char.isspace() for char in code)):
        raise FreesoundConfigurationError("Freesound authorization code is invalid; begin login again")
    FreesoundTokens(settings).save_authorization_code(start, code, post=post)


def token_file_parseable(settings: Settings) -> bool:
    root, relative = _token_root(settings)
    with _TokenFileLock(root, relative):
        _read_tokens(root, relative, settings)
    return True


def inspect_token_file_readonly(settings: Settings) -> Literal["valid", "invalid", "unconfirmed"]:
    """Inspect the Freesound OAuth token file without locking or writing anything.

    A concurrent update or unreadable lock/encoding state returns ``"unconfirmed"`` rather
    than creating a ``.lock`` file.
    """
    try:
        root, relative = _token_root(settings)
    except FreesoundConfigurationError:
        return "invalid"
    try:
        text = root.read_text(relative, encoding="utf-8")
    except PermissionError:
        return "unconfirmed"
    except UnicodeError:
        return "unconfirmed"
    except OSError:
        return "invalid"
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return "unconfirmed"
    try:
        _validate_token_payload(raw, settings, register_secrets=False)
    except FreesoundConfigurationError:
        return "invalid"
    return "valid"


def _credentials(settings: Settings) -> tuple[str, str]:
    try:
        client_id = settings.resolve_credential("freesound_client_id")
        client_secret = settings.resolve_credential("freesound_client_secret")
    except (KeyError, ValueError):
        raise FreesoundConfigurationError(
            "Freesound client credentials are missing; configure [credentials].freesound_client_id "
            "and freesound_client_secret"
        ) from None
    settings.register_runtime_secret(client_id)
    settings.register_runtime_secret(client_secret)
    return client_id, client_secret


def _token_root(settings: Settings, additional_roots: tuple[Path, ...] = ()) -> tuple[ProjectRoot, str]:
    configured = settings.freesound.token_file
    if configured is None or not configured.is_absolute():
        raise FreesoundConfigurationError(f"Freesound token_file must be an absolute path; {_TOKEN_HINT}")
    try:
        if configured.is_symlink():
            raise ValueError("token file may not be a symlink")
        token_path = configured.resolve(strict=False)
        parent = token_path.parent.resolve(strict=True)
    except (OSError, ValueError):
        raise FreesoundConfigurationError(f"Freesound token directory is unavailable; {_TOKEN_HINT}") from None
    home = Path.home().resolve(strict=False)
    roots = (
        Path(__file__).resolve().parents[3],
        settings.project_root.resolve(strict=False),
        *additional_roots,
    )
    try:
        if not token_path.is_relative_to(home):
            raise ValueError("token file must be under user home")
        for root in roots:
            if token_path.is_relative_to(root.resolve(strict=False)):
                raise ValueError("token file overlaps a protected root")
        root = ProjectRoot(parent)
    except (OSError, ValueError):
        raise FreesoundConfigurationError(
            "Freesound token_file must be under Path.home() and outside repository and project roots"
        ) from None
    return root, token_path.name


def _validate_token_payload(
    raw: Any,
    settings: Settings,
    *,
    register_secrets: bool = True,
) -> dict[str, str | int | float]:
    if (not isinstance(raw, dict) or set(raw) != _TOKEN_FIELDS or raw.get("schema_version") != 1
            or type(raw.get("schema_version")) is not int
            or not _valid_token(raw.get("access_token"))
            or not _valid_token(raw.get("refresh_token"))
            or isinstance(raw.get("expires_at"), bool)
            or not isinstance(raw.get("expires_at"), (int, float))
            or not math.isfinite(raw["expires_at"])
            or not isinstance(raw.get("scope"), str)):
        raise FreesoundConfigurationError(f"Freesound token file is missing or malformed; {_TOKEN_HINT}")
    if register_secrets:
        settings.register_runtime_secret(raw["access_token"])
        settings.register_runtime_secret(raw["refresh_token"])
    return {
        "schema_version": 1,
        "access_token": raw["access_token"],
        "refresh_token": raw["refresh_token"],
        "expires_at": float(raw["expires_at"]),
        "scope": raw["scope"],
    }


def _read_tokens(root: ProjectRoot, relative: str, settings: Settings) -> dict[str, str | int | float]:
    try:
        raw = json.loads(root.read_text(relative, encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise FreesoundConfigurationError(f"Freesound token file is missing or malformed; {_TOKEN_HINT}") from None
    return _validate_token_payload(raw, settings, register_secrets=True)


def _write_tokens(root: ProjectRoot, relative: str, data: dict[str, str | int | float]) -> None:
    # The only sanctioned token write outside a project root (AUDIO_SOURCES_CONTRACT.md, A1.6).
    # ProjectRoot.write_text stages and atomically replaces this file under its own root.
    # On POSIX a new file takes the umask (often 0644), so the token directory must be
    # owner-only: that protects the staged file as well as the final one. On Windows the
    # file inherits the private ACL of the user's profile, where token_file must live.
    if os.name == "posix" and root.path.stat().st_mode & 0o077:
        raise FreesoundConfigurationError(
            f"Freesound token directory {root.path} must be private; run chmod 700 on it"
        )
    try:
        root.write_text(relative, json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")
        if os.name == "posix":
            os.chmod(root.resolve(relative), 0o600)
        staging = root.resolve(ATOMIC_WRITE_DIRECTORY)
        try:
            staging.rmdir()
        except FileNotFoundError:
            pass
    except (OSError, ValueError):
        raise FreesoundConfigurationError(f"Freesound token file could not be saved; {_TOKEN_HINT}") from None


def _valid_token(value: object) -> bool:
    return (isinstance(value, str) and bool(value) and len(value) <= 8192
            and value == value.strip() and value.isascii() and value.isprintable()
            and not any(char.isspace() for char in value))
