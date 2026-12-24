"""One-step setup registry, interactive/non-interactive wizard, and read-only status."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import subprocess
import shutil
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import click
from pydantic import BaseModel

from orchestrator.adapters.comfyui.profiles import (
    MATFUSE_CLIP_PINS,
    MATFUSE_CLIP_REPOSITORY,
    MATFUSE_CLIP_REVISION,
    MATFUSE_PINS,
    MATFUSE_REPOSITORY,
    MATFUSE_REVISION,
    LICENSE_TERMS,
    PROFILES,
    STABLE_AUDIO_PINS,
    TRELLIS_BRIA_PIN,
    TRELLIS_DINO_PIN,
    TRELLIS_CONFIG_PINS,
    TRELLIS_CUSTOM_NODE_NAMES,
    TRELLIS_GGUF_PINS,
    TRELLIS_SAFETENSOR_PINS,
    TRELLIS_GGUF_REVISION,
    TRELLIS_GGUF_SOURCE,
)
from orchestrator.adapters.tts.core import INDEXTTS2_COMMIT, INDEXTTS2_WEIGHT_PINS
from orchestrator.adapters.tts.indextts2 import inspect_indextts2_runtime
from orchestrator.platform import doctor
from orchestrator.jobs.process_lifetime import job_session_lifetime_status
from orchestrator.platform.containment import (
    ATOMIC_WRITE_DIRECTORY,
    ContainmentError,
    ProjectRoot,
    ensure_root_directory,
    is_symlink_or_junction,
)
from orchestrator.platform.loopback_token import (
    INVALID_TOKEN_MESSAGE,
    TOKEN_ENV,
    TokenError,
    is_valid_token,
    redact,
)
from orchestrator.platform.runtime_locations import default_repository_root, resolve_runtime_directory
from orchestrator.platform.settings import (
    BinariesSettings,
    ImageModelSettings,
    MatfuseSettings,
    Settings,
    SettingsError,
    TrellisSettings,
    default_settings_dir,
    default_settings_path,
    parse_settings,
    resolve_settings,
    resolve_settings_path,
)

SETUP_EXIT_COMPLETE = 0
SETUP_EXIT_FAILED = 1
SETUP_EXIT_USAGE = 2
SETUP_EXIT_INCOMPLETE = 3

StageStatusCode = Literal["ready", "unverified", "skipped", "missing", "misconfigured"]
WizardStageResultCode = Literal["ready", "unverified", "pointed", "skipped", "missing", "misconfigured"]
StageChoiceKind = Literal["found", "point", "install", "skip"]

_SKIP_DIR_NAMES = frozenset({".git", "__pycache__", ".venv", "python_embeded", "node_modules"})
_DEFAULT_REPO_ROOT = default_repository_root()
_WINDOWS_BLENDER_FALLBACKS: tuple[Path, ...] = (Path(r"D:\Blender\blender.exe"),)
_POSIX_BLENDER_FALLBACKS: tuple[Path, ...] = (
    Path("/usr/bin/blender"),
    Path("/usr/local/bin/blender"),
    Path("/Applications/Blender.app/Contents/MacOS/Blender"),
)
_WINDOWS_FFMPEG_FALLBACKS: tuple[Path, ...] = (Path(r"C:\ffmpeg\bin\ffmpeg.exe"),)
_POSIX_FFMPEG_FALLBACKS: tuple[Path, ...] = (
    Path("/usr/bin/ffmpeg"),
    Path("/usr/local/bin/ffmpeg"),
)
_WINDOWS_COMFYUI_FALLBACKS: tuple[Path, ...] = (
    Path(r"E:\AI\ComfyUI_0.44.0\ComfyUI_windows_portable"),
    Path(r"C:\ComfyUI_windows_portable"),
)
_POSIX_COMFYUI_FALLBACKS: tuple[Path, ...] = ()
_WINDOWS_WEIGHTS_FALLBACKS: tuple[Path, ...] = (Path(r"E:\AI\pipeline-models"),)
_POSIX_WEIGHTS_FALLBACKS: tuple[Path, ...] = (Path.home() / "pipeline-models",)


def _field_default(model_cls: type[BaseModel], field_name: str) -> Any:
    return model_cls.model_fields[field_name].default


class UserEnvironmentBackend(Protocol):
    """Persistence boundary for ``SHOTWRIGHT_TOKEN`` in the user environment."""

    def get_user_env(self, name: str) -> str | None:
        """Read ``name`` from the user environment, or None if unset."""

    def set_user_env(self, name: str, value: str) -> str | None:
        """Store ``name=value``; return an optional shell-profile line when manual export is needed."""


def _broadcast_setting_change() -> bool:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    send_timeout = user32.SendMessageTimeoutW
    send_timeout.argtypes = (
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPCWSTR,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_size_t),
    )
    send_timeout.restype = wintypes.LPARAM
    hwnd_broadcast = 0xFFFF
    wm_settingchange = 0x001A
    smto_abortifhung = 0x0002
    result = ctypes.c_size_t()
    return bool(send_timeout(
        hwnd_broadcast,
        wm_settingchange,
        0,
        "Environment",
        smto_abortifhung,
        1000,
        ctypes.byref(result),
    ))


class WindowsRegistryEnvironmentBackend:
    """Read/write ``HKCU\\Environment`` and broadcast ``WM_SETTINGCHANGE``."""

    def __init__(self, *, broadcast_fn: Callable[[], bool] | None = None) -> None:
        self._broadcast_fn = broadcast_fn
        self.last_warning: str | None = None

    def get_user_env(self, name: str) -> str | None:
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ) as key:
                value, _kind = winreg.QueryValueEx(key, name)
        except FileNotFoundError:
            return None
        return str(value) if value else None

    def set_user_env(self, name: str, value: str) -> str | None:
        import winreg

        self.last_warning = None
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE
        ) as key:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)

        broadcast = self._broadcast_fn or _broadcast_setting_change
        if not broadcast():
            self.last_warning = (
                f"{name} was stored in HKCU\\Environment, but broadcasting WM_SETTINGCHANGE "
                "failed; new terminals may need a sign-out to see it."
            )
        return None


class PosixTokenFileBackend:
    """Store the generated token in a contained ``0600`` file and emit a profile snippet."""

    def __init__(self, settings_dir: Path) -> None:
        resolved_dir = settings_dir.expanduser().resolve(strict=False)
        self.token_file = resolved_dir / "loopback_token"

    def get_user_env(self, name: str) -> str | None:
        if not self.token_file.is_file():
            return None
        try:
            config_root = ProjectRoot(self.token_file.parent)
            value = config_root.read_text(self.token_file.name, encoding="utf-8").strip()
        except (OSError, ContainmentError):
            return None
        return value or None

    def set_user_env(self, name: str, value: str) -> str | None:
        config_root = ensure_root_directory(self.token_file.parent)
        written = config_root.write_text(self.token_file.name, value + "\n", mode=0o600)
        try:
            config_root.resolve(ATOMIC_WRITE_DIRECTORY).rmdir()
        except OSError:
            pass
        return f'export {name}="$(cat {shlex.quote(str(written))})"'


def default_env_backend(settings_dir: Path) -> UserEnvironmentBackend:
    """Select the platform-appropriate user-environment backend for token persistence."""
    if os.name == "nt":
        return WindowsRegistryEnvironmentBackend()
    return PosixTokenFileBackend(settings_dir)


@dataclass(frozen=True)
class TokenSetupOutcome:
    """Non-secret summary of the token step."""

    status: Literal["kept", "generated"]
    source: Literal["process_env", "user_env"]
    profile_line: str | None = None
    token_file: str | None = None
    warning: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"status": self.status, "source": self.source}
        if self.profile_line is not None:
            payload["profile_line"] = self.profile_line
        if self.token_file is not None:
            payload["token_file"] = self.token_file
        if self.warning is not None:
            payload["warning"] = self.warning
        return payload


def ensure_loopback_token(
    backend: UserEnvironmentBackend,
    *,
    token_generator: Callable[[], str] | None = None,
) -> tuple[TokenSetupOutcome, str]:
    """Keep an existing valid token or generate and store a new one.

    Returns ``(outcome, token)`` where ``token`` is kept strictly in-memory for
    diagnostic redaction and must never be printed, logged, or written to settings.
    """
    process_value = os.environ.get(TOKEN_ENV, "")
    if process_value:
        if not is_valid_token(process_value):
            raise TokenError(INVALID_TOKEN_MESSAGE)
        return TokenSetupOutcome(status="kept", source="process_env"), process_value

    existing_user = backend.get_user_env(TOKEN_ENV)
    if existing_user:
        if not is_valid_token(existing_user):
            raise TokenError(INVALID_TOKEN_MESSAGE)
        token_file = getattr(backend, "token_file", None)
        profile_line = (
            f'export {TOKEN_ENV}="$(cat {shlex.quote(str(token_file))})"'
            if isinstance(token_file, Path)
            else None
        )
        return (
            TokenSetupOutcome(
                status="kept",
                source="user_env",
                profile_line=profile_line,
                token_file=str(token_file) if isinstance(token_file, Path) else None,
            ),
            existing_user,
        )

    generator = token_generator or (lambda: secrets.token_hex(32))
    generated = generator()
    if not is_valid_token(generated):
        raise TokenError(INVALID_TOKEN_MESSAGE)
    profile_line = backend.set_user_env(TOKEN_ENV, generated)
    token_file = getattr(backend, "token_file", None)
    warning = getattr(backend, "last_warning", None)
    return (
        TokenSetupOutcome(
            status="generated",
            source="user_env",
            profile_line=profile_line,
            token_file=str(token_file) if isinstance(token_file, Path) else None,
            warning=warning if isinstance(warning, str) and warning else None,
        ),
        generated,
    )


@dataclass(frozen=True)
class WeightPinSpec:
    """Minimal pin descriptor for size-first, sha256-second scanning."""

    label: str
    relative_path: str
    sha256: str
    bytes: int | None = None
    source: str = ""
    license_id: str = ""
    access: Literal["anonymous", "huggingface_token"] = "anonymous"


class SetupInstallError(ValueError):
    """A pinned-weight install was refused or failed without exposing credentials."""


@dataclass(frozen=True)
class InstallTarget:
    """One pinned artifact and its contained destination root."""

    pin: WeightPinSpec
    root: Path
    relative_path: str
    explicit_user_path: bool = False

    @property
    def path(self) -> Path:
        return self.root / Path(self.relative_path)


@dataclass(frozen=True)
class InstallDiskSpace:
    """Space summary for one destination volume."""

    location: Path
    free_bytes: int
    required_bytes: int


_GENERIC_DOWNLOAD_USER_AGENT = "Shotwright setup (pinned artifact installer)"
_HF_TOKEN_ENV = "HF_TOKEN"
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def _is_huggingface_host(host: str | None) -> bool:
    normalized = (host or "").lower().rstrip(".")
    return normalized == "huggingface.co" or normalized.endswith(".huggingface.co")


def _is_huggingface_https_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return parsed.scheme.lower() == "https" and _is_huggingface_host(parsed.hostname)


def download_url_for_source(source: str) -> str:
    """Convert a Hugging Face file page URL to the matching pinned resolve URL."""
    parsed = urllib.parse.urlsplit(source)
    if not _is_huggingface_host(parsed.hostname):
        return source
    path = parsed.path
    before, marker, after = path.partition("/blob/")
    if marker:
        path = f"{before}/resolve/{after}"
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))
    return source


def _huggingface_repository_page(source: str) -> str:
    parsed = urllib.parse.urlsplit(source)
    if not _is_huggingface_host(parsed.hostname):
        return "https://huggingface.co/"
    path = parsed.path
    for marker in ("/blob/", "/resolve/"):
        if marker in path:
            path = path.split(marker, 1)[0]
            break
    return urllib.parse.urlunsplit(("https", parsed.netloc, path.rstrip("/"), "", ""))


def _license_terms(pin: WeightPinSpec):
    try:
        return LICENSE_TERMS[pin.license_id]
    except KeyError:
        raise SetupInstallError(
            f"Pinned file {pin.label} has no recorded licence metadata; refusing to install it."
        ) from None


def _target_path_if_present(target: InstallTarget) -> Path | None:
    """Resolve an existing destination without following an uncontained path."""
    if not target.root.exists():
        return None
    if is_symlink_or_junction(target.root):
        raise SetupInstallError(f"Destination root for {target.pin.label} is a symlink or junction.")
    try:
        root = ProjectRoot(target.root)
        resolved = root.resolve(target.relative_path)
    except (ContainmentError, OSError):
        raise SetupInstallError(
            f"Destination for {target.pin.label} is outside its configured root or invalid."
        ) from None
    lexical_target = target.root / Path(target.relative_path)
    if is_symlink_or_junction(lexical_target):
        raise SetupInstallError(f"Destination for {target.pin.label} is a symlink or junction.")
    if resolved.exists() and not resolved.is_file():
        raise SetupInstallError(f"Destination for {target.pin.label} exists but is not a file.")
    return resolved if resolved.is_file() else None


def _verified_target_path(target: InstallTarget, *, hasher: Callable[[Path], str]) -> Path | None:
    path = _target_path_if_present(target)
    if path is None:
        return None
    if _matches_pin(path, target.pin, hasher=hasher):
        return path
    return None


def _nearest_existing_directory(path: Path) -> Path:
    candidate = path.expanduser()
    while not candidate.is_dir():
        parent = candidate.parent
        if parent == candidate:
            raise SetupInstallError(f"Cannot inspect free space for destination {path}.")
        candidate = parent
    return candidate


def _preflight_install_space(
    targets: Sequence[InstallTarget],
    reusable: set[InstallTarget],
) -> tuple[InstallDiskSpace, ...]:
    groups: dict[int, dict[str, Any]] = {}
    for target in targets:
        if target.pin.bytes is None:
            raise SetupInstallError(
                f"Pinned file {target.pin.label} has no recorded exact byte size; refusing to install it."
            )
        if target.pin.bytes < 0:
            raise SetupInstallError(f"Pinned file {target.pin.label} has an invalid byte size.")
        location = _nearest_existing_directory(target.root)
        try:
            device = location.stat().st_dev
            free_bytes = shutil.disk_usage(location).free
        except OSError:
            raise SetupInstallError(
                f"Cannot inspect free space for {target.pin.label} at its destination."
            ) from None
        group = groups.setdefault(device, {"location": target.root, "free": free_bytes, "required": 0})
        if target not in reusable:
            group["required"] += target.pin.bytes
    return tuple(
        InstallDiskSpace(location=row["location"], free_bytes=row["free"], required_bytes=row["required"])
        for row in groups.values()
    )


def _resolved_install_destinations(targets: Sequence[InstallTarget]) -> None:
    """Reject two pins that resolve to the same filesystem destination."""
    seen: dict[str, tuple[InstallTarget, Path]] = {}
    for target in targets:
        try:
            resolved = target.path.expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            raise SetupInstallError(
                f"Cannot resolve destination for pinned file {target.pin.label}."
            ) from None
        key = os.path.normcase(str(resolved))
        previous = seen.get(key)
        if previous is not None:
            first, first_path = previous
            collision_path = resolved if first_path != resolved else first_path
            raise SetupInstallError(
                f"Pinned destinations collide: {first.pin.label} and {target.pin.label} "
                f"both resolve to {collision_path}."
            )
        seen[key] = (target, resolved)


class _SafeHuggingFaceRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never forward bearer credentials beyond HTTPS Hugging Face hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if not _is_huggingface_https_url(newurl):
            for mapping in (redirected.headers, redirected.unredirected_hdrs):
                for name in tuple(mapping):
                    if name.lower() == "authorization":
                        mapping.pop(name, None)
        return redirected


def _open_download_request(request: urllib.request.Request):
    opener = urllib.request.build_opener(_SafeHuggingFaceRedirectHandler())
    return opener.open(request, timeout=60)


def _access_required_error(pin: WeightPinSpec) -> SetupInstallError:
    repository_page = _huggingface_repository_page(pin.source)
    return SetupInstallError(
        f"A Hugging Face token with access to the repository for {pin.label} is required. "
        f"Request access at {repository_page}, set HF_TOKEN, and retry."
    )


def _download_request_for_pin(pin: WeightPinSpec, token: str | None) -> urllib.request.Request:
    url = download_url_for_source(pin.source)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise SetupInstallError(f"Pinned source for {pin.label} is not an HTTPS URL.")
    headers = {"User-Agent": _GENERIC_DOWNLOAD_USER_AGENT}
    if pin.access == "huggingface_token":
        if not _is_huggingface_https_url(url):
            raise SetupInstallError(f"Gated source for {pin.label} is not hosted on huggingface.co.")
        if not token:
            raise _access_required_error(pin)
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def _download_target(
    target: InstallTarget,
    *,
    token: str | None,
) -> Path:
    pin = target.pin
    if pin.bytes is None:
        raise SetupInstallError(
            f"Pinned file {pin.label} has no recorded exact byte size; refusing to download it."
        )
    root = ensure_root_directory(target.root)
    relative = Path(target.relative_path)
    parent_relative = relative.parent.as_posix()
    if parent_relative not in ("", "."):
        root.make_dir(parent_relative)
    final_path = root.resolve(target.relative_path)
    if is_symlink_or_junction(target.root / relative):
        raise SetupInstallError(f"Destination for {pin.label} is a symlink or junction.")
    if target.explicit_user_path and final_path.exists():
        raise SetupInstallError(
            f"Refusing to overwrite existing file at explicit configured path {final_path} for {pin.label}; "
            "move or rename it or update settings to point to a different path."
        )
    temporary_relative = (relative.parent / f".{relative.name}.{uuid.uuid4().hex}.part").as_posix()
    try:
        request = _download_request_for_pin(pin, token)
        try:
            response = _open_download_request(request)
        except urllib.error.HTTPError as exc:
            if pin.access == "huggingface_token" and exc.code in {401, 403}:
                raise _access_required_error(pin) from None
            raise SetupInstallError(
                f"Download failed for {pin.label}: HTTP {exc.code}."
            ) from None
        except Exception as exc:  # noqa: BLE001 - never expose request or credential details.
            raise SetupInstallError(
                f"Download failed for {pin.label}: {type(exc).__name__}."
            ) from None

        digest = hashlib.sha256()
        count = 0
        try:
            with response:
                def write_partial(path: Path) -> None:
                    nonlocal count
                    with path.open("xb") as stream:
                        while True:
                            chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            count += len(chunk)
                            if count > pin.bytes:
                                raise SetupInstallError(
                                    f"Download failed for {pin.label}: received more than {pin.bytes} bytes."
                                )
                            digest.update(chunk)
                            stream.write(chunk)

                root.write_with(temporary_relative, write_partial)
        except SetupInstallError:
            raise
        except Exception as exc:  # noqa: BLE001 - exception text can contain response details.
            raise SetupInstallError(
                f"Download failed for {pin.label}: {type(exc).__name__}."
            ) from None

        temporary_path = root.resolve(temporary_relative)
        if count != pin.bytes or temporary_path.stat().st_size != pin.bytes:
            raise SetupInstallError(
                f"Downloaded file {pin.label} has {count} bytes; expected {pin.bytes}."
            )
        if digest.hexdigest().lower() != pin.sha256.lower():
            raise SetupInstallError(f"Downloaded file {pin.label} failed SHA-256 verification.")
        # Recheck the target under the configured root immediately before replacement.
        final_path = root.resolve(target.relative_path)
        if is_symlink_or_junction(target.root / relative):
            raise SetupInstallError(f"Destination for {pin.label} became a symlink or junction.")
        if target.explicit_user_path and final_path.exists():
            raise SetupInstallError(
                f"Refusing to overwrite existing file at explicit configured path {final_path} for {pin.label}; "
                "move or rename it or update settings to point to a different path."
            )
        root.write_with(
            target.relative_path,
            lambda contained_target: os.replace(temporary_path, contained_target),
        )
        return final_path
    except BaseException as original:
        cleanup_error: Exception | None = None
        try:
            root.resolve(temporary_relative).unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - cleanup failure must be reported.
            cleanup_error = exc

        if cleanup_error is not None:
            cleanup_diagnostic = (
                f"Could not remove partial file {target.root / Path(temporary_relative)} "
                f"({type(cleanup_error).__name__}: {cleanup_error})."
            )
            original.add_note(cleanup_diagnostic)
            if isinstance(original, KeyboardInterrupt):
                click.echo(
                    f"Interrupted while downloading {pin.label}; {cleanup_diagnostic}",
                    err=True,
                )
            elif isinstance(original, SetupInstallError):
                original.args = (f"{original} {cleanup_diagnostic}",)
            else:
                click.echo(f"Install failed for {pin.label}; {cleanup_diagnostic}", err=True)
            raise
        if isinstance(original, SetupInstallError):
            raise
        if isinstance(original, KeyboardInterrupt):
            click.echo(
                f"Interrupted while downloading {pin.label}; the partial file was removed.",
                err=True,
            )
            raise
        if isinstance(original, SystemExit):
            raise
        raise SetupInstallError(
            f"Install failed for {pin.label}: {type(original).__name__}."
        ) from None


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_candidate_files(roots: Sequence[Path], relative_path: str) -> list[Path]:
    filename = Path(relative_path).name
    candidates: list[Path] = []
    seen: set[Path] = set()

    def add(candidate: Path) -> None:
        try:
            if not candidate.is_file():
                return
            resolved = candidate.resolve(strict=False)
        except OSError:
            return
        if resolved not in seen:
            seen.add(resolved)
            candidates.append(candidate)

    for root in roots:
        if not root.is_dir():
            continue
        add(root / relative_path)
        add(root / filename)
        for current, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if name not in _SKIP_DIR_NAMES]
            if filename in files:
                add(Path(current) / filename)
    return candidates


def _matches_pin(path: Path, pin: WeightPinSpec, *, hasher: Callable[[Path], str]) -> bool:
    """Return True only when ``path`` exists, matches byte size (if pinned), and matches SHA-256."""
    try:
        if not path.is_file():
            return False
        if pin.bytes is not None and path.stat().st_size != pin.bytes:
            return False
        return hasher(path).lower() == pin.sha256.lower()
    except OSError:
        return False


def _verify_weights_dir(
    root: Path,
    pins: Sequence[WeightPinSpec],
    *,
    hasher: Callable[[Path], str] = sha256_file,
) -> str | None:
    """Return None when ``root`` contains every pin with matching size and SHA-256, else an error."""
    for pin in pins:
        candidate = root / pin.relative_path
        if not candidate.is_file():
            return f"Pinned weight {pin.relative_path} is missing under {root}."
        if pin.bytes is not None:
            try:
                actual_size = candidate.stat().st_size
            except OSError as exc:
                return f"Cannot stat pinned weight {candidate}: {exc}"
            if actual_size != pin.bytes:
                return (
                    f"Pinned weight {pin.relative_path} has {actual_size} bytes; "
                    f"expected {pin.bytes}."
                )
        try:
            digest = hasher(candidate).lower()
        except OSError as exc:
            return f"Cannot hash pinned weight {candidate}: {exc}"
        if digest != pin.sha256.lower():
            return f"Pinned weight {pin.relative_path} failed SHA-256 verification."
    return None


def find_matching_pin_file(
    roots: Sequence[Path],
    pin: WeightPinSpec,
    *,
    hasher: Callable[[Path], str] = sha256_file,
) -> Path | None:
    """Locate a pinned file across ``roots`` by filename, exact byte size, then SHA-256."""
    for candidate in _iter_candidate_files(roots, pin.relative_path):
        if _matches_pin(candidate, pin, hasher=hasher):
            return candidate
    return None


def find_weights_root_for_pins(
    roots: Sequence[Path],
    pins: Sequence[WeightPinSpec],
    *,
    hasher: Callable[[Path], str] = sha256_file,
) -> Path | None:
    """Return the first root directory that contains every pinned file at its relative path."""
    if not pins:
        return None
    for root in roots:
        if not root.is_dir():
            continue
        if _verify_weights_dir(root, pins, hasher=hasher) is None:
            return root
    return None


@dataclass(frozen=True)
class SetupContext:
    """Shared context for stage detection, validation, and status inspection."""

    settings: Settings
    repo_root: Path = _DEFAULT_REPO_ROOT
    run_probes: bool = True
    hasher: Callable[[Path], str] = sha256_file
    extra_roots: tuple[Path, ...] = ()
    prefer_configured: bool = False

    def model_search_roots(self) -> list[Path]:
        roots: list[Path] = []
        candidates: list[Path] = []
        default_weights = _field_default(ImageModelSettings, "weights_dir")
        default_comfy = _field_default(BinariesSettings, "comfyui_root")
        if self.prefer_configured or self.settings.image_models.weights_dir != default_weights:
            candidates.append(self.settings.image_models.weights_dir)
        if self.prefer_configured or self.settings.binaries.comfyui_root != default_comfy:
            candidates.append(self.settings.binaries.comfyui_root / "ComfyUI" / "models")
        candidates.extend(_WINDOWS_WEIGHTS_FALLBACKS if os.name == "nt" else _POSIX_WEIGHTS_FALLBACKS)
        candidates.extend(self.extra_roots)
        for candidate in candidates:
            if candidate.is_dir() and candidate not in roots:
                roots.append(candidate)
        return roots


@dataclass(frozen=True)
class StageCandidate:
    """Detected candidate configuration for a stage."""

    value: Any
    summary: str


@dataclass(frozen=True)
class StageValidation:
    """Validation outcome for a candidate or user-pointed stage value."""

    ok: bool
    message: str
    normalized: Any = None


@dataclass(frozen=True)
class StageStatus:
    """Read-only status row for one stage."""

    stage: str
    label: str
    optional: bool
    installable: bool
    status: StageStatusCode
    reason: str
    settings_path: str
    settings_paths: tuple[str, ...]
    next_step: str
    source: tuple[str, ...] = ()
    render_device: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": self.stage,
            "label": self.label,
            "optional": self.optional,
            "installable": self.installable,
            "status": self.status,
            "reason": self.reason,
            "settings_path": self.settings_path,
            "settings_paths": list(self.settings_paths),
            "next_step": self.next_step,
            "source": list(self.source),
        }
        if self.render_device is not None:
            payload["render_device"] = self.render_device
        return payload


@dataclass(frozen=True)
class StageSpec:
    """Table entry describing one setup stage."""

    stage_id: str
    label: str
    optional: bool
    has_enabled_flag: bool
    settings_paths: tuple[str, ...]
    sources: tuple[str, ...]
    prompt_hint: str
    detect_fn: Callable[[SetupContext], StageCandidate | None]
    validate_fn: Callable[[SetupContext, Any], StageValidation]
    apply_fn: Callable[[Settings, Any], Settings]
    disable_fn: Callable[[Settings], Settings]
    status_fn: Callable[[Settings, SetupContext], StageStatus]
    installable: bool = False
    unrelocatable_spike_note: str | None = None


def _skipped_stages_list(settings: Settings) -> list[str]:
    return list(settings.setup.skipped_stages)


def _skipped_set(settings: Settings) -> set[str]:
    return set(settings.setup.skipped_stages)


def _with_skipped(settings: Settings, stage_id: str, *, skipped: bool) -> Settings:
    current = list(settings.setup.skipped_stages)
    if skipped:
        if stage_id not in current:
            current.append(stage_id)
    else:
        current = [item for item in current if item != stage_id]
    return settings.model_copy(
        update={"setup": settings.setup.model_copy(update={"skipped_stages": current})}
    )


def _existing_executable_candidates(candidates: Sequence[Path]) -> list[Path]:
    existing: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = doctor.resolve_executable(candidate)
        if resolved is None or resolved in seen:
            continue
        seen.add(resolved)
        existing.append(resolved)
    return existing


def _common_blender_candidates(
    settings: Settings, *, prefer_configured: bool = False
) -> list[Path]:
    candidates: list[Path] = []
    if prefer_configured or settings.binaries.blender_exe != _field_default(BinariesSettings, "blender_exe"):
        candidates.append(settings.binaries.blender_exe)
    for name in ("blender.exe", "blender") if os.name == "nt" else ("blender",):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    if os.name == "nt":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            root = os.environ.get(env_key, "").strip()
            if not root:
                continue
            foundation = Path(root) / "Blender Foundation"
            if foundation.is_dir():
                for child in sorted(foundation.glob("Blender*"), reverse=True):
                    candidates.append(child / "blender.exe")
        candidates.extend(_WINDOWS_BLENDER_FALLBACKS)
    else:
        candidates.extend(_POSIX_BLENDER_FALLBACKS)
    return _existing_executable_candidates(candidates)


def _common_ffmpeg_candidates(
    settings: Settings, *, prefer_configured: bool = False
) -> list[Path]:
    candidates: list[Path] = []
    if prefer_configured or settings.binaries.ffmpeg_exe != _field_default(BinariesSettings, "ffmpeg_exe"):
        candidates.append(settings.binaries.ffmpeg_exe)
    for name in ("ffmpeg.exe", "ffmpeg") if os.name == "nt" else ("ffmpeg",):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    if os.name == "nt":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            root = os.environ.get(env_key, "").strip()
            if root:
                candidates.append(Path(root) / "ffmpeg" / "bin" / "ffmpeg.exe")
        candidates.extend(_WINDOWS_FFMPEG_FALLBACKS)
        candidates.append(Path.home() / "scoop" / "shims" / "ffmpeg.exe")
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe")
    else:
        candidates.extend(_POSIX_FFMPEG_FALLBACKS)
    return _existing_executable_candidates(candidates)


def _common_comfyui_candidates(
    settings: Settings, *, prefer_configured: bool = False
) -> list[Path]:
    candidates: list[Path] = []
    if prefer_configured or settings.binaries.comfyui_root != _field_default(BinariesSettings, "comfyui_root"):
        candidates.append(settings.binaries.comfyui_root)
    if os.name == "nt":
        candidates.append(Path.home() / "ComfyUI_windows_portable")
        candidates.extend(_WINDOWS_COMFYUI_FALLBACKS)
    else:
        candidates.extend([Path.home() / "ComfyUI", Path.home() / "ComfyUI_portable"])
        candidates.extend(_POSIX_COMFYUI_FALLBACKS)
    existing: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        resolved = candidate.resolve(strict=False)
        if resolved not in seen:
            seen.add(resolved)
            existing.append(resolved)
    return existing


def _detect_blender(ctx: SetupContext) -> StageCandidate | None:
    for candidate in _common_blender_candidates(ctx.settings, prefer_configured=ctx.prefer_configured):
        check = doctor.check_blender_binary(candidate, run_probe=ctx.run_probes)
        if check["status"] == "ok":
            resolved = Path(check["path"])
            configured_blender = doctor.resolve_executable(ctx.settings.binaries.blender_exe)
            is_configured_executable = (
                configured_blender is not None and configured_blender == resolved
            )
            configured_selector = (
                ctx.settings.binaries.blender_vulkan_device
                if is_configured_executable else None
            )
            probe: dict[str, Any] | None = None
            if ctx.run_probes:
                probe = doctor.probe_blender_vulkan_adapters(resolved)
            if configured_selector is not None:
                adapters = (probe.get("adapters") or []) if probe is not None else []
                selector_found = any(
                    isinstance(adapter, Mapping)
                    and adapter.get("device_id") == configured_selector
                    for adapter in adapters
                )
                if probe is None or probe.get("status") != "ok" or not selector_found:
                    # A configured selector must be verified against the same
                    # executable before accept-found can bypass validation.
                    continue
                selected_id = configured_selector
                selected = next(
                    adapter for adapter in adapters
                    if isinstance(adapter, Mapping)
                    and adapter.get("device_id") == selected_id
                )
                selected_name = str(selected.get("name") or selected_id)
                summary = f"{resolved} (configured Vulkan GPU: {selected_name} [{selected_id}])"
            else:
                selected_id = None
                selected_name = None
                if probe is not None and probe.get("status") == "ok":
                    adapters = probe.get("adapters") or []
                    probe_selected_id = probe.get("selected_device_id")
                    if (
                        isinstance(probe_selected_id, str)
                        and any(
                            isinstance(adapter, Mapping)
                            and adapter.get("device_id") == probe_selected_id
                            for adapter in adapters
                        )
                    ):
                        selected_id = probe_selected_id
                        selected_name = str(probe.get("selected_name") or selected_id)
                summary = (
                    f"{resolved} (Vulkan GPU: {selected_name} [{selected_id}])"
                    if selected_id is not None
                    else f"{resolved} (Vulkan device unverified; selector will be unset)"
                )
            # Always carry the selector field, including None, so accepting a
            # different Blender executable cannot retain an old device selector.
            return StageCandidate(
                value={
                    "blender_exe": resolved,
                    "blender_vulkan_device": selected_id,
                },
                summary=summary,
            )
    return None


def _validate_blender(ctx: SetupContext, raw: Any) -> StageValidation:
    explicit_vulkan: str | None = None
    if isinstance(raw, Mapping):
        path = Path(str(raw.get("blender_exe", ""))).expanduser()
        raw_vulkan = raw.get("blender_vulkan_device")
        if raw_vulkan is not None:
            explicit_vulkan = str(raw_vulkan)
    else:
        path = Path(str(raw)).expanduser()
    check = doctor.check_blender_binary(path, run_probe=ctx.run_probes)
    if check["status"] != "ok":
        return StageValidation(ok=False, message=check["message"])
    resolved = Path(check["path"])
    if explicit_vulkan is None:
        configured_blender = doctor.resolve_executable(ctx.settings.binaries.blender_exe)
        if (
            configured_blender is not None
            and configured_blender == resolved
            and ctx.settings.binaries.blender_vulkan_device is not None
        ):
            explicit_vulkan = ctx.settings.binaries.blender_vulkan_device
    selected_id = explicit_vulkan
    device_note = ""
    if ctx.run_probes:
        probe = doctor.probe_blender_vulkan_adapters(resolved)
        adapters = probe.get("adapters") or []
        if explicit_vulkan is not None:
            if probe.get("status") != "ok" or not adapters:
                return StageValidation(
                    ok=False,
                    message=(
                        f"Configured Vulkan device {explicit_vulkan!r} could not be verified; "
                        f"probe status={probe.get('status')!r}: {probe.get('message', 'no adapter list')}"
                    ),
                )
            matched = next(
                (item for item in adapters if item.get("device_id") == explicit_vulkan),
                None,
            )
            if matched is None:
                return StageValidation(
                    ok=False,
                    message=(
                        f"Configured Vulkan device {explicit_vulkan!r} was not found among "
                        f"detected Blender Vulkan adapters."
                    ),
                )
            device_note = (
                f" Selected Vulkan device {explicit_vulkan} ({matched['name']})."
                if matched is not None
                else f" Selected Vulkan device {explicit_vulkan}."
            )
        elif isinstance(probe.get("selected_device_id"), str):
            probe_selected_id = probe["selected_device_id"]
            selected = next(
                (
                    adapter for adapter in adapters
                    if isinstance(adapter, Mapping)
                    and adapter.get("device_id") == probe_selected_id
                ),
                None,
            ) if probe.get("status") == "ok" else None
            if selected is not None:
                selected_id = probe_selected_id
                selected_name = probe.get("selected_name") or selected_id
                device_note = f" Selected Vulkan GPU {selected_name} ({selected_id})."
    elif explicit_vulkan is not None:
        return StageValidation(
            ok=False,
            message=(
                f"Configured Vulkan device {explicit_vulkan!r} cannot be selected without "
                "a successful Blender Vulkan probe."
            ),
        )
    normalized: Any = {
        "blender_exe": resolved,
        "blender_vulkan_device": selected_id,
    }
    return StageValidation(
        ok=True,
        message=f"{check['message']}{device_note}",
        normalized=normalized,
    )


def _apply_blender(settings: Settings, value: Any) -> Settings:
    if isinstance(value, Mapping):
        path = Path(value["blender_exe"])
        updates: dict[str, Any] = {"blender_exe": path}
        if "blender_vulkan_device" in value:
            updates["blender_vulkan_device"] = value["blender_vulkan_device"]
    else:
        path = Path(value)
        updates = {"blender_exe": path}
    updated = settings.model_copy(
        update={"binaries": settings.binaries.model_copy(update=updates)}
    )
    return _with_skipped(updated, "blender", skipped=False)


def _status_blender(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["blender"]
    if "blender" in _skipped_set(settings):
        return _stage_status(
            spec, "skipped", "Blender stage was skipped during setup.",
            next_step="Run `shotwright setup` or point binaries.blender_exe at blender.exe.",
        )
    configured = settings.binaries.blender_exe
    blender_check = doctor.check_blender_binary(configured, run_probe=ctx.run_probes)
    if blender_check["status"] == "blocked":
        if doctor.resolve_executable(configured) is None:
            if configured.exists():
                return _stage_status(
                    spec, "misconfigured",
                    f"Configured binaries.blender_exe ({configured}) is not an executable file.",
                    next_step="Point binaries.blender_exe at blender.exe.",
                )
            return _stage_status(
                spec, "missing", f"Blender executable not found at {configured}.",
                next_step="Point binaries.blender_exe at blender.exe or run `shotwright setup`.",
            )
        return _stage_status(
            spec, "misconfigured", blender_check["message"],
            next_step=(
                "Install Blender 5.2.0 and run `shotwright doctor` or "
                "`shotwright setup --stage blender` to verify."
            ),
        )
    resolved = blender_check["path"]
    render_device = doctor.check_blender_render_device(settings, run_probe=ctx.run_probes)
    if render_device["status"] == "blocked":
        reason = f"Blender executable found at {resolved}. {render_device['message']}"
        return StageStatus(
            stage=spec.stage_id,
            label=spec.label,
            optional=spec.optional,
            installable=spec.installable,
            status="misconfigured",
            reason=reason,
            settings_path=spec.settings_paths[0],
            settings_paths=spec.settings_paths,
            next_step=(
                "Run `shotwright setup --stage blender` or set "
                "binaries.blender_vulkan_device to the discrete GPU selector."
            ),
            source=spec.sources,
            render_device=render_device,
        )
    if blender_check["status"] == "unverified":
        reason = (
            f"Blender executable is present at {resolved}, but its version has not been "
            f"verified against 5.2.0. {render_device['message']}"
        )
        return StageStatus(
            stage=spec.stage_id,
            label=spec.label,
            optional=spec.optional,
            installable=spec.installable,
            status="unverified",
            reason=reason,
            settings_path=spec.settings_paths[0],
            settings_paths=spec.settings_paths,
            next_step=(
                "Run `shotwright doctor` or `shotwright setup --stage blender` "
                "to verify Blender 5.2.0."
            ),
            source=spec.sources,
            render_device=render_device,
        )
    if render_device["status"] == "warning":
        resolved_device = render_device.get("render_device")
        resolved_tier = render_device.get("render_device_tier")
        resolved_discrete = (
            isinstance(resolved_device, str)
            and bool(resolved_device)
            and resolved_tier == "discrete"
        )
        return StageStatus(
            stage=spec.stage_id,
            label=spec.label,
            optional=spec.optional,
            installable=spec.installable,
            status="ready" if resolved_discrete else "unverified",
            reason=f"Blender executable found at {resolved}. {render_device['message']}",
            settings_path=spec.settings_paths[0],
            settings_paths=spec.settings_paths,
            next_step="Run `shotwright setup --stage blender` to detect and pin binaries.blender_vulkan_device.",
            source=spec.sources,
            render_device=render_device,
        )
    reason = f"Blender executable found at {resolved}. {render_device['message']}"
    return StageStatus(
        stage=spec.stage_id,
        label=spec.label,
        optional=spec.optional,
        installable=spec.installable,
        status="ready",
        reason=reason,
        settings_path=spec.settings_paths[0],
        settings_paths=spec.settings_paths,
        next_step="None.",
        source=spec.sources,
        render_device=render_device,
    )


def _location_sandbox_readiness(settings: Settings) -> tuple[bool, str, str]:
    """Read-only capability and ACL check. Never creates a profile or edits an ACL."""
    if os.name != "nt":
        return (
            False,
            "Windows AppContainer sandbox unavailable on this platform.",
            "Run build_location on Windows with AppContainer support.",
        )
    try:
        import ctypes

        userenv = ctypes.WinDLL("userenv", use_last_error=True)
        required = (
            "CreateAppContainerProfile",
            "DeriveAppContainerSidFromAppContainerName",
            "DeleteAppContainerProfile",
        )
        missing = [name for name in required if not hasattr(userenv, name)]
    except (AttributeError, OSError) as exc:
        return (
            False,
            f"Windows AppContainer APIs are unavailable: {type(exc).__name__}: {exc}",
            "Use a supported Windows installation with AppContainer APIs.",
        )
    if missing:
        return (
            False,
            f"Windows AppContainer APIs are unavailable: {', '.join(missing)}.",
            "Use a supported Windows installation with AppContainer APIs.",
        )

    blender_exe = doctor.resolve_executable(settings.binaries.blender_exe)
    if blender_exe is None:
        return (
            False,
            f"Blender executable not found at {settings.binaries.blender_exe}.",
            "Configure binaries.blender_exe and run setup_status again.",
        )
    blender_dir = blender_exe.parent
    try:
        checked = subprocess.run(
            ["icacls", str(blender_dir)],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (
            False,
            f"Could not inspect AppContainer read access on Blender directory {blender_dir}: {exc}",
            f'Check the ACL for "{blender_dir}" and allow ALL APPLICATION PACKAGES read and execute.',
        )
    if checked.returncode != 0:
        detail = (checked.stderr or checked.stdout).strip()
        return (
            False,
            f"Could not inspect AppContainer read access on Blender directory {blender_dir}: {detail}",
            f'Check the ACL for "{blender_dir}" and allow ALL APPLICATION PACKAGES read and execute.',
        )
    has_appcontainer_read = re.search(
        r"(?:S-1-15-2-1|ALL APPLICATION PACKAGES):[^\r\n]*\(RX\)",
        checked.stdout,
        re.IGNORECASE,
    )
    if has_appcontainer_read is None:
        command = f'icacls "{blender_dir}" /grant *S-1-15-2-1:(OI)(CI)(RX)'
        return (
            False,
            f"Blender directory {blender_dir} is not readable by AppContainers.",
            f"Run once from an elevated terminal: {command}",
        )
    return (
        True,
        f"Windows AppContainer APIs are available and ALL APPLICATION PACKAGES can read and execute {blender_dir}.",
        "None.",
    )


def _detect_location_sandbox(ctx: SetupContext) -> StageCandidate | None:
    ready, reason, _next_step = _location_sandbox_readiness(ctx.settings)
    return StageCandidate(value=True, summary=reason) if ready else None


def _validate_location_sandbox(ctx: SetupContext, raw: Any) -> StageValidation:
    if raw is not True:
        return StageValidation(ok=False, message="Location sandbox readiness must be true.")
    ready, reason, _next_step = _location_sandbox_readiness(ctx.settings)
    return StageValidation(ok=ready, message=reason, normalized=True if ready else None)


def _apply_location_sandbox(settings: Settings, _value: Any) -> Settings:
    return _with_skipped(settings, "location_sandbox", skipped=False)


def _status_location_sandbox(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["location_sandbox"]
    if "location_sandbox" in _skipped_set(settings):
        return _stage_status(
            spec, "skipped", "Location sandbox was skipped during setup.",
            next_step="Run setup to re-enable the Location sandbox stage.",
        )
    ready, reason, next_step = _location_sandbox_readiness(settings)
    return _stage_status(
        spec, "ready" if ready else ("missing" if os.name != "nt" else "misconfigured"),
        reason, next_step=next_step,
    )


def _detect_ffmpeg(ctx: SetupContext) -> StageCandidate | None:
    for candidate in _common_ffmpeg_candidates(ctx.settings, prefer_configured=ctx.prefer_configured):
        checks = doctor.check_ffmpeg_binary(candidate, run_probe=ctx.run_probes)
        if all(row["status"] == "ok" for row in checks):
            resolved = Path(checks[0]["path"])
            return StageCandidate(value=resolved, summary=str(resolved))
    return None


def _validate_ffmpeg(ctx: SetupContext, raw: Any) -> StageValidation:
    path = Path(str(raw)).expanduser()
    checks = doctor.check_ffmpeg_binary(path, run_probe=ctx.run_probes)
    if all(row["status"] == "ok" for row in checks):
        return StageValidation(ok=True, message=checks[0]["message"], normalized=Path(checks[0]["path"]))
    messages = "; ".join(row["message"] for row in checks if row["status"] != "ok")
    return StageValidation(ok=False, message=messages)


def _apply_ffmpeg(settings: Settings, value: Any) -> Settings:
    path = Path(value)
    updated = settings.model_copy(
        update={"binaries": settings.binaries.model_copy(update={"ffmpeg_exe": path})}
    )
    return _with_skipped(updated, "ffmpeg", skipped=False)


def _status_ffmpeg(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["ffmpeg"]
    if "ffmpeg" in _skipped_set(settings):
        return _stage_status(
            spec, "skipped", "FFmpeg/FFprobe stage was skipped during setup.",
            next_step="Run `shotwright setup` or point binaries.ffmpeg_exe at ffmpeg.",
        )
    ffmpeg_check = doctor.check_binary(
        "ffmpeg", settings.binaries.ffmpeg_exe, "-version", "8.1.1", run_probe=ctx.run_probes,
    )
    if ffmpeg_check["status"] == "blocked":
        if doctor.resolve_executable(settings.binaries.ffmpeg_exe) is None:
            if settings.binaries.ffmpeg_exe.exists():
                return _stage_status(
                    spec, "misconfigured",
                    f"Configured binaries.ffmpeg_exe ({settings.binaries.ffmpeg_exe}) is not an executable file.",
                    next_step="Point binaries.ffmpeg_exe at ffmpeg.",
                )
            return _stage_status(
                spec, "missing", f"FFmpeg executable not found at {settings.binaries.ffmpeg_exe}.",
                next_step="Install FFmpeg 8.1.1 and point binaries.ffmpeg_exe at it.",
            )
        return _stage_status(
            spec, "misconfigured", ffmpeg_check["message"],
            next_step=(
                "Install FFmpeg 8.1.1 and run `shotwright doctor` or "
                "`shotwright setup --stage ffmpeg` to verify."
            ),
        )
    ffprobe_path = doctor.resolve_ffprobe_path(settings.binaries.ffmpeg_exe)
    ffprobe_check = doctor.check_binary(
        "ffprobe", ffprobe_path, "-version", "8.1.1", run_probe=ctx.run_probes,
    )
    if ffprobe_check["status"] == "blocked":
        if doctor.resolve_executable(ffprobe_path) is None:
            return _stage_status(
                spec, "misconfigured", f"Found FFmpeg at {ffmpeg_check['path']}, but ffprobe is missing.",
                next_step="Ensure ffprobe sits beside binaries.ffmpeg_exe or on PATH.",
            )
        return _stage_status(
            spec, "misconfigured", ffprobe_check["message"],
            next_step=(
                "Install FFprobe 8.1.1 beside binaries.ffmpeg_exe and run `shotwright doctor` "
                "or `shotwright setup --stage ffmpeg` to verify."
            ),
        )
    if ffmpeg_check["status"] == "unverified" or ffprobe_check["status"] == "unverified":
        return _stage_status(
            spec,
            "unverified",
            f"FFmpeg ({ffmpeg_check['path']}) and FFprobe ({ffprobe_check['path']}) are present, "
            "but version verification has not run against 8.1.1.",
            next_step=(
                "Run `shotwright doctor` or `shotwright setup --stage ffmpeg` "
                "to verify FFmpeg/FFprobe 8.1.1."
            ),
        )
    return _stage_status(
        spec, "ready", f"FFmpeg ({ffmpeg_check['path']}) and FFprobe ({ffprobe_check['path']}) found.",
        next_step="None.",
    )


def _image_pin_specs(settings: Settings) -> list[WeightPinSpec]:
    profile = PROFILES[settings.image_models.default_profile]
    return [
        WeightPinSpec(
            label=f"{pin.category}/{pin.file_name}",
            relative_path=f"{pin.category}/{pin.file_name}",
            sha256=pin.sha256,
            bytes=pin.bytes,
            source=pin.source,
            license_id=pin.license_id,
            access=pin.access,
        )
        for pin in profile.pins
    ]


def _detect_comfyui(ctx: SetupContext) -> StageCandidate | None:
    comfy_root: Path | None = None
    for candidate in _common_comfyui_candidates(ctx.settings, prefer_configured=ctx.prefer_configured):
        if doctor.check_comfyui_install(candidate)["status"] == "ok":
            comfy_root = candidate.resolve(strict=False)
            break
    if comfy_root is None:
        return None
    search_roots = ctx.model_search_roots()
    comfy_models = comfy_root / "ComfyUI" / "models"
    if comfy_models not in search_roots:
        search_roots.append(comfy_models)
    pins = _image_pin_specs(ctx.settings)
    weights_dir = find_weights_root_for_pins(search_roots, pins, hasher=ctx.hasher)
    if weights_dir is None:
        return None
    return StageCandidate(
        value={"comfyui_root": comfy_root, "weights_dir": weights_dir.resolve(strict=False)},
        summary=f"comfyui={comfy_root}, weights={weights_dir}",
    )


def _validate_comfyui(ctx: SetupContext, raw: Any) -> StageValidation:
    if isinstance(raw, Mapping):
        comfy_raw = raw.get("comfyui_root")
        weights_raw = raw.get("weights_dir")
    else:
        comfy_raw = raw
        weights_raw = None
    if not comfy_raw:
        return StageValidation(ok=False, message="comfyui_root is required")
    comfy_root = Path(str(comfy_raw)).expanduser().resolve(strict=False)
    install_check = doctor.check_comfyui_install(comfy_root)
    if install_check["status"] != "ok":
        return StageValidation(ok=False, message=install_check["message"])

    pins = _image_pin_specs(ctx.settings)
    if weights_raw is None:
        candidate_weights = [
            comfy_root / "ComfyUI" / "models",
            *ctx.model_search_roots(),
        ]
        found_weights = find_weights_root_for_pins(candidate_weights, pins, hasher=ctx.hasher)
        if found_weights is None:
            return StageValidation(
                ok=False,
                message=(
                    f"ComfyUI root {comfy_root} is valid, but pinned image weights for "
                    f"{ctx.settings.image_models.default_profile} were not found or failed verification."
                ),
            )
        weights_dir = found_weights.resolve(strict=False)
    else:
        weights_dir = Path(str(weights_raw)).expanduser().resolve(strict=False)
        if not weights_dir.is_dir():
            return StageValidation(ok=False, message=f"weights_dir {weights_dir} is not a directory")
        weight_issue = _verify_weights_dir(weights_dir, pins, hasher=ctx.hasher)
        if weight_issue is not None:
            return StageValidation(ok=False, message=weight_issue)

    return StageValidation(
        ok=True,
        message=f"ComfyUI at {comfy_root} and weights at {weights_dir} are ready.",
        normalized={"comfyui_root": comfy_root, "weights_dir": weights_dir},
    )


def _apply_comfyui(settings: Settings, value: Any) -> Settings:
    comfy_root = Path(value["comfyui_root"])
    weights_dir = Path(value["weights_dir"])
    updated = settings.model_copy(update={
        "binaries": settings.binaries.model_copy(update={"comfyui_root": comfy_root}),
        "image_models": settings.image_models.model_copy(update={"weights_dir": weights_dir}),
    })
    return _with_skipped(updated, "comfyui", skipped=False)


def _status_comfyui(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["comfyui"]
    if "comfyui" in _skipped_set(settings):
        return _stage_status(
            spec, "skipped", "ComfyUI + image weights stage was skipped during setup.",
            next_step="Run `shotwright setup` and choose `install` for image weights, or configure binaries.comfyui_root.",
        )
    install = doctor.check_comfyui_install(settings.binaries.comfyui_root)
    weights = doctor.check_pinned_image_weights(settings)
    if install["status"] == "ok" and weights["status"] == "ok":
        return _stage_status(
            spec, "ready",
            f"ComfyUI ({settings.binaries.comfyui_root}) and image weights ({settings.image_models.weights_dir}) exist.",
            next_step="None.",
        )
    if install["status"] != "ok":
        weights_note = (
            " Pinned image weights are also missing; `shotwright setup` can install them."
            if weights["status"] != "ok"
            else " Pinned image weights are present."
        )
        if not settings.binaries.comfyui_root.exists():
            return _stage_status(
                spec, "missing",
                f"ComfyUI portable runtime is missing at {settings.binaries.comfyui_root}.{weights_note}",
                next_step=(
                    "Install ComfyUI 0.44.0 with embedded Python under binaries.comfyui_root."
                    + (" Run `shotwright setup` and choose `install` for the missing pinned image weights." if weights["status"] != "ok" else "")
                ),
            )
        return _stage_status(
            spec, "misconfigured", f"ComfyUI runtime is incomplete: {install['message']}.{weights_note}",
            next_step=(
                "Repair binaries.comfyui_root so it contains python_embeded/python.exe."
                + (" Run `shotwright setup` and choose `install` for the missing pinned image weights." if weights["status"] != "ok" else "")
            ),
        )
    return _stage_status(
        spec, "misconfigured", weights["message"],
        next_step=(
            "Pinned image weights are missing or incomplete; run `shotwright setup` and choose `install`, "
            "or correct image_models.weights_dir in settings.toml."
        ),
    )


_TRELLIS_REFERENCE_VRAM = {"clutter": 3.0, "standard": 5.0, "hero": 7.0}
_TRELLIS_REFERENCE_RAM = {"clutter": 6.0, "standard": 8.0, "hero": 11.0}
_TRELLIS_REFERENCE_DISK = {"clutter": 2.0, "standard": 2.0, "hero": 2.0}
_MATFUSE_REFERENCE_RESERVATIONS: dict[str, Any] = {
    "required_vram_gb": 3.0,
    "required_ram_gb": 4.0,
    "required_disk_gb": 0.1,
}
_REFERENCE_RESERVATIONS: dict[str, dict[str, Any]] = {
    "trellis": {
        "required_vram_gb": dict(_TRELLIS_REFERENCE_VRAM),
        "required_ram_gb": dict(_TRELLIS_REFERENCE_RAM),
        "required_disk_gb": dict(_TRELLIS_REFERENCE_DISK),
    },
    "matfuse": dict(_MATFUSE_REFERENCE_RESERVATIONS),
}


def _trellis_settings_with(
    settings: Settings,
    payload: Mapping[str, Any],
    *,
    for_probe: bool = False,
) -> Settings:
    t = settings.trellis
    comfy_root = Path(payload["comfyui_root"]).expanduser().resolve(strict=False)
    python_raw = payload.get("python_exe")
    python_exe = (
        Path(str(python_raw)).expanduser().resolve(strict=False)
        if python_raw else comfy_root / "python_embeded" / "python.exe"
    )
    rembg_raw = payload.get("rembg_model_path")
    rembg_path = (
        Path(str(rembg_raw)).expanduser().resolve(strict=False)
        if rembg_raw else t.rembg_model_path
    )
    vram = payload["required_vram_gb"] if payload.get("required_vram_gb") is not None else t.required_vram_gb
    ram = payload["required_ram_gb"] if payload.get("required_ram_gb") is not None else t.required_ram_gb
    disk = payload["required_disk_gb"] if payload.get("required_disk_gb") is not None else t.required_disk_gb
    if for_probe:
        vram = vram or dict(_TRELLIS_REFERENCE_VRAM)
        ram = ram or dict(_TRELLIS_REFERENCE_RAM)
        disk = disk or dict(_TRELLIS_REFERENCE_DISK)
        enabled = True
    else:
        enabled = all(item is not None for item in (vram, ram, disk))
    updated_trellis = t.model_copy(update={
        "enabled": enabled,
        "comfyui_root": comfy_root,
        "python_exe": python_exe,
        "rembg_model_path": rembg_path,
        "required_vram_gb": vram,
        "required_ram_gb": ram,
        "required_disk_gb": disk,
    })
    validated = TrellisSettings.model_validate(updated_trellis.model_dump(mode="python"))
    return settings.model_copy(update={"trellis": validated})


def _trellis_bria_pin() -> WeightPinSpec:
    return WeightPinSpec(
        label="TRELLIS BRIA ONNX",
        relative_path=TRELLIS_BRIA_PIN.path,
        sha256=TRELLIS_BRIA_PIN.sha256,
        bytes=TRELLIS_BRIA_PIN.bytes,
        source=TRELLIS_BRIA_PIN.source,
        license_id=TRELLIS_BRIA_PIN.license_id,
        access=TRELLIS_BRIA_PIN.access,
    )


def _trellis_model_pins() -> list[WeightPinSpec]:
    pin_groups = (
        ("TRELLIS GGUF", TRELLIS_GGUF_PINS),
        ("TRELLIS safetensor", TRELLIS_SAFETENSOR_PINS),
        ("TRELLIS config", TRELLIS_CONFIG_PINS),
    )
    pins = [
        WeightPinSpec(
            label=f"{label} {relative}",
            relative_path=relative,
            sha256=pin.sha256,
            bytes=pin.bytes,
            source=pin.source,
            license_id=pin.license_id,
            access=pin.access,
        )
        for label, group in pin_groups
        for relative, pin in group.items()
    ]
    pins.append(
        WeightPinSpec(
            label="TRELLIS DINOv3",
            relative_path=TRELLIS_DINO_PIN.path,
            sha256=TRELLIS_DINO_PIN.sha256,
            bytes=TRELLIS_DINO_PIN.bytes,
            source=TRELLIS_DINO_PIN.source,
            license_id=TRELLIS_DINO_PIN.license_id,
            access=TRELLIS_DINO_PIN.access,
        )
    )
    return pins


def _verify_trellis_pins(probe: Settings, *, hasher: Callable[[Path], str]) -> str | None:
    assert probe.trellis.comfyui_root is not None
    assert probe.trellis.rembg_model_path is not None
    models_dir = probe.trellis.comfyui_root / "ComfyUI" / "models" / "Trellis2"
    issue = _verify_weights_dir(models_dir, _trellis_model_pins(), hasher=hasher)
    if issue is not None:
        return issue
    bria_pin = _trellis_bria_pin()
    if not _matches_pin(probe.trellis.rembg_model_path, bria_pin, hasher=hasher):
        return f"TRELLIS BRIA ONNX failed size/SHA-256 verification: {probe.trellis.rembg_model_path}"
    return None


def _detect_trellis(ctx: SetupContext) -> StageCandidate | None:
    t = ctx.settings.trellis
    if t.comfyui_root is None:
        return None
    bria_pin = _trellis_bria_pin()
    rembg = t.rembg_model_path if (t.rembg_model_path and _matches_pin(t.rembg_model_path, bria_pin, hasher=ctx.hasher)) else None
    if rembg is None:
        rembg = find_matching_pin_file(
            ctx.model_search_roots(),
            bria_pin,
            hasher=ctx.hasher,
        )
    payload = {
        "comfyui_root": t.comfyui_root,
        "python_exe": t.python_exe or (t.comfyui_root / "python_embeded" / "python.exe"),
        "rembg_model_path": rembg,
    }
    if rembg is None:
        return None
    probe = _trellis_settings_with(ctx.settings, payload, for_probe=True)
    check = doctor.check_trellis(probe, run_probe=ctx.run_probes)
    if check["status"] == "ready" and _verify_trellis_pins(probe, hasher=ctx.hasher) is None:
        return StageCandidate(value=payload, summary=str(t.comfyui_root))
    return None


def _validate_trellis(ctx: SetupContext, raw: Any) -> StageValidation:
    if isinstance(raw, Mapping):
        payload = dict(raw)
    else:
        payload = {"comfyui_root": str(raw)}
    if not payload.get("comfyui_root"):
        return StageValidation(ok=False, message="trellis.comfyui_root is required")
    if payload.get("rembg_model_path") is None:
        found_bria = find_matching_pin_file(
            [Path(str(payload["comfyui_root"])) / "ComfyUI" / "models", *ctx.model_search_roots()],
            _trellis_bria_pin(),
            hasher=ctx.hasher,
        )
        if found_bria is not None:
            payload["rembg_model_path"] = found_bria
    try:
        _trellis_settings_with(ctx.settings, payload, for_probe=False)
        probe = _trellis_settings_with(ctx.settings, payload, for_probe=True)
    except Exception as exc:  # noqa: BLE001
        return StageValidation(ok=False, message=str(exc))
    check = doctor.check_trellis(probe, run_probe=ctx.run_probes)
    if check["status"] != "ready":
        missing = "; ".join(check.get("missing") or [check["message"]])
        return StageValidation(ok=False, message=missing)
    pin_issue = _verify_trellis_pins(probe, hasher=ctx.hasher)
    if pin_issue is not None:
        return StageValidation(ok=False, message=pin_issue)
    normalized: dict[str, Any] = {
        "comfyui_root": probe.trellis.comfyui_root,
        "python_exe": probe.trellis.python_exe,
        "rembg_model_path": probe.trellis.rembg_model_path,
    }
    if isinstance(raw, Mapping):
        for key in ("required_vram_gb", "required_ram_gb", "required_disk_gb"):
            if raw.get(key) is not None:
                normalized[key] = raw[key]
    return StageValidation(ok=True, message=check["message"], normalized=normalized)


def _apply_trellis(settings: Settings, value: Any) -> Settings:
    return _trellis_settings_with(settings, value, for_probe=False)


def _disable_trellis(settings: Settings) -> Settings:
    return settings.model_copy(update={"trellis": settings.trellis.model_copy(update={"enabled": False})})


def _trellis_runtime_issues(settings: Settings) -> list[str]:
    policy = settings.trellis
    root = policy.comfyui_root
    issues: list[str] = []
    if root is None:
        issues.append("trellis.comfyui_root is not configured")
        return issues
    comfyui = root / "ComfyUI"
    if not comfyui.is_dir():
        issues.append(f"TRELLIS ComfyUI runtime is missing at {comfyui}")
    elif not (comfyui / "main.py").is_file():
        issues.append(f"TRELLIS ComfyUI runtime is incomplete at {comfyui} (main.py is missing)")
    for name in TRELLIS_CUSTOM_NODE_NAMES:
        if not (comfyui / "custom_nodes" / name).is_dir():
            issues.append(f"TRELLIS runtime custom node {name} is missing")
    python_exe = policy.python_exe or (root / "python_embeded" / "python.exe")
    if not python_exe.is_file():
        issues.append(f"TRELLIS Python runtime is missing at {python_exe}")
    return issues


def _pinned_presence_issues(root: Path, pins: Sequence[WeightPinSpec]) -> list[str]:
    issues: list[str] = []
    for pin in pins:
        path = root / pin.relative_path
        if not path.is_file():
            issues.append(f"missing pinned file {pin.relative_path}")
            continue
        if pin.bytes is not None:
            try:
                observed = path.stat().st_size
            except OSError:
                issues.append(f"cannot stat pinned file {pin.relative_path}")
                continue
            if observed != pin.bytes:
                issues.append(f"pinned file {pin.relative_path} has {observed} bytes; expected {pin.bytes}")
    return issues


def _status_trellis(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["trellis"]
    t = settings.trellis
    paths_set = any(item is not None for item in (t.comfyui_root, t.python_exe, t.rembg_model_path))
    runtime_issues = _trellis_runtime_issues(settings) if paths_set or t.enabled else []
    reservations_missing = any(item is None for item in (
        t.required_vram_gb, t.required_ram_gb, t.required_disk_gb,
    ))
    if not t.enabled:
        if paths_set:
            reasons = ["TRELLIS.2 paths/weights are configured, but trellis.enabled is false or reservations are unset."]
            if runtime_issues:
                reasons.append("TRELLIS runtime is missing or incomplete: " + "; ".join(runtime_issues))
            steps = []
            if runtime_issues:
                steps.append("Install or repair the TRELLIS ComfyUI runtime, custom nodes, and Python environment")
            if reservations_missing:
                steps.append("set required_vram_gb, required_ram_gb, required_disk_gb, and enabled = true")
            elif not runtime_issues:
                steps.append("set trellis.enabled = true")
            return _stage_status(spec, "misconfigured", " ".join(reasons), next_step="; then ".join(steps) + ".")
        return _stage_status(
            spec, "skipped", "TRELLIS.2 is disabled (optional stage).",
            next_step="Run `shotwright setup` and choose `install` for pinned TRELLIS weights, then configure its runtime and reservations.",
        )

    check = doctor.check_trellis(settings, run_probe=False)
    root = t.comfyui_root or settings.binaries.comfyui_root
    models_root = root / "ComfyUI" / "models" / "Trellis2"
    weight_issues = _pinned_presence_issues(models_root, _trellis_model_pins())
    bria_pin = _trellis_bria_pin()
    if t.rembg_model_path is None or not t.rembg_model_path.is_file():
        weight_issues.append("TRELLIS BRIA RMBG is missing")
    elif bria_pin.bytes is not None:
        try:
            bria_size = t.rembg_model_path.stat().st_size
        except OSError:
            weight_issues.append("TRELLIS BRIA RMBG cannot be inspected")
        else:
            if bria_size != bria_pin.bytes:
                weight_issues.append("TRELLIS BRIA RMBG has an unexpected size")
    if check["status"] == "ready" and not runtime_issues and not weight_issues:
        return _stage_status(spec, "ready", check["message"], next_step="None.")
    details = list(check.get("missing") or [])
    if runtime_issues:
        details = ["TRELLIS runtime is missing or incomplete: " + "; ".join(runtime_issues), *details]
    if weight_issues:
        details = ["Pinned TRELLIS weights are incomplete: " + "; ".join(weight_issues), *details]
    next_steps = []
    if runtime_issues:
        next_steps.append("Install or repair the TRELLIS ComfyUI runtime, custom nodes, and Python environment")
    if weight_issues:
        next_steps.append("run `shotwright setup` and choose `install` for the pinned weights")
    if not next_steps:
        next_steps.append("Fix the TRELLIS paths and node lock configuration")
    return _stage_status(
        spec, "misconfigured", "; ".join(details or [check["message"]]),
        next_step="; then ".join(next_steps) + ".",
    )


def _matfuse_settings_with(
    settings: Settings,
    payload: Mapping[str, Any],
    *,
    for_probe: bool = False,
) -> Settings:
    m = settings.matfuse
    model_dir = Path(payload["model_dir"]).expanduser().resolve(strict=False)
    clip_raw = payload.get("clip_dir") or m.clip_dir
    python_raw = payload.get("python_exe") or m.python_exe
    vram = payload["required_vram_gb"] if payload.get("required_vram_gb") is not None else m.required_vram_gb
    ram = payload["required_ram_gb"] if payload.get("required_ram_gb") is not None else m.required_ram_gb
    disk = payload["required_disk_gb"] if payload.get("required_disk_gb") is not None else m.required_disk_gb
    if for_probe:
        vram = vram if vram is not None else _MATFUSE_REFERENCE_RESERVATIONS["required_vram_gb"]
        ram = ram if ram is not None else _MATFUSE_REFERENCE_RESERVATIONS["required_ram_gb"]
        disk = disk if disk is not None else _MATFUSE_REFERENCE_RESERVATIONS["required_disk_gb"]
        enabled = True
    else:
        enabled = all(item is not None for item in (vram, ram, disk)) and all(
            item is not None for item in (python_raw, model_dir, clip_raw)
        )
    updated = m.model_copy(update={
        "enabled": enabled,
        "model_dir": model_dir,
        "clip_dir": Path(str(clip_raw)).expanduser().resolve(strict=False) if clip_raw else None,
        "python_exe": Path(str(python_raw)).expanduser().resolve(strict=False) if python_raw else None,
        "required_vram_gb": vram,
        "required_ram_gb": ram,
        "required_disk_gb": disk,
    })
    validated = MatfuseSettings.model_validate(updated.model_dump(mode="python"))
    return settings.model_copy(update={"matfuse": validated})


def _matfuse_model_pins() -> list[WeightPinSpec]:
    return [
        WeightPinSpec(label=rel, relative_path=rel, sha256=pin.sha256, bytes=pin.bytes, source=pin.source, license_id=pin.license_id, access=pin.access)
        for rel, pin in MATFUSE_PINS.items()
    ]


def _matfuse_clip_pins() -> list[WeightPinSpec]:
    return [
        WeightPinSpec(label=rel, relative_path=rel, sha256=pin.sha256, bytes=pin.bytes, source=pin.source, license_id=pin.license_id, access=pin.access)
        for rel, pin in MATFUSE_CLIP_PINS.items()
    ]


def _file_target(pin: WeightPinSpec, root: Path, relative_path: str | None = None) -> InstallTarget:
    relative = relative_path or pin.relative_path
    return InstallTarget(pin=pin, root=root, relative_path=relative)


def _explicit_file_target(pin: WeightPinSpec, path: Path) -> InstallTarget:
    return InstallTarget(pin=pin, root=path.parent, relative_path=path.name, explicit_user_path=True)


def _install_targets_for_stage(settings: Settings, stage_id: str) -> tuple[InstallTarget, ...]:
    if stage_id == "comfyui":
        root = settings.image_models.weights_dir
        return tuple(_file_target(pin, root) for pin in _image_pin_specs(settings))
    if stage_id == "stable_audio":
        checkpoint_pin, encoder_pin = _stable_audio_pins()
        checkpoint = settings.stable_audio.checkpoint_path
        encoder = settings.stable_audio.text_encoder_path
        return (
            _explicit_file_target(checkpoint_pin, checkpoint)
            if checkpoint is not None
            else _file_target(checkpoint_pin, settings.image_models.weights_dir),
            _explicit_file_target(encoder_pin, encoder)
            if encoder is not None
            else _file_target(encoder_pin, settings.image_models.weights_dir),
        )
    if stage_id == "trellis":
        comfyui_root = settings.trellis.comfyui_root or settings.binaries.comfyui_root
        models_root = comfyui_root / "ComfyUI" / "models" / "Trellis2"
        model_targets = tuple(_file_target(pin, models_root) for pin in _trellis_model_pins())
        bria_pin = _trellis_bria_pin()
        bria_path = settings.trellis.rembg_model_path
        bria_target = (
            _explicit_file_target(bria_pin, bria_path)
            if bria_path is not None
            else _file_target(bria_pin, models_root)
        )
        return (*model_targets, bria_target)
    if stage_id == "matfuse":
        model_root = settings.matfuse.model_dir or (settings.image_models.weights_dir / "matfuse")
        clip_root = settings.matfuse.clip_dir or (settings.image_models.weights_dir / "clip-ViT-B-16")
        return (
            *(_file_target(pin, model_root) for pin in _matfuse_model_pins()),
            *(_file_target(pin, clip_root) for pin in _matfuse_clip_pins()),
        )
    raise SetupInstallError(f"Stage {stage_id} does not install pinned weights.")


def _plan_stage_install(
    settings: Settings,
    stage_id: str,
    *,
    hasher: Callable[[Path], str],
) -> tuple[tuple[InstallTarget, ...], dict[InstallTarget, Path], tuple[InstallDiskSpace, ...]]:
    targets = _install_targets_for_stage(settings, stage_id)
    if not targets:
        raise SetupInstallError(f"Stage {stage_id} has no pinned files to install.")
    _resolved_install_destinations(targets)
    reusable: dict[InstallTarget, Path] = {}
    for target in targets:
        if target.pin.bytes is None:
            raise SetupInstallError(
                f"Pinned file {target.pin.label} has no recorded exact byte size; refusing to install it."
            )
        _license_terms(target.pin)
        existing = _verified_target_path(target, hasher=hasher)
        if existing is not None:
            reusable[target] = existing
        elif target.explicit_user_path:
            present = _target_path_if_present(target)
            if present is not None:
                raise SetupInstallError(
                    f"Refusing to overwrite existing file at explicit configured path {present} "
                    f"for {target.pin.label}; move or rename it or update settings to point to a different path."
                )
    spaces = _preflight_install_space(targets, set(reusable))
    return targets, reusable, spaces


def _verify_complete_install(
    targets: Sequence[InstallTarget],
    paths: Mapping[InstallTarget, Path],
    *,
    hasher: Callable[[Path], str],
) -> None:
    """Recheck every installed stage pin before settings record the paths."""
    for target in targets:
        path = paths.get(target)
        if path is None or not path.is_file():
            raise SetupInstallError(
                f"Installed file {target.pin.label} is missing before settings can be recorded."
            )
        if target.pin.bytes is None:
            raise SetupInstallError(
                f"Pinned file {target.pin.label} has no recorded exact byte size; refusing to record it."
            )
        try:
            observed_size = path.stat().st_size
            observed_sha = hasher(path).lower()
        except OSError:
            raise SetupInstallError(
                f"Cannot verify installed file {target.pin.label} before settings can be recorded."
            ) from None
        if observed_size != target.pin.bytes:
            raise SetupInstallError(
                f"Installed file {target.pin.label} has {observed_size} bytes; expected {target.pin.bytes}."
            )
        if observed_sha != target.pin.sha256.lower():
            raise SetupInstallError(
                f"Installed file {target.pin.label} failed SHA-256 verification before settings can be recorded."
            )


def _format_bytes(value: int) -> str:
    return f"{value:,} bytes"


def _install_stage_summary(
    stage_id: str,
    targets: Sequence[InstallTarget],
    reusable: Mapping[InstallTarget, Path],
    spaces: Sequence[InstallDiskSpace],
) -> str:
    lines = [f"Pinned files for {stage_id}:"]
    all_bytes = 0
    download_bytes = 0
    for target in targets:
        pin = target.pin
        if pin.bytes is None:
            raise SetupInstallError(f"Pinned file {pin.label} has no recorded exact byte size.")
        terms = _license_terms(pin)
        all_bytes += pin.bytes
        state = "reused (verified)" if target in reusable else "to download"
        if target not in reusable:
            download_bytes += pin.bytes
        access = (
            "Hugging Face token required (HF_TOKEN)"
            if pin.access == "huggingface_token"
            else "anonymous access"
        )
        lines.extend((
            f"  {pin.label}: {pin.bytes:,} bytes ({state})",
            f"    Destination: {target.path}",
            f"    Source: {pin.source}",
            f"    Licence: {terms.display_name} ({terms.summary}) [acceptance id: {terms.acceptance_id}]",
            f"    Access: {access}",
        ))
    lines.append(f"Total size: {_format_bytes(all_bytes)}")
    lines.append(f"To download after verified reuse: {_format_bytes(download_bytes)}")
    if spaces:
        for space in spaces:
            lines.append(
                f"Free space at destination volume ({space.location}): {_format_bytes(space.free_bytes)}; "
                f"required now: {_format_bytes(space.required_bytes)}"
            )
    else:
        lines.append("Free space at destination: not needed; all files are already verified.")
    return "\n".join(lines)


def _ensure_install_space(spaces: Sequence[InstallDiskSpace]) -> None:
    insufficient = [space for space in spaces if space.required_bytes > space.free_bytes]
    if insufficient:
        details = "; ".join(
            f"{space.location}: {_format_bytes(space.free_bytes)} free, "
            f"{_format_bytes(space.required_bytes)} required"
            for space in insufficient
        )
        raise SetupInstallError(f"Insufficient free space for pinned-weight install: {details}.")


def _required_install_licence_ids(targets: Sequence[InstallTarget]) -> tuple[str, ...]:
    identifiers = {_license_terms(target.pin).acceptance_id for target in targets}
    return tuple(sorted(identifiers))


def _apply_installed_stage_paths(
    settings: Settings,
    stage_id: str,
    targets: Sequence[InstallTarget],
    paths: Mapping[InstallTarget, Path],
    *,
    interactive: bool,
    accepted_ref_stages: set[str],
    prompt_fn: Callable[..., Any],
    echo: Callable[[str], None],
    json_output: bool,
) -> Settings:
    spec = STAGE_BY_ID[stage_id]

    def apply(value: Mapping[str, Any]) -> Settings:
        confirmed = _maybe_confirm_stage_reservations(
            spec,
            settings,
            value,
            interactive=interactive,
            accepted_ref_stages=accepted_ref_stages,
            prompt_fn=prompt_fn,
            echo=echo,
            json_output=json_output,
        )
        return spec.apply_fn(settings, confirmed)

    if stage_id == "comfyui":
        first_target = targets[0]
        weights_dir = paths[first_target]
        for _component in Path(first_target.relative_path).parts:
            weights_dir = weights_dir.parent
        return apply({
            "comfyui_root": settings.binaries.comfyui_root,
            "weights_dir": weights_dir,
        })
    if stage_id == "stable_audio":
        by_file = {target.pin.label: paths[target] for target in targets}
        checkpoint_pin, encoder_pin = _stable_audio_pins()
        return apply({
            "checkpoint_path": by_file[checkpoint_pin.label],
            "text_encoder_path": by_file[encoder_pin.label],
        })
    if stage_id == "trellis":
        comfyui_root = settings.trellis.comfyui_root or settings.binaries.comfyui_root
        bria_target = next(target for target in targets if target.pin.label == "TRELLIS BRIA ONNX")
        payload: dict[str, Any] = {
            "comfyui_root": comfyui_root,
            "rembg_model_path": paths[bria_target],
        }
        python_exe = settings.trellis.python_exe
        if python_exe is not None:
            payload["python_exe"] = python_exe
        return apply(payload)
    if stage_id == "matfuse":
        model_root = settings.matfuse.model_dir or (settings.image_models.weights_dir / "matfuse")
        clip_root = settings.matfuse.clip_dir or (settings.image_models.weights_dir / "clip-ViT-B-16")
        payload = {
            "model_dir": model_root,
            "clip_dir": clip_root,
        }
        if settings.matfuse.python_exe is not None:
            payload["python_exe"] = settings.matfuse.python_exe
        return apply(payload)
    raise SetupInstallError(f"Stage {stage_id} does not install pinned weights.")

def _install_stage_weights(
    settings: Settings,
    stage_id: str,
    *,
    interactive: bool,
    accepted_licences: set[str],
    prompt_fn: Callable[..., Any],
    echo: Callable[[str], None],
    json_output: bool,
    hasher: Callable[[Path], str],
    accepted_ref_stages: set[str],
) -> tuple[Settings, bool, str]:
    targets, reusable, spaces = _plan_stage_install(settings, stage_id, hasher=hasher)
    required = _required_install_licence_ids(targets)
    summary = _install_stage_summary(stage_id, targets, reusable, spaces)
    if not interactive:
        if json_output:
            click.echo(summary, err=True)
        else:
            echo(summary)
    if interactive:
        if not json_output:
            echo(summary)
        accepted = bool(prompt_fn(
            f"{summary}\nAccept the listed licences and install {stage_id} weights?",
            type=bool,
            default=False,
        ))
        if not accepted:
            return settings, False, "Install declined; no files downloaded."
    else:
        missing = [item for item in required if item not in accepted_licences]
        if missing:
            flags = ", ".join(f"--accept-licence {item}" for item in missing)
            raise SetupInstallError(
                f"Install of {stage_id} refused: explicitly accept licence id(s) "
                f"{', '.join(missing)} with {flags}."
            )

    # Recheck after consent. Files may have changed while the user was reviewing the plan.
    targets, reusable, spaces = _plan_stage_install(settings, stage_id, hasher=hasher)
    pending = [target for target in targets if target not in reusable]
    gated = [target for target in pending if target.pin.access == "huggingface_token"]
    token = os.environ.get(_HF_TOKEN_ENV) if gated else None
    if gated and not token:
        raise _access_required_error(gated[0].pin)
    _ensure_install_space(spaces)

    roots: dict[Path, ProjectRoot] = {}
    for target in targets:
        if target.root not in roots:
            roots[target.root] = ensure_root_directory(target.root)
        parent_relative = Path(target.relative_path).parent.as_posix()
        if parent_relative not in ("", "."):
            roots[target.root].make_dir(parent_relative)

    installed: dict[InstallTarget, Path] = dict(reusable)
    for target in pending:
        installed[target] = _download_target(
            target,
            token=token if target.pin.access == "huggingface_token" else None,
        )
    _verify_complete_install(targets, installed, hasher=hasher)
    updated = _apply_installed_stage_paths(
        settings,
        stage_id,
        targets,
        installed,
        interactive=interactive,
        accepted_ref_stages=accepted_ref_stages,
        prompt_fn=prompt_fn,
        echo=echo,
        json_output=json_output,
    )
    detail = f"Installed or reused {len(targets)} verified pinned file(s)."
    return updated, True, detail


def _detect_matfuse(ctx: SetupContext) -> StageCandidate | None:
    m = ctx.settings.matfuse
    if m.python_exe is None:
        return None
    roots = ctx.model_search_roots()
    model_pins = _matfuse_model_pins()
    clip_pins = _matfuse_clip_pins()
    model_dir = (
        m.model_dir
        if m.model_dir is not None and _verify_weights_dir(m.model_dir, model_pins, hasher=ctx.hasher) is None
        else find_weights_root_for_pins(roots, model_pins, hasher=ctx.hasher)
    )
    clip_dir = (
        m.clip_dir
        if m.clip_dir is not None and _verify_weights_dir(m.clip_dir, clip_pins, hasher=ctx.hasher) is None
        else find_weights_root_for_pins(roots, clip_pins, hasher=ctx.hasher)
    )
    if model_dir is None or clip_dir is None:
        return None
    payload = {"python_exe": m.python_exe, "model_dir": model_dir, "clip_dir": clip_dir}
    probe = _matfuse_settings_with(ctx.settings, payload, for_probe=True)
    check = doctor.check_matfuse(probe, run_probe=ctx.run_probes)
    if check["status"] == "ready":
        return StageCandidate(value=payload, summary=str(model_dir))
    return None


def _validate_matfuse(ctx: SetupContext, raw: Any) -> StageValidation:
    payload = dict(raw) if isinstance(raw, Mapping) else {"model_dir": str(raw)}
    if not payload.get("model_dir"):
        return StageValidation(ok=False, message="matfuse.model_dir is required")
    try:
        _matfuse_settings_with(ctx.settings, payload, for_probe=False)
        probe = _matfuse_settings_with(ctx.settings, payload, for_probe=True)
    except Exception as exc:  # noqa: BLE001
        return StageValidation(ok=False, message=str(exc))
    check = doctor.check_matfuse(probe, run_probe=ctx.run_probes)
    if check["status"] != "ready":
        missing = "; ".join(check.get("missing") or [check["message"]])
        return StageValidation(ok=False, message=missing)
    assert probe.matfuse.model_dir is not None and probe.matfuse.clip_dir is not None
    model_issue = _verify_weights_dir(probe.matfuse.model_dir, _matfuse_model_pins(), hasher=ctx.hasher)
    if model_issue is not None:
        return StageValidation(ok=False, message=model_issue)
    clip_issue = _verify_weights_dir(probe.matfuse.clip_dir, _matfuse_clip_pins(), hasher=ctx.hasher)
    if clip_issue is not None:
        return StageValidation(ok=False, message=clip_issue)
    normalized: dict[str, Any] = {
        "python_exe": probe.matfuse.python_exe,
        "model_dir": probe.matfuse.model_dir,
        "clip_dir": probe.matfuse.clip_dir,
    }
    if isinstance(raw, Mapping):
        for key in ("required_vram_gb", "required_ram_gb", "required_disk_gb"):
            if raw.get(key) is not None:
                normalized[key] = raw[key]
    return StageValidation(ok=True, message=check["message"], normalized=normalized)


def _apply_matfuse(settings: Settings, value: Any) -> Settings:
    return _matfuse_settings_with(settings, value, for_probe=False)


def _disable_matfuse(settings: Settings) -> Settings:
    return settings.model_copy(update={"matfuse": settings.matfuse.model_copy(update={"enabled": False})})


def _matfuse_runtime_issues(settings: Settings) -> list[str]:
    python_exe = settings.matfuse.python_exe
    if python_exe is None:
        return ["MatFuse Python runtime is not configured"]
    if not python_exe.is_file():
        return [f"MatFuse Python runtime is missing at {python_exe}"]
    return []


def _status_matfuse(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["matfuse"]
    m = settings.matfuse
    paths_set = any(item is not None for item in (m.python_exe, m.model_dir, m.clip_dir))
    runtime_issues = _matfuse_runtime_issues(settings) if paths_set or m.enabled else []
    reservations_missing = any(item is None for item in (
        m.required_vram_gb, m.required_ram_gb, m.required_disk_gb,
    ))
    if not m.enabled:
        if paths_set:
            reason = "MatFuse paths/weights are configured, but matfuse.enabled is false or reservations are unset."
            next_steps = []
            if runtime_issues:
                reason += " MatFuse runtime is missing: " + "; ".join(runtime_issues) + "."
                next_steps.append("Install or configure the MatFuse Python runtime")
            if reservations_missing:
                next_steps.append("set required_vram_gb, required_ram_gb, required_disk_gb, and enabled = true")
            elif not runtime_issues:
                next_steps.append("set matfuse.enabled = true")
            return _stage_status(spec, "misconfigured", reason, next_step="; then ".join(next_steps) + ".")
        return _stage_status(
            spec, "skipped", "MatFuse is disabled (optional stage).",
            next_step="Run `shotwright setup` and choose `install` for MatFuse and CLIP weights, then configure its runtime and reservations.",
        )
    check = doctor.check_matfuse(settings, run_probe=False)
    if check["status"] == "ready":
        return _stage_status(spec, "ready", check["message"], next_step="None.")
    missing = check.get("missing") or [check["message"]]
    if runtime_issues:
        reason = "MatFuse runtime is missing or incomplete: " + "; ".join(runtime_issues) + ". " + "; ".join(missing)
    else:
        reason = "; ".join(missing)
    weight_missing = any("MatFuse file" in item or "CLIP file" in item for item in missing)
    next_steps = []
    if runtime_issues:
        next_steps.append("Install or repair the MatFuse Python runtime")
    if weight_missing:
        next_steps.append("run `shotwright setup` and choose `install` for the missing pinned model and CLIP weights")
    if not next_steps:
        next_steps.append("Fix [matfuse] paths in settings.toml")
    return _stage_status(spec, "misconfigured", reason, next_step="; then ".join(next_steps) + ".")


def _stable_audio_pins() -> tuple[WeightPinSpec, WeightPinSpec]:
    ckpt, enc = STABLE_AUDIO_PINS
    return (
        WeightPinSpec(
            label=ckpt.file_name,
            relative_path=f"{ckpt.category}/{ckpt.file_name}",
            sha256=ckpt.sha256,
            bytes=ckpt.bytes,
            source=ckpt.source,
            license_id=ckpt.license_id,
            access=ckpt.access,
        ),
        WeightPinSpec(
            label=enc.file_name,
            relative_path=f"{enc.category}/{enc.file_name}",
            sha256=enc.sha256,
            bytes=enc.bytes,
            source=enc.source,
            license_id=enc.license_id,
            access=enc.access,
        ),
    )


def _detect_stable_audio(ctx: SetupContext) -> StageCandidate | None:
    sa = ctx.settings.stable_audio
    ckpt_pin, enc_pin = _stable_audio_pins()
    roots = ctx.model_search_roots()
    ckpt_path = (
        sa.checkpoint_path
        if (sa.checkpoint_path is not None and _matches_pin(sa.checkpoint_path, ckpt_pin, hasher=ctx.hasher))
        else None
    )
    if ckpt_path is None:
        ckpt_path = find_matching_pin_file(roots, ckpt_pin, hasher=ctx.hasher)
    enc_path = (
        sa.text_encoder_path
        if (sa.text_encoder_path is not None and _matches_pin(sa.text_encoder_path, enc_pin, hasher=ctx.hasher))
        else None
    )
    if enc_path is None:
        enc_path = find_matching_pin_file(roots, enc_pin, hasher=ctx.hasher)
    if ckpt_path is None or enc_path is None:
        return None
    return StageCandidate(
        value={
            "checkpoint_path": ckpt_path.resolve(strict=False),
            "text_encoder_path": enc_path.resolve(strict=False),
        },
        summary=f"checkpoint={ckpt_path.name}, encoder={enc_path.name}",
    )


def _validate_stable_audio(ctx: SetupContext, raw: Any) -> StageValidation:
    ckpt_pin, enc_pin = _stable_audio_pins()
    if isinstance(raw, Mapping):
        ckpt_raw = raw.get("checkpoint_path")
        enc_raw = raw.get("text_encoder_path")
        if ckpt_raw and enc_raw:
            ckpt = Path(str(ckpt_raw)).expanduser().resolve(strict=False)
            enc = Path(str(enc_raw)).expanduser().resolve(strict=False)
        else:
            search_root = Path(str(raw.get("root") or ckpt_raw or "")).expanduser()
            ckpt = find_matching_pin_file([search_root], ckpt_pin, hasher=ctx.hasher)
            enc = find_matching_pin_file([search_root], enc_pin, hasher=ctx.hasher)
    else:
        search_root = Path(str(raw)).expanduser()
        ckpt = find_matching_pin_file([search_root], ckpt_pin, hasher=ctx.hasher)
        enc = find_matching_pin_file([search_root], enc_pin, hasher=ctx.hasher)
    if ckpt is None or enc is None:
        return StageValidation(
            ok=False,
            message="Could not find size- and SHA-256-matching Stable Audio checkpoint and text encoder.",
        )
    if not _matches_pin(ckpt, ckpt_pin, hasher=ctx.hasher):
        return StageValidation(ok=False, message=f"Invalid Stable Audio checkpoint (size/SHA-256 mismatch) at {ckpt}")
    if not _matches_pin(enc, enc_pin, hasher=ctx.hasher):
        return StageValidation(ok=False, message=f"Invalid Stable Audio text encoder (size/SHA-256 mismatch) at {enc}")
    return StageValidation(
        ok=True,
        message="Stable Audio checkpoint and text encoder match pinned sizes and SHA-256.",
        normalized={
            "checkpoint_path": ckpt.resolve(strict=False),
            "text_encoder_path": enc.resolve(strict=False),
            **(
                {
                    key: raw[key]
                    for key in ("required_vram_gb", "required_ram_gb", "required_disk_gb")
                    if isinstance(raw, Mapping) and raw.get(key) is not None
                }
            ),
        },
    )


def _apply_stable_audio(settings: Settings, value: Any) -> Settings:
    sa = settings.stable_audio
    vram = value.get("required_vram_gb", sa.required_vram_gb)
    ram = value.get("required_ram_gb", sa.required_ram_gb)
    disk = value.get("required_disk_gb", sa.required_disk_gb)
    can_enable = all(item is not None for item in (vram, ram, disk))
    updated = sa.model_copy(update={
        "checkpoint_path": Path(value["checkpoint_path"]),
        "text_encoder_path": Path(value["text_encoder_path"]),
        "required_vram_gb": vram,
        "required_ram_gb": ram,
        "required_disk_gb": disk,
        "enabled": can_enable,
    })
    return settings.model_copy(update={"stable_audio": updated})


def _disable_stable_audio(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"stable_audio": settings.stable_audio.model_copy(update={"enabled": False})}
    )


def _stable_audio_runtime_issue(settings: Settings) -> str | None:
    check = doctor.check_comfyui_install(settings.binaries.comfyui_root)
    if check["status"] == "ok":
        return None
    if not settings.binaries.comfyui_root.exists():
        return f"shared ComfyUI runtime is missing at {settings.binaries.comfyui_root}"
    return f"shared ComfyUI runtime is incomplete: {check['message']}"


def _status_stable_audio(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["stable_audio"]
    sa = settings.stable_audio
    runtime_issue = _stable_audio_runtime_issue(settings)
    paths_set = sa.checkpoint_path is not None or sa.text_encoder_path is not None
    reservations_missing = any(item is None for item in (
        sa.required_vram_gb, sa.required_ram_gb, sa.required_disk_gb,
    ))
    if not sa.enabled:
        if paths_set:
            reason = "Stable Audio weights are configured, but stable_audio.enabled is false or reservations are unset."
            next_steps = []
            if runtime_issue:
                reason += f" Stable Audio runtime is missing or incomplete: {runtime_issue}."
                next_steps.append("Install or repair the shared ComfyUI runtime")
            if reservations_missing:
                next_steps.append("set required_vram_gb, required_ram_gb, required_disk_gb, and enabled = true")
            elif not runtime_issue:
                next_steps.append("set stable_audio.enabled = true")
            return _stage_status(spec, "misconfigured", reason, next_step="; then ".join(next_steps) + ".")
        return _stage_status(
            spec, "skipped", "Stable Audio is disabled (optional stage).",
            next_step="Run `shotwright setup` and choose `install` for Stable Audio weights, then configure [stable_audio].",
        )
    if runtime_issue is not None:
        install_status = "missing" if not settings.binaries.comfyui_root.exists() else "misconfigured"
        return _stage_status(
            spec, install_status, f"Stable Audio runtime is missing or incomplete: {runtime_issue}.",
            next_step=(
                "Install ComfyUI 0.44.0 with embedded Python under binaries.comfyui_root."
                if install_status == "missing"
                else "Repair binaries.comfyui_root so it points to ComfyUI with python_embeded/python.exe."
            ),
        )
    check = doctor.check_stable_audio(settings)
    if check["status"] == "ok":
        return _stage_status(spec, "ready", check["message"], next_step="None.")
    issues: list[str] = []
    for role, row in check["pins"].items():
        path = sa.checkpoint_path if role == "checkpoint" else sa.text_encoder_path
        label = path.name if path is not None else role
        if not row["present"]:
            issues.append(f"missing {role} ({label})")
        elif not row["size_matches"]:
            issues.append(f"{role} ({label}: {row['observed_bytes']} != {row['expected_bytes']} bytes)")
    summary = _summarize_issues(issues)
    return _stage_status(
        spec,
        "misconfigured",
        f"Stable Audio pins are incomplete ({len(issues)} issue(s): {summary}).",
        next_step=(
            f"Pinned Stable Audio weights are missing or incomplete ({len(issues)} issue(s): {summary}); "
            "run `shotwright setup` and choose `install`, or correct stable_audio.checkpoint_path and text_encoder_path."
        ),
    )


def _h3_runtime_issues(runtime_dir: Path) -> list[str]:
    from orchestrator.adapters.minimax_h3.native import minimax_h3_runtime_issues

    return minimax_h3_runtime_issues(runtime_dir)


def _h3_runtime_dir(settings: Settings, repo_root: Path) -> Path:
    return resolve_runtime_directory(
        "minimax_h3", settings.minimax_h3.runtime_dir, repo_root=repo_root
    )


def _detect_h3(ctx: SetupContext) -> StageCandidate | None:
    runtime_dir = _h3_runtime_dir(ctx.settings, ctx.repo_root)
    if not _h3_runtime_issues(runtime_dir):
        return StageCandidate(value=runtime_dir, summary=str(runtime_dir))
    return None


def _validate_h3(ctx: SetupContext, raw: Any) -> StageValidation:
    try:
        runtime_dir = Path(str(raw)).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        return StageValidation(ok=False, message=f"Invalid MiniMax H3 runtime directory: {exc}")
    issues = _h3_runtime_issues(runtime_dir)
    if not issues:
        return StageValidation(
            ok=True,
            message=f"MiniMax H3 runtime layout is present at {runtime_dir}.",
            normalized=runtime_dir,
        )
    return StageValidation(
        ok=False,
        message=f"MiniMax H3 runtime at {runtime_dir} is incomplete: {_summarize_issues(issues)}.",
    )


def _apply_h3(settings: Settings, value: Any) -> Settings:
    runtime_dir = Path(str(value)).expanduser().resolve(strict=False)
    h3 = settings.minimax_h3
    can_enable = all(
        item is not None
        for item in (
            h3.required_vram_gb,
            h3.required_ram_gb,
            h3.required_disk_gb,
        )
    )
    return settings.model_copy(update={
        "minimax_h3": h3.model_copy(update={"runtime_dir": runtime_dir, "enabled": can_enable})
    })


def _disable_h3(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"minimax_h3": settings.minimax_h3.model_copy(update={"enabled": False})}
    )


def _status_h3(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["minimax_h3"]
    runtime_dir = _h3_runtime_dir(settings, ctx.repo_root)
    issues = _h3_runtime_issues(runtime_dir)
    if not settings.minimax_h3.enabled:
        state = "present" if not issues else f"incomplete ({_summarize_issues(issues)})"
        return _stage_status(
            spec, "skipped", f"MiniMax H3 is disabled; runtime at {runtime_dir} is {state}.",
            next_step=(
                f"Set [minimax_h3] reservations and enabled = true when the runtime at {runtime_dir} is ready."
                if not issues else f"Point minimax_h3.runtime_dir at a complete runtime, then configure reservations. Checked {runtime_dir}."
            ),
        )
    if not issues:
        return _stage_status(
            spec, "ready", f"MiniMax H3 runtime and admission policy are configured at {runtime_dir}.",
            next_step="None.",
        )
    status = "misconfigured" if runtime_dir.is_dir() else "missing"
    return _stage_status(
        spec, status, f"MiniMax H3 runtime at {runtime_dir} is incomplete: {_summarize_issues(issues)}.",
        next_step=f"Repair or point minimax_h3.runtime_dir to a complete runtime at {runtime_dir}, or disable minimax_h3.enabled.",
    )


def _summarize_issues(issues: Sequence[str], *, limit: int = 3) -> str:
    if not issues:
        return ""
    shown = ", ".join(issues[:limit])
    remaining = len(issues) - limit
    if remaining > 0:
        return f"{shown}, ... (+{remaining} more)"
    return shown


def _detect_indextts2(ctx: SetupContext) -> StageCandidate | None:
    runtime_dir = resolve_runtime_directory(
        "indextts2", ctx.settings.indextts2.runtime_dir, repo_root=ctx.repo_root
    )
    rt_status = inspect_indextts2_runtime(runtime_dir, verify_hashes=True, hasher=ctx.hasher)
    if rt_status.complete:
        return StageCandidate(value=runtime_dir, summary=str(runtime_dir))
    return None


def _validate_indextts2(ctx: SetupContext, raw: Any) -> StageValidation:
    try:
        runtime_dir = Path(str(raw)).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        return StageValidation(ok=False, message=f"Invalid IndexTTS-2 runtime directory: {exc}")
    rt_status = inspect_indextts2_runtime(runtime_dir, verify_hashes=True, hasher=ctx.hasher)
    if rt_status.complete:
        return StageValidation(
            ok=True,
            message=f"IndexTTS-2 runtime and checkpoints found at {runtime_dir}.",
            normalized=runtime_dir,
        )
    issues = rt_status.issues
    summary = _summarize_issues(issues)
    return StageValidation(
        ok=False,
        message=f"IndexTTS-2 runtime at {runtime_dir} is incomplete ({len(issues)} issue(s): {summary}).",
    )


def _apply_indextts2(settings: Settings, value: Any) -> Settings:
    runtime_dir = Path(str(value)).expanduser().resolve(strict=False)
    i2 = settings.indextts2
    can_enable = all(item is not None for item in (i2.required_vram_gb, i2.required_ram_gb, i2.required_disk_gb))
    return settings.model_copy(update={
        "indextts2": i2.model_copy(update={"runtime_dir": runtime_dir, "enabled": can_enable})
    })


def _disable_indextts2(settings: Settings) -> Settings:
    return settings.model_copy(update={"indextts2": settings.indextts2.model_copy(update={"enabled": False})})


def _status_indextts2(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["indextts2"]
    runtime_dir = resolve_runtime_directory(
        "indextts2", settings.indextts2.runtime_dir, repo_root=ctx.repo_root
    )
    rt_status = inspect_indextts2_runtime(runtime_dir, verify_hashes=False)
    if not settings.indextts2.enabled:
        state = "present" if rt_status.complete else f"incomplete ({_summarize_issues(rt_status.issues)})"
        return _stage_status(
            spec, "skipped", f"IndexTTS-2 is disabled; runtime at {runtime_dir} is {state}.",
            next_step=f"Configure [indextts2] reservations and enabled = true when the runtime at {runtime_dir} is ready.",
        )
    if rt_status.complete:
        return _stage_status(
            spec, "ready", f"IndexTTS-2 runtime and all pinned checkpoints are present at {runtime_dir}.",
            next_step="None.",
        )
    issues = rt_status.issues
    summary = _summarize_issues(issues)
    return _stage_status(
        spec,
        "misconfigured" if rt_status.partial_present else "missing",
        f"IndexTTS-2 runtime at {runtime_dir} is incomplete ({len(issues)} issue(s): {summary}).",
        next_step=(
            f"Restore missing/invalid files under {runtime_dir} ({len(issues)} issue(s): {summary}), "
            "or set indextts2.enabled = false."
        ),
    )


def _qwen_runtime_issues(runtime_dir: Path) -> list[str]:
    if not runtime_dir.is_dir():
        return [f"runtime directory is missing: {runtime_dir}"]
    python_path = runtime_dir / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    model_path = runtime_dir / "model"
    issues = []
    if not python_path.is_file():
        issues.append(f"missing interpreter {python_path}")
    if not model_path.is_dir():
        issues.append(f"missing model directory {model_path}")
    return issues


def _qwen_runtime_dir(settings: Settings, repo_root: Path) -> Path:
    return resolve_runtime_directory(
        "qwen_review", settings.qwen_review.runtime_dir, repo_root=repo_root
    )


def _detect_qwen(ctx: SetupContext) -> StageCandidate | None:
    runtime_dir = _qwen_runtime_dir(ctx.settings, ctx.repo_root)
    if not _qwen_runtime_issues(runtime_dir):
        return StageCandidate(value=runtime_dir, summary=str(runtime_dir))
    return None


def _validate_qwen(ctx: SetupContext, raw: Any) -> StageValidation:
    try:
        runtime_dir = Path(str(raw)).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        return StageValidation(ok=False, message=f"Invalid Qwen runtime directory: {exc}")
    issues = _qwen_runtime_issues(runtime_dir)
    if not issues:
        return StageValidation(
            ok=True, message=f"Qwen2.5-Omni runtime is present at {runtime_dir}.", normalized=runtime_dir
        )
    return StageValidation(
        ok=False,
        message=f"Qwen2.5-Omni runtime at {runtime_dir} is incomplete: {_summarize_issues(issues)}.",
    )


def _apply_qwen(settings: Settings, value: Any) -> Settings:
    runtime_dir = Path(str(value)).expanduser().resolve(strict=False)
    updated = settings.model_copy(update={
        "qwen_review": settings.qwen_review.model_copy(update={"runtime_dir": runtime_dir})
    })
    return _with_skipped(updated, "qwen_review", skipped=False)


def _status_qwen(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["qwen_review"]
    runtime_dir = _qwen_runtime_dir(settings, ctx.repo_root)
    issues = _qwen_runtime_issues(runtime_dir)
    if "qwen_review" in _skipped_set(settings):
        state = "present" if not issues else f"incomplete ({_summarize_issues(issues)})"
        return _stage_status(
            spec, "skipped", f"Qwen2.5-Omni review was skipped; runtime at {runtime_dir} is {state}.",
            next_step=f"Remove qwen_review from setup.skipped_stages and point qwen_review.runtime_dir at a complete runtime ({runtime_dir}).",
        )
    if not issues:
        return _stage_status(
            spec, "ready", f"Qwen2.5-Omni runtime is present at {runtime_dir}.", next_step="None."
        )
    return _stage_status(
        spec,
        "misconfigured" if runtime_dir.is_dir() else "missing",
        f"Qwen2.5-Omni runtime at {runtime_dir} is incomplete: {_summarize_issues(issues)}.",
        next_step=f"Point qwen_review.runtime_dir at a complete runtime, or skip qwen_review. Checked {runtime_dir}.",
    )


_AGY_UPLOAD_CONSENT_NOTICE = (
    "Review media (audio and, in joint mode, still frames) will be uploaded to Google "
    "through your own agy sign-in. Results are not reproducible and quota is limited."
)


def _resolve_agy_executable(value: str) -> Path | None:
    """Resolve a configured agy command without invoking a shell."""
    command = value.strip()
    if not command or "\x00" in command:
        return None
    path = Path(command).expanduser()
    has_directory = path.is_absolute() or "/" in command or "\\" in command
    if has_directory:
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return None
        return resolved if resolved.is_file() else None
    found = shutil.which(command)
    if not found:
        return None
    try:
        resolved = Path(found).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def probe_agy_help(executable: Path, *, timeout_sec: float = 10) -> tuple[bool, str]:
    """Run only [resolved agy path, --help] with a bounded timeout and no shell."""
    try:
        resolved = Path(executable).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        return False, f"agy executable path cannot be resolved ({type(exc).__name__})"
    if not resolved.is_file():
        return False, "agy executable path is not a file"
    if (isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(timeout_sec) or timeout_sec <= 0):
        return False, "agy help timeout must be finite and positive"
    try:
        result = subprocess.run(
            [str(resolved), "--help"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=float(timeout_sec), check=False, shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return False, f"agy --help timed out after {timeout_sec:g} seconds"
    except OSError as exc:
        return False, f"agy --help could not start ({type(exc).__name__})"
    if result.returncode != 0:
        return False, f"agy --help exited with status {result.returncode}"
    return True, "agy --help exited with status 0"


def _detect_agy(ctx: SetupContext) -> StageCandidate | None:
    executable = _resolve_agy_executable(ctx.settings.agy_review.executable)
    if executable is not None and probe_agy_help(executable)[0]:
        return StageCandidate(value=executable, summary=f"agy executable at {executable}")
    return None


def _validate_agy(ctx: SetupContext, raw: Any) -> StageValidation:
    value = raw.get("executable") if isinstance(raw, Mapping) else raw
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return StageValidation(ok=False, message="agy executable must be a command name or executable path")
    executable = _resolve_agy_executable(str(value))
    if executable is None:
        return StageValidation(ok=False, message=f"agy executable {value!s} was not found on PATH or at that path")
    help_ok, help_reason = probe_agy_help(executable)
    if not help_ok:
        return StageValidation(ok=False, message=f"{help_reason} for {executable}")
    return StageValidation(
        ok=True, message=f"agy --help succeeded for {executable}.", normalized=executable,
    )


def _apply_agy(settings: Settings, value: Any) -> Settings:
    executable = _resolve_agy_executable(str(value))
    if executable is None:
        raise ValueError(f"agy executable could not be resolved: {value!s}")
    updated = settings.model_copy(update={
        "agy_review": settings.agy_review.model_copy(update={"executable": str(executable)})
    })
    return _with_skipped(updated, "agy_review", skipped=False)


def _status_agy(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["agy_review"]
    executable = _resolve_agy_executable(settings.agy_review.executable)
    if "agy_review" in _skipped_set(settings):
        return _stage_status(
            spec, "skipped", "agy review was skipped.",
            next_step="Remove agy_review from setup.skipped_stages, then configure its executable and explicitly accept upload consent.",
        )
    if executable is None:
        return _stage_status(
            spec, "missing",
            f"agy executable {settings.agy_review.executable!r} was not found on PATH or at the configured path.",
            next_step="Install agy or set agy_review.executable to its executable path, then run agy --help successfully.",
        )
    help_ok, help_reason = probe_agy_help(executable)
    if not help_ok:
        return _stage_status(
            spec, "misconfigured", f"{help_reason} for {executable}.",
            next_step=f"Repair or replace {executable}, then confirm that agy --help exits successfully.",
        )
    if not settings.agy_review.upload_consent:
        return _stage_status(
            spec, "misconfigured",
            f"agy is usable at {executable}, but upload consent has not been recorded.",
            next_step=(
                "After accepting the upload disclosure, set agy_review.upload_consent = true "
                "or rerun shotwright setup --accept-agy-upload-consent. "
                + _AGY_UPLOAD_CONSENT_NOTICE
            ),
        )
    return _stage_status(
        spec, "ready", f"agy executable is usable at {executable}; upload consent is recorded.",
        next_step="None.",
    )


def _detect_freesound(ctx: SetupContext) -> StageCandidate | None:
    id_env = ctx.settings.credentials.get("freesound_client_id", "FREESOUND_CLIENT_ID")
    secret_env = ctx.settings.credentials.get("freesound_client_secret", "FREESOUND_CLIENT_SECRET")
    if os.environ.get(id_env) and os.environ.get(secret_env):
        return StageCandidate(
            value={
                "freesound_client_id": id_env,
                "freesound_client_secret": secret_env,
                "api_terms_basis": ctx.settings.freesound.api_terms_basis or "non_commercial",
                "token_file": ctx.settings.freesound.token_file
                or (default_settings_dir() / "freesound_token.json"),
            },
            summary=f"env {id_env}/{secret_env}",
        )
    return None


def _validate_freesound(ctx: SetupContext, raw: Any) -> StageValidation:
    if isinstance(raw, Mapping):
        id_env = str(raw.get("freesound_client_id") or "FREESOUND_CLIENT_ID")
        secret_env = str(raw.get("freesound_client_secret") or "FREESOUND_CLIENT_SECRET")
        basis = raw.get("api_terms_basis") or "non_commercial"
        token_file_raw = raw.get("token_file") or (default_settings_dir() / "freesound_token.json")
    else:
        token_file_raw = str(raw)
        id_env = ctx.settings.credentials.get("freesound_client_id", "FREESOUND_CLIENT_ID")
        secret_env = ctx.settings.credentials.get("freesound_client_secret", "FREESOUND_CLIENT_SECRET")
        basis = ctx.settings.freesound.api_terms_basis or "non_commercial"
    token_file = Path(str(token_file_raw)).expanduser().resolve(strict=False)
    try:
        probe = ctx.settings.model_copy(update={
            "credentials": {
                **ctx.settings.credentials,
                "freesound_client_id": id_env,
                "freesound_client_secret": secret_env,
            },
            "freesound": ctx.settings.freesound.model_copy(update={
                "enabled": True,
                "api_terms_basis": basis,
                "token_file": token_file,
            }),
        })
        parse_settings(probe.model_dump(mode="python"), source="freesound")
    except (SettingsError, ValueError) as exc:
        return StageValidation(ok=False, message=str(exc))
    if not os.environ.get(id_env) or not os.environ.get(secret_env):
        return StageValidation(
            ok=False,
            message=f"Set environment variables {id_env} and {secret_env} before enabling Freesound.",
        )
    return StageValidation(
        ok=True,
        message="Freesound credential environment variables and token_file path are configured.",
        normalized={
            "freesound_client_id": id_env,
            "freesound_client_secret": secret_env,
            "api_terms_basis": basis,
            "token_file": token_file,
        },
    )


def _apply_freesound(settings: Settings, value: Any) -> Settings:
    return settings.model_copy(update={
        "credentials": {
            **settings.credentials,
            "freesound_client_id": value["freesound_client_id"],
            "freesound_client_secret": value["freesound_client_secret"],
        },
        "freesound": settings.freesound.model_copy(update={
            "enabled": True,
            "api_terms_basis": value["api_terms_basis"],
            "token_file": Path(value["token_file"]),
        }),
    })


def _disable_freesound(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"freesound": settings.freesound.model_copy(update={"enabled": False})}
    )


def _status_freesound(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["freesound"]
    policy = settings.freesound
    if not policy.enabled:
        return _stage_status(
            spec, "skipped", "Freesound integration is disabled (optional stage).",
            next_step="Set FREESOUND_CLIENT_ID/SECRET env vars, configure [freesound], and run `shotwright freesound-login`.",
        )
    presence = {
        key: bool((env_name := settings.credentials.get(key)) and (os.environ.get(env_name) or "").strip())
        for key in ("freesound_client_id", "freesound_client_secret")
    }
    token_present = bool(policy.token_file and policy.token_file.is_file())
    token_state = "invalid"
    if token_present:
        from orchestrator.adapters.freesound.oauth import inspect_token_file_readonly

        token_state = inspect_token_file_readonly(settings)
    if all(presence.values()) and token_present and token_state == "valid":
        return _stage_status(
            spec, "ready", "Configured credential variables and token file are present and parseable.",
            next_step="None.",
        )
    if token_present and token_state == "unconfirmed":
        return _stage_status(
            spec, "misconfigured",
            "Cannot confirm Freesound token file without locking (concurrent update or unreadable).",
            next_step="Retry `setup_status` or run `shotwright freesound-login`.",
        )
    return _stage_status(
        spec, "misconfigured",
        "Freesound credentials or token file are missing or invalid; run shotwright freesound-login.",
        next_step="Export credential env vars and run `shotwright freesound-login`.",
    )


def _detect_ntsc_pipe(ctx: SetupContext) -> StageCandidate | None:
    candidates: list[Path] = []
    if ctx.prefer_configured or ctx.settings.binaries.ntsc_pipe_exe != _field_default(BinariesSettings, "ntsc_pipe_exe"):
        candidates.append(ctx.settings.binaries.ntsc_pipe_exe)
    candidates.append(
        ctx.repo_root / "tools" / "bin" / ("ntsc-pipe.exe" if os.name == "nt" else "ntsc-pipe")
    )
    for name in ("ntsc-pipe.exe", "ntsc-pipe") if os.name == "nt" else ("ntsc-pipe",):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for candidate in _existing_executable_candidates(candidates):
        check = doctor.check_ntsc_pipe(candidate)
        if check["status"] == "ok":
            resolved = Path(check["path"])
            return StageCandidate(value=resolved, summary=str(resolved))
    return None


def _validate_ntsc_pipe(ctx: SetupContext, raw: Any) -> StageValidation:
    path = Path(str(raw)).expanduser()
    check = doctor.check_ntsc_pipe(path)
    if check["status"] == "ok":
        return StageValidation(ok=True, message=check["message"], normalized=Path(check["path"]))
    return StageValidation(ok=False, message=check["message"])


def _apply_ntsc_pipe(settings: Settings, value: Any) -> Settings:
    updated = settings.model_copy(
        update={"binaries": settings.binaries.model_copy(update={"ntsc_pipe_exe": Path(value)})}
    )
    return _with_skipped(updated, "ntsc_pipe", skipped=False)


def _status_ntsc_pipe(settings: Settings, ctx: SetupContext) -> StageStatus:
    spec = STAGE_BY_ID["ntsc_pipe"]
    if "ntsc_pipe" in _skipped_set(settings):
        return _stage_status(
            spec, "skipped", "ntsc-pipe was skipped (needed only for CameraProfile.analog_artifacts).",
            next_step="Build with tools/build_ntsc_pipe.ps1 and point binaries.ntsc_pipe_exe if using analog_artifacts.",
        )
    check = doctor.check_ntsc_pipe(settings.binaries.ntsc_pipe_exe)
    if check["status"] == "ok":
        return _stage_status(spec, "ready", check["message"], next_step="None.")
    if settings.binaries.ntsc_pipe_exe.exists():
        return _stage_status(
            spec, "misconfigured",
            f"Configured binaries.ntsc_pipe_exe ({settings.binaries.ntsc_pipe_exe}) is not an executable file.",
            next_step="Point binaries.ntsc_pipe_exe at the ntsc-pipe executable.",
        )
    return _stage_status(
        spec, "missing", f"ntsc-pipe binary not found at {settings.binaries.ntsc_pipe_exe}.",
        next_step="Build with tools/build_ntsc_pipe.ps1 or skip ntsc_pipe in `shotwright setup`.",
    )


def _skip_stage_flag(stage_id: str) -> Callable[[Settings], Settings]:
    return lambda settings: _with_skipped(settings, stage_id, skipped=True)


def _stage_status(
    spec: StageSpec,
    status: StageStatusCode,
    reason: str,
    *,
    next_step: str,
) -> StageStatus:
    return StageStatus(
        stage=spec.stage_id,
        label=spec.label,
        optional=spec.optional,
        installable=spec.installable,
        status=status,
        reason=reason,
        settings_path=spec.settings_paths[0],
        settings_paths=spec.settings_paths,
        next_step=next_step,
        source=spec.sources,
    )


def _comfyui_sources() -> tuple[str, ...]:
    sources = ["https://github.com/comfyanonymous/ComfyUI/releases/tag/v0.44.0"]
    seen: set[str] = set(sources)
    for profile in PROFILES.values():
        for pin in profile.pins:
            entry = f"{pin.source} ({pin.license_id})"
            if entry not in seen:
                seen.add(entry)
                sources.append(entry)
    return tuple(sources)


STAGE_REGISTRY: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id="blender",
        label="Blender 5.2.0 LTS",
        optional=False,
        has_enabled_flag=False,
        settings_paths=("binaries.blender_exe", "binaries.blender_vulkan_device"),
        sources=("https://www.blender.org/download/lts/5.2/",),
        prompt_hint="Path to blender.exe (Blender 5.2.0)",
        detect_fn=_detect_blender,
        validate_fn=_validate_blender,
        apply_fn=_apply_blender,
        disable_fn=_skip_stage_flag("blender"),
        status_fn=_status_blender,
    ),
    StageSpec(
        stage_id="ffmpeg",
        label="FFmpeg / FFprobe 8.1.1",
        optional=False,
        has_enabled_flag=False,
        settings_paths=("binaries.ffmpeg_exe",),
        sources=("https://www.gyan.dev/ffmpeg/builds/ (FFmpeg 8.1.1 full)",),
        prompt_hint="Path to ffmpeg executable (with sibling or PATH ffprobe)",
        detect_fn=_detect_ffmpeg,
        validate_fn=_validate_ffmpeg,
        apply_fn=_apply_ffmpeg,
        disable_fn=_skip_stage_flag("ffmpeg"),
        status_fn=_status_ffmpeg,
    ),
    StageSpec(
        stage_id="comfyui",
        label="ComfyUI + Image Weights",
        optional=False,
        has_enabled_flag=False,
        settings_paths=("binaries.comfyui_root", "image_models.weights_dir", "image_models.default_profile"),
        sources=_comfyui_sources(),
        prompt_hint="ComfyUI portable root directory",
        detect_fn=_detect_comfyui,
        validate_fn=_validate_comfyui,
        apply_fn=_apply_comfyui,
        disable_fn=_skip_stage_flag("comfyui"),
        status_fn=_status_comfyui,
        installable=True,
    ),
    StageSpec(
        stage_id="trellis",
        label="TRELLIS.2",
        optional=True,
        has_enabled_flag=True,
        settings_paths=(
            "trellis.enabled",
            "trellis.comfyui_root",
            "trellis.python_exe",
            "trellis.rembg_model_path",
            "trellis.required_vram_gb",
            "trellis.required_ram_gb",
            "trellis.required_disk_gb",
        ),
        sources=(
            f"{TRELLIS_GGUF_SOURCE}@{TRELLIS_GGUF_REVISION}",
            TRELLIS_DINO_PIN.source,
            TRELLIS_BRIA_PIN.source,
        ),
        prompt_hint="TRELLIS ComfyUI root directory",
        detect_fn=_detect_trellis,
        validate_fn=_validate_trellis,
        apply_fn=_apply_trellis,
        disable_fn=_disable_trellis,
        status_fn=_status_trellis,
        installable=True,
    ),
    StageSpec(
        stage_id="matfuse",
        label="MatFuse",
        optional=True,
        has_enabled_flag=True,
        settings_paths=(
            "matfuse.enabled",
            "matfuse.python_exe",
            "matfuse.model_dir",
            "matfuse.clip_dir",
            "matfuse.required_vram_gb",
            "matfuse.required_ram_gb",
            "matfuse.required_disk_gb",
        ),
        sources=(
            f"https://huggingface.co/{MATFUSE_REPOSITORY}@{MATFUSE_REVISION}",
            f"https://huggingface.co/{MATFUSE_CLIP_REPOSITORY}@{MATFUSE_CLIP_REVISION}",
        ),
        prompt_hint="MatFuse model directory",
        detect_fn=_detect_matfuse,
        validate_fn=_validate_matfuse,
        apply_fn=_apply_matfuse,
        disable_fn=_disable_matfuse,
        status_fn=_status_matfuse,
        installable=True,
    ),
    StageSpec(
        stage_id="stable_audio",
        label="Stable Audio 3 Medium",
        optional=True,
        has_enabled_flag=True,
        settings_paths=("stable_audio.enabled", "stable_audio.checkpoint_path", "stable_audio.text_encoder_path"),
        sources=tuple(f"{pin.source} ({pin.license_id})" for pin in STABLE_AUDIO_PINS),
        prompt_hint="Directory containing stable_audio_3_medium.safetensors and t5gemma_b_b_ul2.safetensors",
        detect_fn=_detect_stable_audio,
        validate_fn=_validate_stable_audio,
        apply_fn=_apply_stable_audio,
        disable_fn=_disable_stable_audio,
        status_fn=_status_stable_audio,
        installable=True,
    ),
    StageSpec(
        stage_id="minimax_h3",
        label="MiniMax H3",
        optional=True,
        has_enabled_flag=True,
        settings_paths=(
            "minimax_h3.runtime_dir",
            "minimax_h3.enabled",
            "minimax_h3.required_vram_gb",
            "minimax_h3.required_ram_gb",
            "minimax_h3.required_disk_gb",
        ),
        sources=("Operator-managed local runtime",),
        prompt_hint="Directory containing local_runtime/ and local_models/",
        detect_fn=_detect_h3,
        validate_fn=_validate_h3,
        apply_fn=_apply_h3,
        disable_fn=_disable_h3,
        status_fn=_status_h3,
    ),
    StageSpec(
        stage_id="indextts2",
        label="IndexTTS-2",
        optional=True,
        has_enabled_flag=True,
        settings_paths=(
            "indextts2.runtime_dir",
            "indextts2.enabled",
            "indextts2.required_vram_gb",
            "indextts2.required_ram_gb",
            "indextts2.required_disk_gb",
        ),
        sources=(
            f"IndexTeam/IndexTTS-2@{INDEXTTS2_COMMIT}",
            INDEXTTS2_WEIGHT_PINS[0].source,
        ),
        prompt_hint="IndexTTS-2 checkout directory containing its venv and checkpoints",
        detect_fn=_detect_indextts2,
        validate_fn=_validate_indextts2,
        apply_fn=_apply_indextts2,
        disable_fn=_disable_indextts2,
        status_fn=_status_indextts2,
    ),
    StageSpec(
        stage_id="agy_review",
        label="agy Audio/Video Review",
        optional=True,
        has_enabled_flag=False,
        settings_paths=(
            "agy_review.executable", "agy_review.model",
            "agy_review.upload_consent", "setup.skipped_stages",
        ),
        sources=("Operator-managed agy CLI",),
        prompt_hint="agy executable command or path",
        detect_fn=_detect_agy,
        validate_fn=_validate_agy,
        apply_fn=_apply_agy,
        disable_fn=_skip_stage_flag("agy_review"),
        status_fn=_status_agy,
    ),
    StageSpec(
        stage_id="qwen_review",
        label="Qwen2.5-Omni Review",
        optional=True,
        has_enabled_flag=False,
        settings_paths=("qwen_review.runtime_dir", "qwen_review.required_vram_gb", "setup.skipped_stages"),
        sources=("Operator-managed local runtime",),
        prompt_hint="Directory containing env/ and model/",
        detect_fn=_detect_qwen,
        validate_fn=_validate_qwen,
        apply_fn=_apply_qwen,
        disable_fn=_skip_stage_flag("qwen_review"),
        status_fn=_status_qwen,
    ),
    StageSpec(
        stage_id="freesound",
        label="Freesound Credentials",
        optional=True,
        has_enabled_flag=True,
        settings_paths=(
            "freesound.enabled",
            "freesound.api_terms_basis",
            "freesound.token_file",
            "credentials.freesound_client_id",
            "credentials.freesound_client_secret",
        ),
        sources=("https://freesound.org/apiv2/apply/",),
        prompt_hint="Path for Freesound OAuth token_file (under home directory)",
        detect_fn=_detect_freesound,
        validate_fn=_validate_freesound,
        apply_fn=_apply_freesound,
        disable_fn=_disable_freesound,
        status_fn=_status_freesound,
    ),
    StageSpec(
        stage_id="ntsc_pipe",
        label="ntsc-pipe (Analog Tape)",
        optional=True,
        has_enabled_flag=False,
        settings_paths=("binaries.ntsc_pipe_exe",),
        sources=("tools/build_ntsc_pipe.ps1 (ntsc-rs v0.9.7)",),
        prompt_hint="Path to ntsc-pipe executable",
        detect_fn=_detect_ntsc_pipe,
        validate_fn=_validate_ntsc_pipe,
        apply_fn=_apply_ntsc_pipe,
        disable_fn=_skip_stage_flag("ntsc_pipe"),
        status_fn=_status_ntsc_pipe,
    ),
    StageSpec(
        stage_id="location_sandbox",
        label="Windows AppContainer for Location builds",
        optional=True,
        has_enabled_flag=False,
        settings_paths=("location_sandbox.profile_name", "binaries.blender_exe"),
        sources=("Windows AppContainer API",),
        prompt_hint="Windows AppContainer support and Blender directory ACL",
        detect_fn=_detect_location_sandbox,
        validate_fn=_validate_location_sandbox,
        apply_fn=_apply_location_sandbox,
        disable_fn=_skip_stage_flag("location_sandbox"),
        status_fn=_status_location_sandbox,
    ),
)

STAGE_BY_ID: dict[str, StageSpec] = {spec.stage_id: spec for spec in STAGE_REGISTRY}
_STAGE_ALIASES: dict[str, str] = {
    "ffmpeg/ffprobe": "ffmpeg",
    "ffprobe": "ffmpeg",
    "comfyui_weights": "comfyui",
    "freesound_credentials": "freesound",
    "ntsc-pipe": "ntsc_pipe",
    "minimax-h3": "minimax_h3",
    "qwen-review": "qwen_review",
    "stable-audio": "stable_audio",
}


def canonical_stage_id(name: str) -> str:
    """Resolve stage names and friendly aliases to a canonical ``STAGE_BY_ID`` key."""
    normalized = name.strip().lower().replace("-", "_")
    if normalized in STAGE_BY_ID:
        return normalized
    if name.strip().lower() in _STAGE_ALIASES:
        return _STAGE_ALIASES[name.strip().lower()]
    if normalized in _STAGE_ALIASES:
        return _STAGE_ALIASES[normalized]
    valid = ", ".join(spec.stage_id for spec in STAGE_REGISTRY)
    raise ValueError(f"unknown stage {name!r}; expected one of: {valid}")


def get_setup_status(
    settings: Settings,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Return per-stage readiness without starting workers or writing files.

    agy readiness runs only its bounded --help probe; it does not sign in or inspect quota.
    """
    effective_repo_root = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
    ctx = SetupContext(settings=settings, repo_root=effective_repo_root, run_probes=False)
    stages = [spec.status_fn(settings, ctx).as_dict() for spec in STAGE_REGISTRY]
    stages.append(_sketchfab_status(settings).as_dict())
    gpu_memory = doctor.gpu_memory_status(settings)
    has_misconfigured = any(row["status"] == "misconfigured" for row in stages)
    required_ready = all(
        row["status"] in {"ready", "unverified"}
        for row in stages
        if not row["optional"]
    )
    token_value = os.environ.get(TOKEN_ENV, "")
    token_configured = bool(token_value) and is_valid_token(token_value)
    if has_misconfigured:
        overall = "misconfigured"
    elif (
        required_ready and token_configured and settings.project_root.is_dir()
        and gpu_memory["status"] == "ok"
    ):
        overall = "ready"
    else:
        overall = "incomplete"
    warnings = [
        {
            "stage": row["stage"],
            "status": row["status"],
            "message": row["reason"],
            "next_step": row["next_step"],
        }
        for row in stages
        if row["status"] == "unverified"
    ]
    return {
        "status": overall,
        "project_root": str(settings.project_root),
        "project_root_exists": settings.project_root.is_dir(),
        "token_configured": token_configured,
        "gpu_memory": gpu_memory,
        "stages": stages,
        "warnings": warnings,
        **job_session_lifetime_status(),
    }


def _sketchfab_status(settings: Settings) -> StageStatus:
    """Report Sketchfab's optional download credential without making it a setup gate."""
    from orchestrator.adapters.assets.http import sketchfab_token_configured

    configured = sketchfab_token_configured(settings)
    return StageStatus(
        stage="sketchfab",
        label="Sketchfab downloads (optional)",
        optional=True,
        installable=False,
        status="ready" if configured else "missing",
        reason=(
            "Sketchfab download token is configured; search and preview work without it."
            if configured else
            "Sketchfab search and preview are available; acquiring models needs an API token."
        ),
        settings_path="credentials.sketchfab",
        settings_paths=("credentials.sketchfab", "asset_providers.sketchfab_token_file"),
        next_step=(
            "None." if configured else
            "Set [credentials].sketchfab to the name of an environment variable that holds the token "
            "(for example SKETCHFAB_TOKEN), or set asset_providers.sketchfab_token_file to a private "
            "text file containing it. Do not put the token itself in settings.toml."
        ),
        source=("https://sketchfab.com/developers/download-api",),
    )


def get_setup_status_for_stages(
    settings: Settings,
    stage_ids: Sequence[str],
    *,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Return readiness rows for only the requested stages, using their normal checks."""
    effective_repo_root = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
    ctx = SetupContext(settings=settings, repo_root=effective_repo_root, run_probes=False)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for stage_id in stage_ids:
        canonical = canonical_stage_id(stage_id)
        if canonical in seen:
            continue
        seen.add(canonical)
        rows.append(STAGE_BY_ID[canonical].status_fn(settings, ctx).as_dict())
    return rows


_TOML_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)
_TOML_STRING_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _format_toml_basic_string(value: str) -> str:
    parts: list[str] = ['"']
    for ch in value:
        escaped = _TOML_STRING_ESCAPES.get(ch)
        if escaped is not None:
            parts.append(escaped)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            parts.append(f"\\u{ord(ch):04x}")
        else:
            parts.append(ch)
    parts.append('"')
    return "".join(parts)


def _format_toml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cannot serialize non-finite float to TOML: {value!r}")
        return repr(value)
    if isinstance(value, Path):
        return _format_toml_basic_string(str(value))
    if isinstance(value, str):
        return _format_toml_basic_string(value)
    if isinstance(value, list):
        formatted = ", ".join(_format_toml_scalar(item) for item in value)
        return f"[{formatted}]"
    raise TypeError(f"unsupported TOML value type: {type(value).__name__}")


def _format_toml_key(key: str) -> str:
    if _TOML_BARE_KEY_RE.fullmatch(key) is not None:
        return key
    return _format_toml_basic_string(key)


def dump_settings_toml(settings: Settings) -> str:
    """Serialize ``Settings`` to deterministic TOML omitting ``None`` fields."""
    raw = settings.model_dump(mode="json")
    lines: list[str] = []

    def write_table(mapping: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        scalars: list[tuple[str, Any]] = []
        subtables: list[tuple[str, Mapping[str, Any]]] = []
        for key, value in mapping.items():
            if value is None:
                continue
            if isinstance(value, Mapping):
                subtables.append((key, value))
            else:
                scalars.append((key, value))
        if prefix:
            if lines:
                lines.append("")
            header = ".".join(_format_toml_key(part) for part in prefix)
            lines.append(f"[{header}]")
        for key, value in scalars:
            lines.append(f"{_format_toml_key(key)} = {_format_toml_scalar(value)}")
        for key, sub in subtables:
            # Skip empty subtables unless they carry meaning (keep [setup] and [credentials] concise).
            if not sub and prefix:
                continue
            if not sub and key not in {"setup"}:
                continue
            write_table(sub, (*prefix, key))

    write_table(raw, ())
    return "\n".join(lines) + "\n"


def _backup_existing_file(config_root: ProjectRoot, filename: str) -> Path:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    candidate_name = f"{filename}.bak.{stamp}"
    counter = 1
    while config_root.resolve(candidate_name).exists():
        candidate_name = f"{filename}.bak.{stamp}.{counter}"
        counter += 1
    existing_bytes = config_root.read_bytes(filename)
    return config_root.write_bytes(candidate_name, existing_bytes)


def _validate_settings_target_path(target: Path) -> Path:
    """Reject symlink/junction settings targets and linked parent directories before touching disk."""
    expanded = target.expanduser()
    abs_target = Path(os.path.abspath(expanded))
    darwin_sys_links = (
        {Path("/tmp"), Path("/var"), Path("/etc")} if sys.platform == "darwin" else set()
    )
    if is_symlink_or_junction(abs_target):
        raise ContainmentError(str(target), "settings file must not be a symlink or junction")
    for ancestor in abs_target.parents:
        if ancestor == ancestor.parent:
            break
        if ancestor in darwin_sys_links:
            continue
        if is_symlink_or_junction(ancestor):
            raise ContainmentError(
                str(target),
                f"settings parent directory {str(ancestor)!r} must not be a symlink or junction",
            )
    return abs_target


def write_settings_atomically(settings: Settings, target: Path) -> Path | None:
    """Validate, optionally back up, and atomically write ``settings`` to ``target``."""
    abs_target = _validate_settings_target_path(target)
    parse_settings(settings.model_dump(mode="python"), source=str(abs_target))
    toml_text = dump_settings_toml(settings)
    # Round-trip verify before touching disk.
    parse_settings(tomllib.loads(toml_text), source=str(abs_target))

    config_root = ensure_root_directory(abs_target.parent)
    filename = abs_target.name
    contained_target = config_root.resolve(filename)
    backup_path = _backup_existing_file(config_root, filename) if contained_target.exists() else None
    config_root.write_text(filename, toml_text)
    try:
        config_root.resolve(ATOMIC_WRITE_DIRECTORY).rmdir()
    except OSError:
        pass
    return backup_path


def resolve_mcp_command_path() -> str:
    """Return the installed ``shotwright-mcp`` executable path (or interpreter fallback)."""
    found = shutil.which("shotwright-mcp")
    if found:
        return str(Path(found).resolve(strict=False))
    exe_name = "shotwright-mcp.exe" if os.name == "nt" else "shotwright-mcp"
    sibling = Path(sys.executable).resolve(strict=False).with_name(exe_name)
    if sibling.is_file():
        return str(sibling)
    return str(sibling)


def build_mcp_snippet(settings_path: Path | None = None) -> dict[str, Any]:
    """Build the ``.mcp.json`` snippet referencing ``${SHOTWRIGHT_TOKEN}`` without the secret."""
    entry: dict[str, Any] = {
        "command": resolve_mcp_command_path(),
        "env": {TOKEN_ENV: f"${{{TOKEN_ENV}}}"},
    }
    if settings_path is not None:
        resolved_settings = Path(os.path.abspath(settings_path.expanduser()))
        default_resolved = Path(os.path.abspath(default_settings_path().expanduser()))
        if resolved_settings != default_resolved:
            entry["args"] = ["--settings", str(resolved_settings)]
    return {"mcpServers": {"shotwright": entry}}


def load_answers_file(path: Path) -> dict[str, Any]:
    """Load answers from a ``.toml`` or ``.json`` file for non-interactive setup."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read answers file {path}: {exc}") from exc
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    elif path.suffix.lower() == ".toml":
        parsed = tomllib.loads(raw_text)
    else:
        try:
            parsed = json.loads(raw_text)
        except ValueError:
            parsed = tomllib.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("answers file must decode to a top-level object/table")
    return parsed


@dataclass
class _WizardStepOutcome:
    stage: str
    label: str
    status: WizardStageResultCode
    optional: bool
    next_action: str
    detail: str = ""


def _parse_stage_overrides(items: Sequence[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--stage expects STAGE=PATH, got {item!r}")
        raw_name, raw_path = item.split("=", 1)
        lowered = raw_name.strip().lower().replace("-", "_")
        if lowered == "comfyui_weights":
            existing = overrides.get("comfyui")
            if isinstance(existing, dict):
                existing["weights_dir"] = raw_path
            elif isinstance(existing, str):
                overrides["comfyui"] = {"comfyui_root": existing, "weights_dir": raw_path}
            else:
                overrides["comfyui"] = {"weights_dir": raw_path}
            continue
        stage_id = canonical_stage_id(raw_name)
        if stage_id == "comfyui" and isinstance(overrides.get("comfyui"), dict):
            overrides["comfyui"]["comfyui_root"] = raw_path
        else:
            overrides[stage_id] = raw_path
    return overrides


def _wizard_outcome_from_status(
    spec: StageSpec,
    current: Settings,
    ctx: SetupContext,
    *,
    success_status: Literal["ready", "pointed"],
    detail: str = "",
) -> _WizardStepOutcome:
    post_ctx = SetupContext(
        settings=current,
        repo_root=ctx.repo_root,
        run_probes=ctx.run_probes,
        hasher=ctx.hasher,
        extra_roots=ctx.extra_roots,
        prefer_configured=ctx.prefer_configured,
    )
    post_status = spec.status_fn(current, post_ctx)
    if post_status.status == "ready":
        return _WizardStepOutcome(
            stage=spec.stage_id,
            label=spec.label,
            status=success_status,
            optional=spec.optional,
            next_action=post_status.next_step,
            detail=detail or post_status.reason,
        )
    return _WizardStepOutcome(
        stage=spec.stage_id,
        label=spec.label,
        status=post_status.status,
        optional=spec.optional,
        next_action=post_status.next_step,
        detail=post_status.reason,
    )


def _maybe_confirm_stage_reservations(
    spec: StageSpec,
    current: Settings,
    value: Any,
    *,
    interactive: bool,
    accepted_ref_stages: set[str],
    prompt_fn: Callable[..., Any],
    echo: Callable[[str], None],
    json_output: bool,
) -> Any:
    suggestions = _REFERENCE_RESERVATIONS.get(spec.stage_id)
    if suggestions is None or not isinstance(value, Mapping):
        return value
    section = getattr(current, spec.stage_id)
    keys = ("required_vram_gb", "required_ram_gb", "required_disk_gb")
    missing_keys = tuple(
        k for k in keys
        if value.get(k) is None and getattr(section, k, None) is None
    )
    if not missing_keys:
        return value

    def _fill_missing() -> dict[str, Any]:
        merged = dict(value)
        for k in missing_keys:
            merged[k] = suggestions[k]
        return merged

    if spec.stage_id in accepted_ref_stages:
        return _fill_missing()
    if not interactive:
        return value
    if not json_output:
        echo(
            f"  Suggested reference-machine admission reservations for {spec.stage_id} "
            "(not measured for this machine):"
        )
        for k in missing_keys:
            echo(f"    {k} = {suggestions[k]}")
    accept = bool(prompt_fn(
        f"  Accept reference-machine admission reservations for {spec.stage_id}",
        type=bool,
        default=False,
    ))
    if accept:
        return _fill_missing()
    return value


def _maybe_confirm_agy_upload_consent(
    settings: Settings,
    *,
    interactive: bool,
    prompt_fn: Callable[..., Any],
    echo: Callable[[str], None],
    json_output: bool,
) -> Settings:
    """Persist only a direct user acceptance of agy's external media upload."""
    if settings.agy_review.upload_consent or not interactive:
        return settings
    if not json_output:
        echo("  " + _AGY_UPLOAD_CONSENT_NOTICE)
    accepted = bool(prompt_fn(
        _AGY_UPLOAD_CONSENT_NOTICE + " Do you explicitly consent to enable agy review?",
        type=bool,
        default=False,
    ))
    if not accepted:
        return settings
    return settings.model_copy(update={
        "agy_review": settings.agy_review.model_copy(update={"upload_consent": True})
    })


def run_setup(
    *,
    settings_path: Path | None = None,
    project_root: Path | None = None,
    non_interactive: bool = False,
    answers_path: Path | None = None,
    stage_flags: Sequence[str] = (),
    skip_flags: Sequence[str] = (),
    accept_found: bool = False,
    accept_reference_reservations: Sequence[str] = (),
    accept_licences: Sequence[str] = (),
    accept_agy_upload_consent: bool = False,
    json_output: bool = False,
    env_backend: UserEnvironmentBackend | None = None,
    repo_root: Path | None = None,
    run_probes: bool = True,
    hasher: Callable[[Path], str] | None = None,
    echo: Callable[[str], None] = click.echo,
    prompt_fn: Callable[..., Any] = click.prompt,
) -> tuple[int, dict[str, Any]]:
    """Execute the re-runnable ``shotwright setup`` workflow and return ``(exit_code, summary)``."""
    effective_repo_root = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
    effective_hasher = hasher or sha256_file
    if settings_path is None:
        raw_default_path, _source = resolve_settings_path(None)
        chosen_target = raw_default_path or default_settings_path()
    else:
        chosen_target = settings_path
    target_path = _validate_settings_target_path(chosen_target)
    if target_path.exists() and not target_path.is_file():
        raise ValueError(f"settings target exists and is not a file: {target_path}")
    if target_path.is_file():
        existing_settings = resolve_settings(target_path, verify_paths=False).settings
        has_existing_file = True
    else:
        existing_settings = Settings()
        has_existing_file = False

    answers: dict[str, Any] = {}
    if answers_path is not None:
        answers = load_answers_file(answers_path)

    accept_found_effective = accept_found or bool(answers.get("accept_found", False))
    raw_agy_consent = answers.get("accept_agy_upload_consent", False)
    if type(accept_agy_upload_consent) is not bool or type(raw_agy_consent) is not bool:
        raise ValueError("agy upload consent must be an explicit boolean")
    accept_agy_consent_effective = accept_agy_upload_consent or raw_agy_consent
    accepted_licences: set[str] = {str(item).strip().lower() for item in accept_licences}
    raw_answers_licences = answers.get("accept_licences", ())
    if isinstance(raw_answers_licences, str):
        raw_answers_licences = [raw_answers_licences]
    if not isinstance(raw_answers_licences, (list, tuple)):
        raise ValueError("answers accept_licences must be an array of licence ids")
    accepted_licences.update(str(item).strip().lower() for item in raw_answers_licences)
    accepted_ref_stages: set[str] = {canonical_stage_id(item) for item in accept_reference_reservations}
    raw_answers_ref = answers.get("accept_reference_reservations")
    if isinstance(raw_answers_ref, (list, tuple)):
        for item in raw_answers_ref:
            accepted_ref_stages.add(canonical_stage_id(str(item)))
    stage_overrides: dict[str, Any] = {}
    raw_answers_stages = answers.get("stages")
    if isinstance(raw_answers_stages, Mapping):
        for raw_name, val in raw_answers_stages.items():
            sid = canonical_stage_id(str(raw_name))
            if isinstance(val, Mapping) and val.get("accept_reference_reservations"):
                accepted_ref_stages.add(sid)
                val = {k: v for k, v in val.items() if k != "accept_reference_reservations"}
            stage_overrides[sid] = val
    raw_cli_overrides = _parse_stage_overrides(stage_flags)
    for key, val in raw_cli_overrides.items():
        if isinstance(val, dict) and isinstance(stage_overrides.get(key), dict):
            stage_overrides[key] = {**stage_overrides[key], **val}
        else:
            stage_overrides[key] = val

    skipped_explicit: set[str] = set()
    raw_answers_skips = answers.get("skip") or answers.get("skipped_stages") or ()
    if isinstance(raw_answers_skips, (list, tuple)):
        for item in raw_answers_skips:
            skipped_explicit.add(canonical_stage_id(str(item)))
    for item in skip_flags:
        skipped_explicit.add(canonical_stage_id(item))

    backend = env_backend or default_env_backend(target_path.parent)
    token_value_for_redaction = ""
    try:
        token_outcome, token_value_for_redaction = ensure_loopback_token(backend)
    except TokenError as exc:
        raise ValueError(str(exc)) from exc

    if not json_output:
        if token_outcome.status == "kept":
            echo(f"Loopback token: kept existing ${TOKEN_ENV} from {token_outcome.source}.")
        else:
            echo(f"Loopback token: generated and stored in user environment (${TOKEN_ENV}).")
        if token_outcome.warning:
            echo(f"  Warning: {token_outcome.warning}")
        if token_outcome.profile_line:
            echo(f"Add to your shell profile:\n  {token_outcome.profile_line}")

    # Project root
    default_proj = (
        existing_settings.project_root
        if has_existing_file and existing_settings.project_root.is_absolute()
        else Path.home() / "Shotwright" / "projects"
    )
    chosen_proj = project_root or (Path(str(answers["project_root"])) if "project_root" in answers else None)
    if chosen_proj is None:
        if non_interactive:
            chosen_proj = default_proj
        else:
            raw_proj = prompt_fn("Project root directory", default=str(default_proj))
            chosen_proj = Path(str(raw_proj))
    proj_root = ensure_root_directory(chosen_proj)
    current = existing_settings.model_copy(update={"project_root": proj_root.path})
    if accept_agy_consent_effective:
        current = current.model_copy(update={
            "agy_review": current.agy_review.model_copy(update={"upload_consent": True})
        })

    outcomes: list[_WizardStepOutcome] = []

    for spec in STAGE_REGISTRY:
        ctx = SetupContext(
            settings=current,
            repo_root=effective_repo_root,
            run_probes=run_probes,
            hasher=effective_hasher,
            prefer_configured=has_existing_file,
        )
        if spec.stage_id in skipped_explicit or stage_overrides.get(spec.stage_id) == "skip":
            current = spec.disable_fn(current)
            outcomes.append(_WizardStepOutcome(
                stage=spec.stage_id, label=spec.label, status="skipped",
                optional=spec.optional, next_action="Skipped by request.",
            ))
            continue

        if spec.stage_id in stage_overrides:
            override_val = stage_overrides[spec.stage_id]
            if isinstance(override_val, str) and override_val.strip().lower() == "install":
                if not spec.installable:
                    raise SetupInstallError(f"Stage {spec.stage_id} does not support pinned-weight installs.")
                current, installed, detail = _install_stage_weights(
                    current,
                    spec.stage_id,
                    interactive=False,
                    accepted_licences=accepted_licences,
                    prompt_fn=prompt_fn,
                    echo=echo,
                    json_output=json_output,
                    hasher=effective_hasher,
                    accepted_ref_stages=accepted_ref_stages,
                )
                outcomes.append(_wizard_outcome_from_status(
                    spec, current, ctx, success_status="pointed", detail=detail,
                ))
                continue
            validation = spec.validate_fn(ctx, override_val)
            if not validation.ok:
                raise ValueError(f"Stage {spec.stage_id} validation failed: {redact(validation.message, token_value_for_redaction)}")
            applied_val = _maybe_confirm_stage_reservations(
                spec,
                current,
                validation.normalized,
                interactive=False,
                accepted_ref_stages=accepted_ref_stages,
                prompt_fn=prompt_fn,
                echo=echo,
                json_output=json_output,
            )
            if spec.stage_id == "agy_review":
                current = _maybe_confirm_agy_upload_consent(
                    current, interactive=False, prompt_fn=prompt_fn, echo=echo,
                    json_output=json_output,
                )
            current = spec.apply_fn(current, applied_val)
            outcomes.append(_wizard_outcome_from_status(
                spec, current, ctx, success_status="pointed", detail=validation.message,
            ))
            continue

        if spec.stage_id == "location_sandbox":
            # This stage is a read-only readiness check. It does not install anything,
            # request consent, create a profile, or change ACLs, so keep it out of the
            # positional setup prompt flow and report its current status directly.
            status = spec.status_fn(current, ctx)
            outcomes.append(_WizardStepOutcome(
                stage=spec.stage_id,
                label=spec.label,
                status=status.status,
                optional=spec.optional,
                next_action=status.next_step,
                detail=status.reason,
            ))
            continue

        candidate = spec.detect_fn(ctx)
        already_configured = has_existing_file and (
            bool(getattr(getattr(existing_settings, spec.stage_id, None), "enabled", False))
            if spec.has_enabled_flag
            else spec.stage_id not in _skipped_set(existing_settings)
        )
        if non_interactive:
            if candidate is not None and (accept_found_effective or already_configured):
                applied_val = _maybe_confirm_stage_reservations(
                    spec,
                    current,
                    candidate.value,
                    interactive=False,
                    accepted_ref_stages=accepted_ref_stages,
                    prompt_fn=prompt_fn,
                    echo=echo,
                    json_output=json_output,
                )
                if spec.stage_id == "agy_review":
                    current = _maybe_confirm_agy_upload_consent(
                        current, interactive=False, prompt_fn=prompt_fn, echo=echo,
                        json_output=json_output,
                    )
                current = spec.apply_fn(current, applied_val)
                outcomes.append(_wizard_outcome_from_status(
                    spec, current, ctx, success_status="ready", detail=candidate.summary,
                ))
            else:
                current = spec.disable_fn(current)
                next_act = (
                    spec.unrelocatable_spike_note
                    if spec.unrelocatable_spike_note and candidate is None
                    else f"Point {spec.settings_paths[0]} or re-run `shotwright setup`."
                )
                outcomes.append(_WizardStepOutcome(
                    stage=spec.stage_id,
                    label=spec.label,
                    status="skipped",
                    optional=spec.optional,
                    next_action=next_act,
                    detail="Unresolved in non-interactive mode; left skipped.",
                ))
            continue

        # Interactive prompt flow
        if not json_output:
            echo(f"\n[{spec.stage_id}] {spec.label}" + (" (optional)" if spec.optional else ""))
        if candidate is not None:
            if not json_output:
                echo(f"  Found: {candidate.summary}")
        elif spec.unrelocatable_spike_note:
            if not json_output:
                echo(f"  {spec.unrelocatable_spike_note}")
        elif not json_output:
            echo("  Not found locally. Where to get it:")
            for src in spec.sources:
                echo(f"    - {src}")
        choices = (["found"] if candidate is not None else []) + ["point"]
        if spec.installable:
            choices.append("install")
        choices.append("skip")
        choice = str(prompt_fn(
            f"  Choice for {spec.stage_id}",
            type=click.Choice(choices, case_sensitive=False),
            default="found" if candidate is not None else "skip",
        )).lower()

        if choice == "install":
            current, installed, detail = _install_stage_weights(
                current,
                spec.stage_id,
                interactive=True,
                accepted_licences=accepted_licences,
                prompt_fn=prompt_fn,
                echo=echo,
                json_output=json_output,
                hasher=effective_hasher,
                accepted_ref_stages=accepted_ref_stages,
            )
            outcomes.append(_wizard_outcome_from_status(
                spec, current, ctx, success_status="pointed", detail=detail,
            ))
        elif choice == "found" and candidate is not None:
            applied_val = _maybe_confirm_stage_reservations(
                spec,
                current,
                candidate.value,
                interactive=True,
                accepted_ref_stages=accepted_ref_stages,
                prompt_fn=prompt_fn,
                echo=echo,
                json_output=json_output,
            )
            if spec.stage_id == "agy_review":
                current = _maybe_confirm_agy_upload_consent(
                    current, interactive=True, prompt_fn=prompt_fn, echo=echo,
                    json_output=json_output,
                )
            current = spec.apply_fn(current, applied_val)
            outcomes.append(_wizard_outcome_from_status(
                spec, current, ctx, success_status="ready", detail=candidate.summary,
            ))
        elif choice == "skip":
            current = spec.disable_fn(current)
            outcomes.append(_WizardStepOutcome(
                stage=spec.stage_id, label=spec.label, status="skipped",
                optional=spec.optional,
                next_action=spec.unrelocatable_spike_note or f"Get from {spec.sources[0]}",
            ))
        else:
            while True:
                raw_input = _prompt_for_stage(spec, prompt_fn=prompt_fn)
                if raw_input is None:
                    current = spec.disable_fn(current)
                    outcomes.append(_WizardStepOutcome(
                        stage=spec.stage_id, label=spec.label, status="skipped",
                        optional=spec.optional,
                        next_action=f"Get from {spec.sources[0]}",
                    ))
                    break
                validation = spec.validate_fn(ctx, raw_input)
                if validation.ok:
                    applied_val = _maybe_confirm_stage_reservations(
                        spec,
                        current,
                        validation.normalized,
                        interactive=True,
                        accepted_ref_stages=accepted_ref_stages,
                        prompt_fn=prompt_fn,
                        echo=echo,
                        json_output=json_output,
                    )
                    if spec.stage_id == "agy_review":
                        current = _maybe_confirm_agy_upload_consent(
                            current, interactive=True, prompt_fn=prompt_fn, echo=echo,
                            json_output=json_output,
                        )
                    current = spec.apply_fn(current, applied_val)
                    outcomes.append(_wizard_outcome_from_status(
                        spec, current, ctx, success_status="pointed", detail=validation.message,
                    ))
                    break
                if not json_output:
                    echo(f"  Invalid path: {redact(validation.message, token_value_for_redaction)}")

    backup_path = write_settings_atomically(current, target_path)
    doctor_report = doctor.run_doctor(current, deep=False)
    mcp_snippet = build_mcp_snippet(target_path)

    required_incomplete = any(
        not row.optional and row.status not in {"ready", "pointed"}
        for row in outcomes
    )
    exit_code = SETUP_EXIT_INCOMPLETE if required_incomplete else SETUP_EXIT_COMPLETE
    overall_status = "incomplete" if required_incomplete else "complete"

    # Imported here because the adapter imports this package's modules.
    from orchestrator.api.mcp import _lifecycle_command

    # Same test as the MCP entry: it names the settings file only when it is not the default.
    named = "args" in mcp_snippet["mcpServers"]["shotwright"]
    start_command = _lifecycle_command(
        Path(os.path.abspath(target_path.expanduser())) if named else None, None, "start",
    )

    summary: dict[str, Any] = {
        "status": overall_status,
        "exit_code": exit_code,
        "settings_path": str(target_path),
        "backup_path": str(backup_path) if backup_path is not None else None,
        "project_root": str(current.project_root),
        "token": token_outcome.as_dict(),
        "stages": [
            {
                "stage": row.stage,
                "label": row.label,
                "optional": row.optional,
                "status": row.status,
                "next_action": row.next_action,
                **({"detail": row.detail} if row.detail else {}),
            }
            for row in outcomes
        ],
        "doctor": doctor_report,
        "mcp_config": mcp_snippet,
        "server_lifetime_hint": (
            "For jobs to keep running across AI sessions, ask the user to run this in their own "
            f"terminal before starting the AI app: {start_command}"
        ),
    }

    if not json_output:
        echo("\nSetup summary:")
        echo(f"  Settings written: {target_path}")
        if backup_path is not None:
            echo(f"  Previous settings backed up: {backup_path}")
        echo(f"  {'Stage':<14} {'Status':<10} Next action")
        echo(f"  {'-' * 14} {'-' * 10} {'-' * 36}")
        for row in outcomes:
            echo(f"  {row.stage:<14} {row.status:<10} {row.next_action}")
        echo(f"\nDoctor status: {doctor_report['status']}")
        echo("\nRegister Shotwright in .mcp.json:")
        echo(json.dumps(mcp_snippet, indent=2))
        echo(
            "\nFor jobs to keep running across AI sessions, run this in your own terminal "
            f"before starting the AI app:\n{start_command}"
        )
        if token_outcome.profile_line:
            echo(f"\nShell profile token export:\n  {token_outcome.profile_line}")

    return exit_code, summary


def _prompt_for_stage(spec: StageSpec, *, prompt_fn: Callable[..., Any]) -> Any:
    if spec.stage_id == "comfyui":
        comfy = str(prompt_fn(f"  {spec.prompt_hint} (or 'skip')", default="")).strip()
        if not comfy or comfy.lower() == "skip":
            return None
        weights = str(prompt_fn(
            "  Pinned image weights directory (or leave blank to check ComfyUI models)", default=""
        )).strip()
        if weights:
            return {"comfyui_root": comfy, "weights_dir": weights}
        return comfy
    if spec.stage_id == "trellis":
        comfy = str(prompt_fn(f"  {spec.prompt_hint} (or 'skip')", default="")).strip()
        if not comfy or comfy.lower() == "skip":
            return None
        py = str(prompt_fn("  TRELLIS python.exe (blank for embedded python)", default="")).strip()
        rembg = str(prompt_fn("  BRIA rembg ONNX path (blank to scan model roots)", default="")).strip()
        payload: dict[str, Any] = {"comfyui_root": comfy}
        if py:
            payload["python_exe"] = py
        if rembg:
            payload["rembg_model_path"] = rembg
        return payload
    if spec.stage_id == "matfuse":
        model_dir = str(prompt_fn(f"  {spec.prompt_hint} (or 'skip')", default="")).strip()
        if not model_dir or model_dir.lower() == "skip":
            return None
        clip_dir = str(prompt_fn("  MatFuse CLIP directory", default="")).strip()
        py = str(prompt_fn("  MatFuse python.exe", default="")).strip()
        return {"model_dir": model_dir, "clip_dir": clip_dir, "python_exe": py}
    if spec.stage_id == "freesound":
        token_file = str(prompt_fn(
            f"  {spec.prompt_hint} (or 'skip')",
            default=str(default_settings_dir() / "freesound_token.json"),
        )).strip()
        if not token_file or token_file.lower() == "skip":
            return None
        basis = str(prompt_fn(
            "  Freesound API terms basis",
            type=click.Choice(["non_commercial", "commercial_licence"], case_sensitive=False),
            default="non_commercial",
        )).strip()
        return {"token_file": token_file, "api_terms_basis": basis}
    value = str(prompt_fn(f"  {spec.prompt_hint} (or 'skip')", default="")).strip()
    if not value or value.lower() == "skip":
        return None
    return value
