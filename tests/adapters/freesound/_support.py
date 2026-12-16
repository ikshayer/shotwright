"""Shared test support for the Freesound tests, written from AUDIO_SOURCES_CONTRACT.md only.

Everything here is fake or generated at run time: no network, no real secrets, no
checked-in audio. Fake tokens live in a ``tmp_path`` token file under a monkeypatched
``Path.home()``.

ASSUMED where the contract is silent (each is reported to the parent):
  * ``opener(request, timeout=...)`` returns a response with ``status``, ``headers``,
    ``read(size)`` and the context-manager protocol, exactly as the existing
    ``AssetHTTP`` opener does;
  * the OAuth ``post`` seam is given a URL (or a urllib ``Request``) and form data and
    returns a response-like object. ``OAuthResponse`` below satisfies several plausible
    shapes at once (dict, ``.status``, ``.headers``, ``.read()``, ``.json()``).
"""

from __future__ import annotations

import io
import json
import shutil
import socket
import struct
import subprocess
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest

from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings

FAKE_CLIENT_ID = "fake-client-id-0000"
FAKE_CLIENT_SECRET = "fake-client-secret-0000"
ACCESS_TOKEN = "FAKE-ACCESS-TOKEN-aaaa1111"
REFRESH_TOKEN = "FAKE-REFRESH-TOKEN-bbbb2222"
NEW_ACCESS_TOKEN = "FAKE-NEW-ACCESS-TOKEN-cccc3333"
NEW_REFRESH_TOKEN = "FAKE-NEW-REFRESH-TOKEN-dddd4444"
SIGNED_QUERY = "Expires=1999999999&Signature=SIGNED-URL-SECRET-eeee5555"
NOW = 1_800_000_000.0

TOKEN_URL = "https://freesound.org/apiv2/oauth2/access_token/"
AUTHORIZE_URL = "https://freesound.org/apiv2/oauth2/authorize/"

CC0_URL_HTTP = "http://creativecommons.org/publicdomain/zero/1.0/"
CC0_URL_HTTPS = "https://creativecommons.org/publicdomain/zero/1.0/"
BY4_URL_HTTPS = "https://creativecommons.org/licenses/by/4.0/"
BY4_URL_HTTP = "http://creativecommons.org/licenses/by/4.0/"
BY3_URL_HTTP = "http://creativecommons.org/licenses/by/3.0/"
BY3_URL_HTTPS = "https://creativecommons.org/licenses/by/3.0/"

FFMPEG = shutil.which("ffmpeg")
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="FFmpeg is not on PATH")


def _locate(name: str, *modules: str) -> Any:
    """Import ``name`` from the package or its submodules; the contract does not say which."""
    import importlib

    for module_name in ("orchestrator.adapters.freesound", *modules):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        if hasattr(module, name):
            return getattr(module, name)
    raise ImportError(f"{name} is not exported by orchestrator.adapters.freesound")


def freesound_http_cls() -> Any:
    return _locate("FreesoundHTTP", "orchestrator.adapters.freesound.http")


def freesound_tokens_cls() -> Any:
    return _locate("FreesoundTokens", "orchestrator.adapters.freesound.oauth")


def begin_login() -> Any:
    return _locate("begin_login", "orchestrator.adapters.freesound.oauth")


def complete_login() -> Any:
    return _locate("complete_login", "orchestrator.adapters.freesound.oauth")


def configuration_error_cls() -> Any:
    return _locate("FreesoundConfigurationError", "orchestrator.adapters.freesound.models")


def models() -> Any:
    import importlib

    return importlib.import_module("orchestrator.adapters.freesound.models")


# --------------------------------------------------------------------------- environment


def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any real socket use a loud failure (not an OSError an implementation could catch)."""

    real_connect = socket.socket.connect

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a test reached the real network")

    def connect(sock: socket.socket, address: object) -> None:
        # asyncio's self-pipe (and so TestClient) connects over loopback; everything else
        # is a real network attempt.
        if isinstance(address, tuple) and address and address[0] in {"127.0.0.1", "::1"}:
            return real_connect(sock, address)
        refuse()

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse)


@dataclass
class Env:
    settings: Settings
    home: Path
    token_file: Path
    project_root: Path


def make_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    freesound: dict[str, Any] | None = None,
    home: Path | None = None,
    **settings_kwargs: Any,
) -> Env:
    """Settings with Freesound enabled, a fake home and fake credentials in the environment."""
    if home is None:
        home = tmp_path / "home"
        (home / ".freesound").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("TEST_FS_CLIENT_ID", FAKE_CLIENT_ID)
    monkeypatch.setenv("TEST_FS_CLIENT_SECRET", FAKE_CLIENT_SECRET)
    block_network(monkeypatch)
    project_root = tmp_path / "project"
    project_root.mkdir(exist_ok=True)
    token_file = home / ".freesound" / "token.json"
    section = {
        "enabled": True,
        "api_terms_basis": "non_commercial",
        "token_file": token_file,
        **(freesound or {}),
    }
    settings = Settings(
        project_root=project_root,
        credentials={
            "freesound_client_id": "TEST_FS_CLIENT_ID",
            "freesound_client_secret": "TEST_FS_CLIENT_SECRET",
        },
        freesound=section,
        **settings_kwargs,
    )
    return Env(settings, home, token_file, project_root)


def write_token_file(
    path: Path,
    *,
    expires_at: float = NOW + 86_400,
    access_token: str = ACCESS_TOKEN,
    refresh_token: str = REFRESH_TOKEN,
) -> None:
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": expires_at,
            "scope": "read write",
        }),
        encoding="utf-8",
    )


def error_chain_text(exc: BaseException) -> str:
    """Every message and repr reachable from an exception, for secret-leak assertions."""
    seen: list[str] = []
    node: BaseException | None = exc
    while node is not None and len(seen) < 12:
        seen.append(f"{node!s} {node!r} {getattr(node, 'args', '')!r}")
        node = node.__cause__ or node.__context__
    return "\n".join(seen)


# --------------------------------------------------------------------------- fake HTTP


class FakeResponse:
    """A urllib-style response: status, headers, chunked read, context manager."""

    def __init__(
        self,
        status: int = 200,
        *,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        url: str = "",
    ) -> None:
        self.status = status
        self.code = status
        self.headers = headers or {}
        self.url = url
        self._stream = io.BytesIO(body)
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        block = self._stream.read(size)
        self.bytes_read += len(block)
        return block

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self.headers.get(name, default)

    def info(self) -> dict[str, str]:
        return self.headers

    def close(self) -> None:
        return None

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class EndlessResponse(FakeResponse):
    """A body that never ends, so a byte cap must be enforced while streaming."""

    def __init__(self, headers: dict[str, str] | None = None, chunk: int = 8192) -> None:
        super().__init__(200, headers=headers)
        self._chunk = chunk

    def read(self, size: int = -1) -> bytes:
        count = self._chunk if size is None or size < 0 else min(size, self._chunk)
        self.bytes_read += count
        return b"\x00" * count


def redirect(location: str, status: int = 302) -> FakeResponse:
    return FakeResponse(status, headers={"Location": location})


class ScriptedOpener:
    """``opener(request, timeout=...)`` replaying a script of responses or exceptions."""

    def __init__(self, *script: FakeResponse | BaseException) -> None:
        self.script = list(script)
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> Any:
        self.requests.append(request)
        if not self.script:
            raise AssertionError(f"unexpected extra request to {request.full_url}")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def header_of(request: urllib.request.Request, name: str) -> str | None:
    for source in (request.headers, getattr(request, "unredirected_hdrs", {})):
        for key, value in source.items():
            if key.lower() == name.lower():
                return value
    return None


def http_error(url: str, status: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, status, "status", {}, io.BytesIO(body))  # type: ignore


# --------------------------------------------------------------------------- fake OAuth post


class OAuthResponse(dict):
    """Satisfies dict, urllib-response and requests-style consumers at once."""

    def __init__(
        self,
        status: int = 200,
        payload: dict[str, Any] | None = None,
        *,
        raw: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(payload or {})
        self.status = status
        self.status_code = status
        self.code = status
        self.headers = headers or {}
        self.content = raw if raw is not None else json.dumps(payload or {}).encode()
        self._stream = io.BytesIO(self.content)

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", "replace")

    def json(self) -> dict[str, Any]:
        return json.loads(self.content)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def close(self) -> None:
        return None

    def __enter__(self) -> OAuthResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def token_payload(
    access: str = NEW_ACCESS_TOKEN, refresh: str = NEW_REFRESH_TOKEN, expires_in: int = 86_400
) -> dict[str, Any]:
    return {
        "access_token": access,
        "refresh_token": refresh,
        "expires_in": expires_in,
        "scope": "read write",
        "token_type": "Bearer",
    }


class FakePost:
    """Records OAuth POSTs (url and decoded form fields) and replays responses."""

    def __init__(self, *responses: OAuthResponse | BaseException) -> None:
        self.responses = list(responses) or [OAuthResponse(200, token_payload())]
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> OAuthResponse:
        first = args[0] if args else kwargs.get("url", kwargs.get("request"))
        if hasattr(first, "full_url"):
            url, raw = first.full_url, first.data
        else:
            url = first
            raw = args[1] if len(args) > 1 else next(
                (kwargs[k] for k in ("data", "fields", "body", "form") if k in kwargs), None
            )
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if isinstance(raw, str):
            data = {k: v[0] for k, v in parse_qs(raw).items()}
        else:
            data = {str(k): str(v) for k, v in dict(raw or {}).items()}
        self.calls.append((str(url), data))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, BaseException):
            raise item
        return item


# --------------------------------------------------------------------------- audio fixtures


def make_wav_bytes(
    *, rate: int = 22050, channels: int = 1, sampwidth: int = 2, seconds: float = 0.25
) -> bytes:
    """A deterministic non-silent PCM WAV (8-bit unsigned, 16-bit signed) via stdlib wave."""
    frames = int(rate * seconds)
    out = bytearray()
    for index in range(frames):
        for channel in range(channels):
            level = ((index * 37 + channel * 11) % 200) - 100
            if sampwidth == 1:
                out += struct.pack("<B", 128 + level)
            elif sampwidth == 2:
                out += struct.pack("<h", level * 120)
            else:
                raise ValueError("stdlib wave fixtures are 8 or 16 bit; use ffmpeg_convert")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sampwidth)
        writer.setframerate(rate)
        writer.writeframes(bytes(out))
    return buffer.getvalue()


def ffmpeg_convert(source_wav: bytes, tmp_dir: Path, *, codec: str, suffix: str) -> bytes:
    """Re-encode a generated WAV with FFmpeg into FLAC, 24-bit PCM, float PCM and so on."""
    assert FFMPEG is not None
    source = tmp_dir / "fixture-in.wav"
    target = tmp_dir / f"fixture-out{suffix}"
    source.write_bytes(source_wav)
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", str(source), "-c:a", codec, str(target)],
        check=True, capture_output=True,
    )
    return target.read_bytes()


@dataclass(frozen=True)
class WavFacts:
    format_tag: int
    channels: int
    rate: int
    bits: int
    data: bytes
    riff_size_ok: bool

    @property
    def frames(self) -> int:
        return len(self.data) // (self.channels * self.bits // 8)

    @property
    def duration(self) -> float:
        return self.frames / self.rate


def parse_wav(data: bytes) -> WavFacts:
    """Independent RIFF/WAVE parser (no wave module, so 24-bit extensible files parse too)."""
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE", "not RIFF/WAVE"
    riff_size_ok = struct.unpack_from("<I", data, 4)[0] == len(data) - 8
    offset, fmt, payload = 12, None, None
    while offset + 8 <= len(data):
        chunk_id = data[offset:offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        body = data[offset + 8:offset + 8 + size]
        if chunk_id == b"fmt ":
            tag, channels, rate, _brate, _align, bits = struct.unpack_from("<HHIIHH", body)
            if tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the tag
                tag = struct.unpack_from("<H", body, 24)[0]
            fmt = (tag, channels, rate, bits)
        elif chunk_id == b"data":
            payload = body
        offset += 8 + size + (size & 1)
    assert fmt is not None and payload is not None, "fmt or data chunk missing"
    return WavFacts(fmt[0], fmt[1], fmt[2], fmt[3], payload, riff_size_ok)


# --------------------------------------------------------------------------- Freesound payloads


def sound_meta(
    sound_id: int = 1234,
    *,
    license_url: str = BY4_URL_HTTPS,
    name: str = "Rain on roof",
    username: str = "rainman",
    original_type: str = "wav",
    samplerate: float = 22050.0,
    channels: int = 1,
    bitdepth: int | None = 16,
    duration: float = 0.25,
    filesize: int = 22_094,
) -> dict[str, Any]:
    return {
        "id": sound_id,
        "name": name,
        "username": username,
        "license": license_url,
        "url": f"https://freesound.org/people/{username}/sounds/{sound_id}/",
        "type": original_type,
        "samplerate": samplerate,
        "channels": channels,
        "bitdepth": bitdepth,
        "duration": duration,
        "filesize": filesize,
        "previews": {
            "preview-hq-mp3": f"https://cdn.freesound.org/previews/1/{sound_id}_1-hq.mp3",
            "preview-hq-ogg": f"https://cdn.freesound.org/previews/1/{sound_id}_1-hq.ogg",
            "preview-lq-mp3": f"https://cdn.freesound.org/previews/1/{sound_id}_1-lq.mp3",
            "preview-lq-ogg": f"https://cdn.freesound.org/previews/1/{sound_id}_1-lq.ogg",
        },
    }


class FakeFreesound:
    """The service-level ``http=`` seam: ``get_json(path, params)`` and ``get_original``."""

    def __init__(
        self,
        sounds: list[dict[str, Any]] | None = None,
        originals: dict[int, tuple[bytes, str]] | None = None,
        *,
        search_payload: dict[str, Any] | None = None,
    ) -> None:
        self.sounds = {item["id"]: item for item in (sounds or [])}
        self.originals = originals or {}
        self.search_payload = search_payload
        self.json_calls: list[tuple[str, dict[str, Any]]] = []
        self.original_calls: list[tuple[int, int]] = []

    @property
    def search_calls(self) -> list[dict[str, Any]]:
        return [params for path, params in self.json_calls if "search/text" in path]

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.json_calls.append((path, dict(params or {})))
        if "search/text" in path:
            if self.search_payload is not None:
                return self.search_payload
            results = list(self.sounds.values())
            return {"count": len(results), "next": None, "previous": None, "results": results}
        import re

        match = re.search(r"sounds/(\d+)", path)
        if match and int(match.group(1)) in self.sounds:
            return dict(self.sounds[int(match.group(1))])
        raise AssertionError(f"unexpected metadata request: {path}")

    def get_original(self, sound_id: int, *, max_bytes: int) -> tuple[bytes, str]:
        self.original_calls.append((sound_id, max_bytes))
        data, ext = self.originals[sound_id]
        assert len(data) <= max_bytes, "fixture itself exceeds the requested cap"
        return data, ext


def project_store(settings: Settings) -> Any:
    from orchestrator.domain.entities import Project
    from orchestrator.store.json_store import ProjectStore

    root = ProjectRoot(settings.project_root)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="freesound tests", output_profile="dvr-2005"), expected_version=0)
    return store


def project_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }
