"""Contract tests for pinned-weight installation in ``shotwright setup``.

All destinations are under ``tmp_path`` and every HTTP request is mocked.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import namedtuple
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from click.testing import CliRunner

import orchestrator.adapters.comfyui.profiles as profiles
import orchestrator.api.cli as cli
import orchestrator.platform.doctor as doctor
import orchestrator.platform.setup as setup_mod
import orchestrator.service.stable_audio as stable_audio_service
from orchestrator.platform.loopback_token import TOKEN_ENV
from orchestrator.platform.settings import Settings, resolve_settings

_LOOPBACK_TOKEN = "test-loopback-token-" + "a" * 48
_HF_TOKEN = "HF_TEST_SECRET_6db650f0e6"


class _Response:
    def __init__(self, data: bytes) -> None:
        self._stream = io.BytesIO(data)
        self.status = 200
        self.headers: dict[str, str] = {}

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        self._stream.close()


class _Backend:
    def get_user_env(self, _name: str) -> str | None:
        return None

    def set_user_env(self, _name: str, _value: str) -> str | None:
        return None


def _isolate_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stage: str
) -> tuple[Path, Path, Path, Path]:
    """Use one temporary settings file, project root, weight root, and stage."""
    settings_path = tmp_path / "settings" / "settings.toml"
    project_root = tmp_path / "projects"
    weights_root = tmp_path / "weights"
    comfy_root = tmp_path / "comfyui"
    (comfy_root / "python_embeded").mkdir(parents=True)
    (comfy_root / "python_embeded" / "python.exe").write_bytes(b"test runtime")
    project_root.mkdir(parents=True)
    settings = Settings(
        project_root=project_root,
        binaries={
            "blender_exe": tmp_path / "missing-blender.exe",
            "ffmpeg_exe": tmp_path / "missing-ffmpeg.exe",
            "ntsc_pipe_exe": tmp_path / "missing-ntsc-pipe.exe",
            "comfyui_root": comfy_root,
        },
        image_models={"weights_dir": weights_root, "default_profile": "z_image"},
    )
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(setup_mod.dump_settings_toml(settings), encoding="utf-8")

    monkeypatch.setenv(TOKEN_ENV, _LOOPBACK_TOKEN)
    monkeypatch.setenv("HF_TOKEN", _HF_TOKEN)
    monkeypatch.setattr(setup_mod, "STAGE_REGISTRY", (setup_mod.STAGE_BY_ID[stage],))
    monkeypatch.setattr(
        setup_mod.doctor, "run_doctor",
        lambda *_args, **_kwargs: {"status": "ok", "checks": []},
    )
    monkeypatch.setattr(setup_mod, "_common_comfyui_candidates", lambda *_a, **_kw: [])
    monkeypatch.setattr(setup_mod, "_WINDOWS_WEIGHTS_FALLBACKS", ())
    monkeypatch.setattr(setup_mod, "_POSIX_WEIGHTS_FALLBACKS", ())
    return settings_path, project_root, weights_root, comfy_root


def _replace_image_pin(
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
    *,
    source: str = "https://github.com/example/model/blob/revision/model.safetensors",
    expected_size: int | None = None,
    expected_sha: str | None = None,
) -> profiles.PinSpec:
    pin = profiles.PinSpec(
        role="diffusion",
        category="diffusion_models",
        file_name="model.safetensors",
        sha256=expected_sha or hashlib.sha256(data).hexdigest(),
        source=source,
        license_id="Apache-2.0",
        bytes=len(data) if expected_size is None else expected_size,
    )
    image_profile = profiles.PROFILES["z_image"].model_copy(update={"pins": (pin,)})
    patched = {**profiles.PROFILES, "z_image": image_profile, "z_image_realgen": image_profile}
    monkeypatch.setattr(setup_mod, "PROFILES", patched)
    monkeypatch.setattr(doctor, "PROFILES", patched)
    return pin


def _answers(tmp_path: Path, stage: str, *licences: str) -> Path:
    answers_path = tmp_path / "answers.json"
    answers_path.write_text(json.dumps({
        "project_root": str(tmp_path / "projects"),
        "stages": {stage: "install"},
        "accept_licences": list(licences),
    }), encoding="utf-8")
    return answers_path


def _mock_http(
    monkeypatch: pytest.MonkeyPatch,
    callback: Callable[[Any], _Response],
) -> list[str]:
    urls: list[str] = []

    def open_request(request: Any, *_args: Any, **_kwargs: Any) -> _Response:
        url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
        urls.append(url)
        return callback(request)

    class _Opener:
        def open(self, request: Any, *args: Any, **kwargs: Any) -> _Response:
            return open_request(request, *args, **kwargs)

    opener = _Opener()
    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a, **_kw: opener)
    # Cover either urllib.request.urlopen or a direct import from urllib.request.
    monkeypatch.setattr(setup_mod, "urlopen", open_request, raising=False)
    monkeypatch.setattr(setup_mod, "build_opener", lambda *_a, **_kw: opener, raising=False)
    return urls


def _header(request: Any, name: str) -> str | None:
    if isinstance(request, urllib.request.Request):
        return request.get_header(name) or request.get_header(name.title())
    headers = getattr(request, "headers", {})
    return headers.get(name) or headers.get(name.title()) if isinstance(headers, dict) else None


def test_answers_file_acceptance_installs_and_found_verifies_a_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = b"small verified model"
    pin = _replace_image_pin(
        monkeypatch, data,
        source="https://huggingface.co/Comfy-Org/Z-Image/blob/abc123/diffusion_models/model.safetensors",
    )
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    answers_path = _answers(tmp_path, "comfyui", "apache-2.0")
    seen: list[tuple[str, str | None]] = []

    def respond(request: Any) -> _Response:
        url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
        seen.append((urllib.parse.urlsplit(url).hostname or "", _header(request, "Authorization")))
        return _Response(data)

    urls = _mock_http(monkeypatch, respond)
    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers_path, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False,
    )

    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert summary["stages"][0]["status"] == "pointed"
    assert urls == ["https://huggingface.co/Comfy-Org/Z-Image/resolve/abc123/diffusion_models/model.safetensors"]
    # This fixture is anonymous, so the available HF_TOKEN is not attached.
    assert seen == [("huggingface.co", None)]
    configured = resolve_settings(settings_path, verify_paths=False).settings
    installed = weights_root / "diffusion_models" / pin.file_name
    assert installed.read_bytes() == data
    found = setup_mod.STAGE_BY_ID["comfyui"].validate_fn(
        setup_mod.SetupContext(settings=configured, repo_root=tmp_path, run_probes=False),
        {"comfyui_root": configured.binaries.comfyui_root, "weights_dir": configured.image_models.weights_dir},
    )
    assert found.ok is True


def test_interactive_install_shows_terms_before_yes_and_downloads_after_acceptance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = b"interactive fixture"
    pin = _replace_image_pin(monkeypatch, data)
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    echoed: list[str] = []
    heard_headers: list[tuple[str, str | None]] = []

    def respond(request: Any) -> _Response:
        url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
        heard_headers.append((urllib.parse.urlsplit(url).hostname or "", _header(request, "Authorization")))
        return _Response(data)

    urls = _mock_http(monkeypatch, respond)
    prompt_calls: list[tuple[str, Any]] = []

    def prompt(message: str, **kwargs: Any) -> Any:
        prompt_calls.append((message, kwargs.get("type")))
        if message.startswith("  Choice for comfyui"):
            return "install"
        if kwargs.get("type") is bool:
            # The complete licence/source/size/free-space summary must already be visible.
            before_accept = "\n".join(echoed).lower()
            assert "apache-2.0" in before_accept
            assert "model.safetensors" in before_accept
            assert str(len(data)) in before_accept
            assert "github.com/example/model" in before_accept
            assert "anonymous" in before_accept
            assert "free" in before_accept or "space" in before_accept
            return True
        raise AssertionError(f"unexpected prompt: {message}")

    code, _summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=False, env_backend=_Backend(), repo_root=tmp_path / "empty-repo",
        run_probes=False, prompt_fn=prompt, echo=echoed.append,
    )
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert any(kind is bool for _message, kind in prompt_calls)
    assert len(urls) == 1
    assert heard_headers == [("github.com", None)]
    assert (weights_root / "diffusion_models" / pin.file_name).read_bytes() == data


def test_interactive_install_no_answer_refuses_before_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = b"declined fixture"
    pin = _replace_image_pin(monkeypatch, data)
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    urls = _mock_http(monkeypatch, lambda _request: pytest.fail("declining must precede HTTP"))

    def prompt(message: str, **kwargs: Any) -> Any:
        if message.startswith("  Choice for comfyui"):
            return "install"
        if kwargs.get("type") is bool:
            return False
        raise AssertionError(f"unexpected prompt: {message}")

    setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root, non_interactive=False,
        env_backend=_Backend(), repo_root=tmp_path / "empty-repo", run_probes=False,
        prompt_fn=prompt,
    )
    assert urls == []
    assert not (weights_root / "diffusion_models" / pin.file_name).exists()


def test_noninteractive_missing_licence_acceptance_has_failure_exit_and_no_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _replace_image_pin(monkeypatch, b"needs acceptance")
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    urls = _mock_http(monkeypatch, lambda _request: pytest.fail("licence refusal must precede HTTP"))
    result = CliRunner().invoke(cli.app, [
        "setup", "--non-interactive", "--settings", str(settings_path),
        "--project-root", str(project_root), "--stage", "comfyui=install",
        "--accept-found", "--json",
    ])
    assert result.exit_code == setup_mod.SETUP_EXIT_FAILED
    assert "apache-2.0" in result.output.lower()
    assert "--accept-licence" in result.output
    assert urls == []
    assert not list(weights_root.rglob("*"))


@pytest.mark.parametrize(
    ("downloaded", "expected_size", "expected_sha"),
    [
        (b"short", len(b"valid-data"), hashlib.sha256(b"valid-data").hexdigest()),
        (b"wrong-hash", len(b"wrong-hash"), hashlib.sha256(b"other-data").hexdigest()),
    ],
)
def test_size_or_sha_mismatch_leaves_no_final_or_partial_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    downloaded: bytes,
    expected_size: int,
    expected_sha: str,
) -> None:
    pin = _replace_image_pin(
        monkeypatch, b"valid-data", expected_size=expected_size, expected_sha=expected_sha,
    )
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    answers = _answers(tmp_path, "comfyui", "apache-2.0")
    _mock_http(monkeypatch, lambda _request: _Response(downloaded))
    with pytest.raises((ValueError, RuntimeError), match="model.safetensors"):
        setup_mod.run_setup(
            settings_path=settings_path, project_root=project_root,
            non_interactive=True, answers_path=answers, env_backend=_Backend(),
            repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
        )
    assert not (weights_root / "diffusion_models" / pin.file_name).exists()
    assert [path for path in weights_root.rglob("*") if path.is_file()] == []


def test_interrupted_download_cleans_partial_file_and_names_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pin = _replace_image_pin(monkeypatch, b"complete download")
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    answers = _answers(tmp_path, "comfyui", "apache-2.0")

    class _Interrupted:
        status = 200
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self.reads = 0

        def read(self, _size: int = -1) -> bytes:
            self.reads += 1
            if self.reads == 1:
                return b"partial"
            raise ConnectionResetError("fixture connection interruption")

        def __enter__(self) -> _Interrupted:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    _mock_http(monkeypatch, lambda _request: _Interrupted())  # type: ignore[arg-type]
    with pytest.raises((ValueError, RuntimeError), match="model.safetensors"):
        setup_mod.run_setup(
            settings_path=settings_path, project_root=project_root,
            non_interactive=True, answers_path=answers, env_backend=_Backend(),
            repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
        )
    assert not (weights_root / "diffusion_models" / pin.file_name).exists()
    assert [path for path in weights_root.rglob("*") if path.is_file()] == []


def test_free_space_refusal_precedes_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _replace_image_pin(monkeypatch, b"requires space")
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    answers = _answers(tmp_path, "comfyui", "apache-2.0")
    urls = _mock_http(monkeypatch, lambda _request: pytest.fail("free-space refusal must precede HTTP"))
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(setup_mod.shutil, "disk_usage", lambda _path: Usage(100, 99, 1))
    with pytest.raises((ValueError, RuntimeError), match="space|free"):
        setup_mod.run_setup(
            settings_path=settings_path, project_root=project_root,
            non_interactive=True, answers_path=answers, env_backend=_Backend(),
            repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
        )
    assert urls == []
    assert not weights_root.exists() or [path for path in weights_root.rglob("*") if path.is_file()] == []


def test_verified_existing_file_is_reused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = b"already installed"
    pin = _replace_image_pin(monkeypatch, data)
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    destination = weights_root / "diffusion_models" / pin.file_name
    destination.parent.mkdir(parents=True)
    destination.write_bytes(data)
    answers = _answers(tmp_path, "comfyui", "apache-2.0")
    urls = _mock_http(monkeypatch, lambda _request: pytest.fail("verified file must be reused"))
    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
    )
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert summary["stages"][0]["status"] == "pointed"
    assert urls == []
    assert destination.read_bytes() == data


def test_hf_token_only_authenticates_huggingface_and_never_enters_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _isolate_setup(monkeypatch, tmp_path, "stable_audio")
    original = setup_mod.STABLE_AUDIO_PINS
    payloads = (b"small checkpoint", b"small encoder")
    pins = tuple(
        pin.model_copy(update={"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        for pin, data in zip(original, payloads)
    )
    monkeypatch.setattr(setup_mod, "STABLE_AUDIO_PINS", pins)
    monkeypatch.setattr(stable_audio_service, "STABLE_AUDIO_PINS", pins)
    settings_path = tmp_path / "settings" / "settings.toml"
    loaded = resolve_settings(settings_path, verify_paths=False).settings
    # Add explicit reservations to preserve setup's normal enable rules; no values are invented.
    audio = loaded.stable_audio.model_copy(update={
        "required_vram_gb": 1.0, "required_ram_gb": 1.0, "required_disk_gb": 1.0,
    })
    configured = loaded.model_copy(update={"stable_audio": audio})
    settings_path.write_text(setup_mod.dump_settings_toml(configured), encoding="utf-8")
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    data_by_name = {pin.file_name: data for pin, data in zip(pins, payloads)}
    requests: list[tuple[str, str | None]] = []

    def respond(request: Any) -> _Response:
        url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
        host = urllib.parse.urlsplit(url).hostname or ""
        requests.append((host, _header(request, "Authorization")))
        return _Response(data_by_name[Path(urllib.parse.urlsplit(url).path).name])

    _mock_http(monkeypatch, respond)
    output: list[str] = []
    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=configured.project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=output.append,
    )
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert summary["stages"][0]["status"] == "pointed"
    assert requests and all(host == "huggingface.co" for host, _header_value in requests)
    assert all(value == f"Bearer {_HF_TOKEN}" for _host, value in requests)
    assert _HF_TOKEN not in settings_path.read_text(encoding="utf-8")
    assert _HF_TOKEN not in json.dumps(summary)
    assert _HF_TOKEN not in "\n".join(output)
    assert _HF_TOKEN not in caplog.text


def test_no_hf_token_or_401_refuses_with_access_instructions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_setup(monkeypatch, tmp_path, "stable_audio")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    urls = _mock_http(
        monkeypatch,
        lambda request: (_ for _ in ()).throw(urllib.error.HTTPError(
            request.full_url, 401, "unauthenticated fixture", {}, io.BytesIO(b"body")
        )),
    )
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    with pytest.raises((ValueError, RuntimeError)) as raised:
        setup_mod.run_setup(
            settings_path=tmp_path / "settings" / "settings.toml",
            project_root=tmp_path / "projects", non_interactive=True,
            answers_path=answers, env_backend=_Backend(), repo_root=tmp_path / "empty-repo",
            run_probes=False, echo=lambda _line: None,
        )
    message = str(raised.value).lower()
    assert "hf_token" in message
    assert "request access" in message or "request" in message
    assert "comfy-org/stable-audio" in message
    # An implementation may refuse locally before a request, or surface a mocked 401.
    assert len(urls) <= len(setup_mod.STABLE_AUDIO_PINS)


def test_setup_status_exposes_installable_stages_and_install_step_for_missing_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _replace_image_pin(monkeypatch, b"missing weight")
    settings_path, _project, _weights, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    _mock_http(monkeypatch, lambda _request: pytest.fail("setup_status must never download"))
    settings = resolve_settings(settings_path, verify_paths=False).settings
    rows = {row["stage"]: row for row in setup_mod.get_setup_status(settings, repo_root=tmp_path)["stages"]}
    assert {name for name, spec in setup_mod.STAGE_BY_ID.items() if spec.installable} == {
        "comfyui", "stable_audio", "trellis", "matfuse",
    }
    assert rows["comfyui"]["installable"] is True
    assert "shotwright setup" in rows["comfyui"]["next_step"].lower()
    assert "install" in rows["comfyui"]["next_step"].lower()


def test_bria_pin_source_and_license_contract_text() -> None:
    assert profiles.TRELLIS_BRIA_PIN.source == (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx"
    )
    root = Path(__file__).resolve().parents[2]
    contract = (root / "orchestrator" / "adapters" / "PROP_GENERATION_CONTRACT.md").read_text(encoding="utf-8")
    assert "CC BY-NC 4.0" in contract
    assert "DINOv3" in contract and "custom" in contract.lower()
    assert "licence not stated by the source" in contract.lower()
    assert "not recorded" not in contract.lower()


@pytest.mark.parametrize("filename, expected_size", [
    ("z_image_int8_convrot.safetensors", 6_201_001_296),
    ("qwen_3_4b.safetensors", 8_044_982_048),
    ("ae.safetensors", 335_304_388),
    ("realgen_v2.safetensors", 317_598_656),
])
def test_image_pin_sizes_are_recorded_for_download_preflight(filename: str, expected_size: int) -> None:
    pins = [pin for profile in profiles.PROFILES.values() for pin in profile.pins]
    pin = next(pin for pin in pins if pin.file_name == filename)
    assert pin.bytes == expected_size
    assert pin.bytes is not None


@pytest.mark.parametrize("status_code", [401, 403])
def test_huggingface_unauthorized_response_gives_access_instructions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status_code: int
) -> None:
    _isolate_setup(monkeypatch, tmp_path, "stable_audio")
    original = setup_mod.STABLE_AUDIO_PINS
    payloads = (b"tiny checkpoint", b"tiny encoder")
    pins = tuple(
        pin.model_copy(update={"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        for pin, data in zip(original, payloads)
    )
    monkeypatch.setattr(setup_mod, "STABLE_AUDIO_PINS", pins)
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    urls = _mock_http(
        monkeypatch,
        lambda request: (_ for _ in ()).throw(urllib.error.HTTPError(
            request.full_url, status_code, "unauthorized fixture", {}, io.BytesIO(b"body")
        )),
    )
    with pytest.raises((ValueError, RuntimeError)) as raised:
        setup_mod.run_setup(
            settings_path=tmp_path / "settings" / "settings.toml",
            project_root=tmp_path / "projects", non_interactive=True,
            answers_path=answers, env_backend=_Backend(), repo_root=tmp_path / "empty-repo",
            run_probes=False, echo=lambda _line: None,
        )
    message = str(raised.value).lower()
    assert "hf_token" in message
    assert "request access" in message or "request" in message
    assert "comfy-org/stable-audio" in message
    assert len(urls) == 1


def test_hf_token_from_transport_exception_is_not_exposed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _isolate_setup(monkeypatch, tmp_path, "stable_audio")
    original = setup_mod.STABLE_AUDIO_PINS
    payloads = (b"tiny checkpoint", b"tiny encoder")
    pins = tuple(
        pin.model_copy(update={"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        for pin, data in zip(original, payloads)
    )
    monkeypatch.setattr(setup_mod, "STABLE_AUDIO_PINS", pins)
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    output: list[str] = []
    _mock_http(
        monkeypatch,
        lambda _request: (_ for _ in ()).throw(OSError(_HF_TOKEN)),
    )
    with pytest.raises((ValueError, RuntimeError)) as raised:
        setup_mod.run_setup(
            settings_path=tmp_path / "settings" / "settings.toml",
            project_root=tmp_path / "projects", non_interactive=True,
            answers_path=answers, env_backend=_Backend(), repo_root=tmp_path / "empty-repo",
            run_probes=False, echo=output.append,
        )
    assert _HF_TOKEN not in str(raised.value)
    assert _HF_TOKEN not in "\n".join(output)
    assert _HF_TOKEN not in caplog.text
    assert _HF_TOKEN not in (tmp_path / "settings" / "settings.toml").read_text(encoding="utf-8")

def test_install_keeps_weights_missing_runtime_not_ready_and_names_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = b"weights without runtime"
    pin = _replace_image_pin(monkeypatch, data)
    settings_path, project_root, weights_root, comfy_root = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    (comfy_root / "python_embeded" / "python.exe").unlink()
    answers = _answers(tmp_path, "comfyui", "apache-2.0")
    _mock_http(monkeypatch, lambda _request: _Response(data))
    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
    )
    row = summary["stages"][0]
    assert code == setup_mod.SETUP_EXIT_INCOMPLETE
    assert row["status"] != "ready"
    assert "runtime" in (row.get("detail", "") + " " + row["next_action"]).lower()
    assert (weights_root / "diffusion_models" / pin.file_name).read_bytes() == data


def test_cli_repeatable_accept_licence_flag_installs_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = b"cli accepted fixture"
    pin = _replace_image_pin(monkeypatch, data)
    settings_path, project_root, weights_root, _comfy = _isolate_setup(monkeypatch, tmp_path, "comfyui")
    _mock_http(monkeypatch, lambda _request: _Response(data))
    result = CliRunner().invoke(cli.app, [
        "setup", "--non-interactive", "--settings", str(settings_path),
        "--project-root", str(project_root), "--stage", "comfyui=install",
        "--accept-licence", "apache-2.0", "--json",
    ])
    assert result.exit_code == setup_mod.SETUP_EXIT_COMPLETE, result.output
    summary = json.loads(result.stdout)
    assert summary["stages"][0]["status"] == "pointed"
    assert (weights_root / "diffusion_models" / pin.file_name).read_bytes() == data



def _write_settings_update(settings_path: Path, **sections: Any) -> Settings:
    settings = resolve_settings(settings_path, verify_paths=False).settings
    updated = settings.model_copy(update=sections)
    settings_path.write_text(setup_mod.dump_settings_toml(updated), encoding="utf-8")
    return updated


def _fixture_weight_pin(
    label: str,
    relative_path: str,
    data: bytes,
    *,
    source: str,
    license_id: str,
) -> setup_mod.WeightPinSpec:
    return setup_mod.WeightPinSpec(
        label=label,
        relative_path=relative_path,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        source=source,
        license_id=license_id,
        access="anonymous",
    )


@pytest.mark.parametrize("runtime_present", [True, False])
def test_trellis_install_uses_pinned_destinations_and_real_status_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime_present: bool
) -> None:
    settings_path, project_root, _weights_root, comfy_root = _isolate_setup(
        monkeypatch, tmp_path, "trellis"
    )
    python_exe = comfy_root / "python_embeded" / "python.exe"
    if not runtime_present:
        python_exe.unlink()
    trellis_runtime = comfy_root / "ComfyUI"
    trellis_runtime.mkdir()
    (trellis_runtime / "main.py").write_text("# fixture", encoding="utf-8")
    for node_name in setup_mod.TRELLIS_CUSTOM_NODE_NAMES:
        (trellis_runtime / "custom_nodes" / node_name).mkdir(parents=True, exist_ok=True)

    gguf_data = b"tiny trellis gguf"
    dino_data = b"tiny dino weights"
    bria_data = b"tiny bria onnx"
    gguf = _fixture_weight_pin(
        "TRELLIS GGUF fake.gguf", "refiner/fake.gguf", gguf_data,
        source="https://huggingface.co/Aero-Ex/Trellis2-GGUF/resolve/rev/refiner/fake.gguf",
        license_id="MIT",
    )
    dino = _fixture_weight_pin(
        "TRELLIS DINOv3 fake.safetensors", "conditioning/dino/fake.safetensors", dino_data,
        source="https://huggingface.co/Aero-Ex/Trellis2-GGUF/resolve/rev/conditioning/dino/fake.safetensors",
        license_id="Meta DINOv3 License (custom)",
    )
    model_pins = [gguf, dino]
    monkeypatch.setattr(setup_mod, "_trellis_model_pins", lambda: model_pins)

    bria_artifact = replace(
        setup_mod.TRELLIS_BRIA_PIN,
        bytes=len(bria_data),
        sha256=hashlib.sha256(bria_data).hexdigest(),
    )
    bria = setup_mod.WeightPinSpec(
        label="TRELLIS BRIA ONNX",
        relative_path=bria_artifact.path,
        sha256=bria_artifact.sha256,
        bytes=bria_artifact.bytes,
        source=bria_artifact.source,
        license_id=bria_artifact.license_id,
        access=bria_artifact.access,
    )
    monkeypatch.setattr(setup_mod, "TRELLIS_BRIA_PIN", bria_artifact)
    monkeypatch.setattr(setup_mod, "_trellis_bria_pin", lambda: bria)

    settings = resolve_settings(settings_path, verify_paths=False).settings
    trellis = settings.trellis.model_copy(update={
        "comfyui_root": comfy_root,
        "python_exe": python_exe,
        "required_vram_gb": {"clutter": 1.0, "standard": 1.0, "hero": 1.0},
        "required_ram_gb": {"clutter": 1.0, "standard": 1.0, "hero": 1.0},
        "required_disk_gb": {"clutter": 1.0, "standard": 1.0, "hero": 1.0},
    })
    _write_settings_update(settings_path, trellis=trellis)
    answers = _answers(
        tmp_path, "trellis", "mit", "dinov3-meta-custom", "bria-cc-by-nc-4.0"
    )
    payloads = {
        "fake.gguf": gguf_data,
        "fake.safetensors": dino_data,
        "bria-rmbg-2.0.onnx": bria_data,
    }
    requests: list[tuple[str, str | None]] = []

    def respond(request: Any) -> _Response:
        url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
        requests.append((urllib.parse.urlsplit(url).hostname or "", _header(request, "Authorization")))
        return _Response(payloads[Path(urllib.parse.urlsplit(url).path).name])

    _mock_http(monkeypatch, respond)
    # Exercise the real doctor/status path against the tiny installed files. The doctor
    # receives the same fixture pin metadata as the setup installer.
    monkeypatch.setattr(
        doctor, "TRELLIS_GGUF_PINS",
        {gguf.relative_path: SimpleNamespace(bytes=len(gguf_data))},
    )
    monkeypatch.setattr(
        doctor, "TRELLIS_DINO_PIN",
        SimpleNamespace(path=dino.relative_path, bytes=len(dino_data)),
    )
    monkeypatch.setattr(
        doctor, "TRELLIS_BRIA_PIN",
        SimpleNamespace(bytes=len(bria_data)),
    )
    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
    )

    loaded = resolve_settings(settings_path, verify_paths=False).settings
    models_root = comfy_root / "ComfyUI" / "models" / "Trellis2"
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert summary["stages"][0]["stage"] == "trellis"
    assert loaded.trellis.enabled is True
    assert loaded.trellis.comfyui_root == comfy_root
    assert loaded.trellis.python_exe == python_exe
    assert loaded.trellis.rembg_model_path == models_root / bria.relative_path
    assert (models_root / gguf.relative_path).read_bytes() == gguf_data
    assert (models_root / dino.relative_path).read_bytes() == dino_data
    assert loaded.trellis.rembg_model_path.read_bytes() == bria_data
    assert requests and all(auth is None for _host, auth in requests)

    status = setup_mod.STAGE_BY_ID["trellis"].status_fn(
        loaded, setup_mod.SetupContext(settings=loaded, repo_root=tmp_path, run_probes=False)
    )
    if runtime_present:
        assert status.status == "ready", status.reason
    else:
        assert status.status != "ready"
        assert "runtime" in (status.reason + " " + status.next_step).lower()
        assert "pinned trellis weights are incomplete" not in status.reason.lower()

    validation = setup_mod.STAGE_BY_ID["trellis"].validate_fn(
        setup_mod.SetupContext(settings=loaded, repo_root=tmp_path, run_probes=False),
        {
            "comfyui_root": comfy_root,
            "python_exe": python_exe,
            "rembg_model_path": loaded.trellis.rembg_model_path,
        },
    )
    if runtime_present:
        assert validation.ok is True, validation.message
    else:
        assert validation.ok is False
        assert "python" in validation.message.lower() or "runtime" in validation.message.lower()


def test_matfuse_install_uses_model_and_clip_roots_and_passes_found_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings_path, project_root, weights_root, _comfy_root = _isolate_setup(
        monkeypatch, tmp_path, "matfuse"
    )
    python_exe = tmp_path / "matfuse-python.exe"
    python_exe.write_bytes(b"fixture runtime")

    model_data = b"tiny MatFuse model"
    clip_data = b"tiny CLIP model"
    model_pins = [_fixture_weight_pin(
        "fake MatFuse weight", "model.safetensors", model_data,
        source="https://huggingface.co/gvecchio/MatFuse/resolve/rev/model.safetensors",
        license_id="MIT",
    )]
    clip_pins = [_fixture_weight_pin(
        "fake CLIP weight", "clip.safetensors", clip_data,
        source="https://huggingface.co/sentence-transformers/clip-ViT-B-16/resolve/rev/clip.safetensors",
        license_id="licence not stated by the source",
    )]
    monkeypatch.setattr(setup_mod, "_matfuse_model_pins", lambda: model_pins)
    monkeypatch.setattr(setup_mod, "_matfuse_clip_pins", lambda: clip_pins)
    settings = resolve_settings(settings_path, verify_paths=False).settings
    matfuse = settings.matfuse.model_copy(update={
        "python_exe": python_exe,
        "required_vram_gb": 1.0,
        "required_ram_gb": 1.0,
        "required_disk_gb": 1.0,
    })
    _write_settings_update(settings_path, matfuse=matfuse)
    answers = _answers(tmp_path, "matfuse", "mit", "licence-not-stated")
    payloads = {"model.safetensors": model_data, "clip.safetensors": clip_data}

    def respond(request: Any) -> _Response:
        url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
        return _Response(payloads[Path(urllib.parse.urlsplit(url).path).name])

    urls = _mock_http(monkeypatch, respond)
    # Keep the real doctor check so these installed fixture weights must pass its size checks.
    monkeypatch.setattr(
        doctor, "MATFUSE_PINS",
        {model_pins[0].relative_path: SimpleNamespace(bytes=len(model_data))},
    )
    monkeypatch.setattr(
        doctor, "MATFUSE_CLIP_PINS",
        {clip_pins[0].relative_path: SimpleNamespace(bytes=len(clip_data))},
    )
    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
    )

    loaded = resolve_settings(settings_path, verify_paths=False).settings
    expected_model_root = weights_root / "matfuse"
    expected_clip_root = weights_root / "clip-ViT-B-16"
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert summary["stages"][0]["stage"] == "matfuse"
    assert loaded.matfuse.enabled is True
    assert loaded.matfuse.python_exe == python_exe
    assert loaded.matfuse.model_dir == expected_model_root
    assert loaded.matfuse.clip_dir == expected_clip_root
    assert (expected_model_root / model_pins[0].relative_path).read_bytes() == model_data
    assert (expected_clip_root / clip_pins[0].relative_path).read_bytes() == clip_data
    assert len(urls) == 2

    validation = setup_mod.STAGE_BY_ID["matfuse"].validate_fn(
        setup_mod.SetupContext(settings=loaded, repo_root=tmp_path, run_probes=False),
        {
            "python_exe": python_exe,
            "model_dir": expected_model_root,
            "clip_dir": expected_clip_root,
        },
    )
    assert validation.ok is True, validation.message


@pytest.mark.parametrize(
    ("redirect_url", "expected_authorization"),
    [
        ("https://cdn-lfs.huggingface.co/file", f"Bearer {_HF_TOKEN}"),
        ("https://example.com/file", None),
        ("http://huggingface.co/file", None),
    ],
)
def test_huggingface_redirect_handler_keeps_credentials_only_on_hf_https_hosts(
    redirect_url: str, expected_authorization: str | None
) -> None:
    request = urllib.request.Request(
        "https://huggingface.co/repo/resolve/revision/file",
        headers={"Authorization": f"Bearer {_HF_TOKEN}"},
    )
    redirected = setup_mod._SafeHuggingFaceRedirectHandler().redirect_request(
        request, None, 302, "Found", {}, redirect_url
    )
    assert redirected is not None
    assert _header(redirected, "Authorization") == expected_authorization



def _patch_stable_fixture_pins(
    monkeypatch: pytest.MonkeyPatch,
    payloads: tuple[bytes, bytes],
    *,
    access: str = "anonymous",
) -> tuple[Any, Any]:
    pins = tuple(
        pin.model_copy(update={
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "access": access,
        })
        for pin, data in zip(setup_mod.STABLE_AUDIO_PINS, payloads)
    )
    monkeypatch.setattr(setup_mod, "STABLE_AUDIO_PINS", pins)
    monkeypatch.setattr(stable_audio_service, "STABLE_AUDIO_PINS", pins)
    return pins


@pytest.mark.parametrize("case_only", [False, True])
def test_stable_audio_install_rejects_colliding_resolved_destinations_before_http(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case_only: bool
) -> None:
    if case_only and os.name != "nt":
        pytest.skip("case-insensitive destination identity is specific to Windows")
    payloads = (b"checkpoint", b"text encoder")
    pins = _patch_stable_fixture_pins(monkeypatch, payloads)
    settings_path, project_root, weights_root, _comfy = _isolate_setup(
        monkeypatch, tmp_path, "stable_audio"
    )
    checkpoint = weights_root / "same" / "Collision.bin"
    encoder = checkpoint.with_name(checkpoint.name.upper()) if case_only else checkpoint
    settings = resolve_settings(settings_path, verify_paths=False).settings
    audio = settings.stable_audio.model_copy(update={
        "checkpoint_path": checkpoint,
        "text_encoder_path": encoder,
    })
    _write_settings_update(settings_path, stable_audio=audio)
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    urls = _mock_http(monkeypatch, lambda _request: pytest.fail("destination collision must precede HTTP"))

    with pytest.raises((ValueError, RuntimeError)) as raised:
        setup_mod.run_setup(
            settings_path=settings_path, project_root=project_root,
            non_interactive=True, answers_path=answers, env_backend=_Backend(),
            repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
        )

    message = str(raised.value).lower()
    assert pins[0].file_name.lower() in message
    assert pins[1].file_name.lower() in message
    assert str(checkpoint.resolve(strict=False)).lower() in message
    assert urls == []
    assert not checkpoint.parent.exists()


def test_stable_audio_install_rechecks_complete_pin_set_before_recording_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payloads = (b"first valid checkpoint", b"second valid encoder")
    pins = _patch_stable_fixture_pins(monkeypatch, payloads)
    settings_path, project_root, weights_root, _comfy = _isolate_setup(
        monkeypatch, tmp_path, "stable_audio"
    )
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    payload_by_name = {pin.file_name: data for pin, data in zip(pins, payloads)}
    _mock_http(
        monkeypatch,
        lambda request: _Response(payload_by_name[Path(urllib.parse.urlsplit(request.full_url).path).name]),
    )
    original_download = setup_mod._download_target
    downloaded: list[Path] = []

    def download_then_tamper(target: setup_mod.InstallTarget, *, token: str | None) -> Path:
        path = original_download(target, token=token)
        downloaded.append(path)
        if len(downloaded) == 2:
            downloaded[0].write_bytes(b"changed after its individual verification")
        return path

    monkeypatch.setattr(setup_mod, "_download_target", download_then_tamper)

    with pytest.raises((ValueError, RuntimeError), match="(?i)(sha|size|bytes|verify|pinned|checkpoint|encoder)"):
        setup_mod.run_setup(
            settings_path=settings_path, project_root=project_root,
            non_interactive=True, answers_path=answers, env_backend=_Backend(),
            repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
        )

    loaded = resolve_settings(settings_path, verify_paths=False).settings
    assert len(downloaded) == 2
    assert loaded.stable_audio.checkpoint_path is None
    assert loaded.stable_audio.text_encoder_path is None


def test_keyboard_interrupt_reports_pin_and_removed_partial_then_uses_cli_interrupt_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pin = _replace_image_pin(monkeypatch, b"complete download")
    settings_path, project_root, weights_root, _comfy = _isolate_setup(
        monkeypatch, tmp_path, "comfyui"
    )

    class _Interrupted:
        status = 200
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self.reads = 0

        def read(self, _size: int = -1) -> bytes:
            self.reads += 1
            if self.reads == 1:
                return b"partial"
            raise KeyboardInterrupt()

        def __enter__(self) -> _Interrupted:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    _mock_http(monkeypatch, lambda _request: _Interrupted())  # type: ignore[arg-type]
    result = CliRunner().invoke(cli.app, [
        "setup", "--non-interactive", "--settings", str(settings_path),
        "--project-root", str(project_root), "--stage", "comfyui=install",
        "--accept-licence", "apache-2.0", "--json",
    ])

    assert result.exit_code == 1
    output = result.output.lower()
    assert pin.file_name.lower() in output
    assert "partial" in output and "removed" in output
    assert "aborted" in output
    assert not [path for path in weights_root.rglob("*") if path.is_file()]


def test_matfuse_install_without_configured_python_keeps_weights_and_reports_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_data = b"MatFuse weights without python"
    clip_data = b"CLIP weights without python"
    model_pin = _fixture_weight_pin(
        "fake MatFuse model", "model.safetensors", model_data,
        source="https://example.com/model.safetensors", license_id="MIT",
    )
    clip_pin = _fixture_weight_pin(
        "fake CLIP model", "clip.safetensors", clip_data,
        source="https://example.com/clip.safetensors", license_id="licence not stated by the source",
    )
    monkeypatch.setattr(setup_mod, "_matfuse_model_pins", lambda: [model_pin])
    monkeypatch.setattr(setup_mod, "_matfuse_clip_pins", lambda: [clip_pin])
    monkeypatch.setattr(
        doctor, "MATFUSE_PINS", {model_pin.relative_path: SimpleNamespace(bytes=len(model_data))}
    )
    monkeypatch.setattr(
        doctor, "MATFUSE_CLIP_PINS", {clip_pin.relative_path: SimpleNamespace(bytes=len(clip_data))}
    )
    settings_path, project_root, weights_root, _comfy = _isolate_setup(
        monkeypatch, tmp_path, "matfuse"
    )
    settings = resolve_settings(settings_path, verify_paths=False).settings
    matfuse = settings.matfuse.model_copy(update={
        "python_exe": None,
        "required_vram_gb": 1.0,
        "required_ram_gb": 1.0,
        "required_disk_gb": 1.0,
    })
    _write_settings_update(settings_path, matfuse=matfuse)
    answers = _answers(tmp_path, "matfuse", "mit", "licence-not-stated")
    payload_by_name = {"model.safetensors": model_data, "clip.safetensors": clip_data}
    _mock_http(
        monkeypatch,
        lambda request: _Response(payload_by_name[Path(urllib.parse.urlsplit(request.full_url).path).name]),
    )

    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
    )

    loaded = resolve_settings(settings_path, verify_paths=False).settings
    expected_model = weights_root / "matfuse"
    expected_clip = weights_root / "clip-ViT-B-16"
    row = summary["stages"][0]
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert loaded.matfuse.enabled is False
    assert loaded.matfuse.python_exe is None
    assert loaded.matfuse.model_dir == expected_model
    assert loaded.matfuse.clip_dir == expected_clip
    assert (expected_model / model_pin.relative_path).read_bytes() == model_data
    assert (expected_clip / clip_pin.relative_path).read_bytes() == clip_data
    assert row["status"] != "ready"
    assert "runtime" in (row.get("detail", "") + " " + row["next_action"]).lower()

    # The real doctor/status path must accept the installed sizes while identifying only
    # the still-missing runtime. This configured-but-absent path is an inspection probe.
    missing_python = tmp_path / "still-missing-python.exe"
    probe_section = type(loaded.matfuse).model_validate(loaded.matfuse.model_copy(update={
        "python_exe": missing_python,
        "enabled": True,
    }).model_dump(mode="python"))
    probe_settings = loaded.model_copy(update={"matfuse": probe_section})
    status = setup_mod.STAGE_BY_ID["matfuse"].status_fn(
        probe_settings,
        setup_mod.SetupContext(settings=probe_settings, repo_root=tmp_path, run_probes=False),
    )
    assert status.status != "ready"
    assert "runtime" in (status.reason + " " + status.next_step).lower()
    assert "matfuse file model.safetensors" not in status.reason.lower()
    assert "clip file clip.safetensors" not in status.reason.lower()


def test_stable_audio_install_records_weights_when_shared_comfyui_runtime_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payloads = (b"stable checkpoint", b"stable encoder")
    pins = _patch_stable_fixture_pins(monkeypatch, payloads)
    settings_path, project_root, _weights_root, _comfy = _isolate_setup(
        monkeypatch, tmp_path, "stable_audio"
    )
    settings = resolve_settings(settings_path, verify_paths=False).settings
    audio = settings.stable_audio.model_copy(update={
        "required_vram_gb": 1.0,
        "required_ram_gb": 1.0,
        "required_disk_gb": 1.0,
    })
    binaries = settings.binaries.model_copy(update={
        "comfyui_root": tmp_path / "missing-comfyui-runtime",
    })
    _write_settings_update(settings_path, stable_audio=audio, binaries=binaries)
    answers = _answers(tmp_path, "stable_audio", "stability-ai-community-license")
    payload_by_name = {pin.file_name: data for pin, data in zip(pins, payloads)}
    _mock_http(
        monkeypatch,
        lambda request: _Response(payload_by_name[Path(urllib.parse.urlsplit(request.full_url).path).name]),
    )

    code, summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=True, answers_path=answers, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
    )

    loaded = resolve_settings(settings_path, verify_paths=False).settings
    row = summary["stages"][0]
    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert loaded.stable_audio.enabled is True
    assert loaded.stable_audio.checkpoint_path is not None and loaded.stable_audio.checkpoint_path.is_file()
    assert loaded.stable_audio.text_encoder_path is not None and loaded.stable_audio.text_encoder_path.is_file()
    assert row["status"] == "missing"
    assert "comfyui" in row["next_action"].lower() or "runtime" in row["next_action"].lower()



def _configure_reference_stage_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stage: str,
) -> tuple[Path, Path, tuple[setup_mod.WeightPinSpec, ...], dict[str, bytes], tuple[str, ...]]:
    settings_path, project_root, _weights_root, comfy_root = _isolate_setup(
        monkeypatch, tmp_path, stage
    )
    settings = resolve_settings(settings_path, verify_paths=False).settings

    if stage == "trellis":
        runtime_python = comfy_root / "python_embeded" / "python.exe"
        model_data = b"reservation fake TRELLIS model"
        bria_data = b"reservation fake BRIA"
        model_pin = _fixture_weight_pin(
            "reservation TRELLIS model", "refiner/model.gguf", model_data,
            source="https://example.com/model.gguf", license_id="MIT",
        )
        bria_pin = _fixture_weight_pin(
            "TRELLIS BRIA ONNX", "bria-rmbg.onnx", bria_data,
            source="https://example.com/bria-rmbg.onnx", license_id="MIT",
        )
        monkeypatch.setattr(setup_mod, "_trellis_model_pins", lambda: [model_pin])
        monkeypatch.setattr(setup_mod, "_trellis_bria_pin", lambda: bria_pin)
        monkeypatch.setattr(
            doctor, "check_trellis",
            lambda *_args, **_kwargs: {"status": "ready", "message": "fixture ready", "missing": []},
        )
        section = settings.trellis.model_copy(update={
            "comfyui_root": comfy_root,
            "python_exe": runtime_python,
        })
        pins = (model_pin, bria_pin)
        payloads = {"model.gguf": model_data, "bria-rmbg.onnx": bria_data}
        licences = ("mit",)
    else:
        runtime_python = tmp_path / "matfuse-python.exe"
        runtime_python.write_bytes(b"runtime fixture")
        model_data = b"reservation fake MatFuse model"
        clip_data = b"reservation fake CLIP model"
        model_pin = _fixture_weight_pin(
            "reservation MatFuse model", "model.safetensors", model_data,
            source="https://example.com/model.safetensors", license_id="MIT",
        )
        clip_pin = _fixture_weight_pin(
            "reservation CLIP model", "clip.safetensors", clip_data,
            source="https://example.com/clip.safetensors",
            license_id="licence not stated by the source",
        )
        monkeypatch.setattr(setup_mod, "_matfuse_model_pins", lambda: [model_pin])
        monkeypatch.setattr(setup_mod, "_matfuse_clip_pins", lambda: [clip_pin])
        monkeypatch.setattr(
            doctor, "check_matfuse",
            lambda *_args, **_kwargs: {"status": "ready", "message": "fixture ready", "missing": []},
        )
        section = settings.matfuse.model_copy(update={"python_exe": runtime_python})
        pins = (model_pin, clip_pin)
        payloads = {"model.safetensors": model_data, "clip.safetensors": clip_data}
        licences = ("mit", "licence-not-stated")

    _write_settings_update(settings_path, **{stage: section})
    return settings_path, project_root, pins, payloads, licences


def _acceptance_answers(
    tmp_path: Path,
    stage: str,
    licences: tuple[str, ...],
) -> Path:
    path = tmp_path / "answers-with-reservations.json"
    path.write_text(json.dumps({
        "project_root": str(tmp_path / "projects"),
        "stages": {stage: "install"},
        "accept_licences": list(licences),
        "accept_reference_reservations": [stage],
    }), encoding="utf-8")
    return path


def _mock_fixture_pin_downloads(
    monkeypatch: pytest.MonkeyPatch,
    payloads: dict[str, bytes],
) -> None:
    _mock_http(
        monkeypatch,
        lambda request: _Response(payloads[Path(urllib.parse.urlsplit(request.full_url).path).name]),
    )


@pytest.mark.parametrize("stage", ["trellis", "matfuse"])
@pytest.mark.parametrize("acceptance", ["flag", "answers"])
def test_install_applies_reference_reservation_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stage: str,
    acceptance: str,
) -> None:
    settings_path, project_root, _pins, payloads, licences = _configure_reference_stage_fixture(
        monkeypatch, tmp_path, stage
    )
    _mock_fixture_pin_downloads(monkeypatch, payloads)

    if acceptance == "flag":
        args = [
            "setup", "--non-interactive", "--settings", str(settings_path),
            "--project-root", str(project_root), "--stage", f"{stage}=install", "--json",
            "--accept-reference-reservations", stage,
        ]
        for licence in licences:
            args.extend(("--accept-licence", licence))
        result = CliRunner().invoke(cli.app, args)
        assert result.exit_code == setup_mod.SETUP_EXIT_COMPLETE, result.output
    else:
        answers = _acceptance_answers(tmp_path, stage, licences)
        code, _summary = setup_mod.run_setup(
            settings_path=settings_path, project_root=project_root,
            non_interactive=True, answers_path=answers, env_backend=_Backend(),
            repo_root=tmp_path / "empty-repo", run_probes=False, echo=lambda _line: None,
        )
        assert code == setup_mod.SETUP_EXIT_COMPLETE

    loaded = resolve_settings(settings_path, verify_paths=False).settings
    section = getattr(loaded, stage)
    if stage == "trellis":
        assert section.required_vram_gb == setup_mod._TRELLIS_REFERENCE_VRAM
        assert section.required_ram_gb == setup_mod._TRELLIS_REFERENCE_RAM
        assert section.required_disk_gb == setup_mod._TRELLIS_REFERENCE_DISK
    else:
        assert section.required_vram_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_vram_gb"]
        assert section.required_ram_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_ram_gb"]
        assert section.required_disk_gb == setup_mod._MATFUSE_REFERENCE_RESERVATIONS["required_disk_gb"]


@pytest.mark.parametrize("stage", ["trellis", "matfuse"])
def test_interactive_install_asks_separate_reservation_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stage: str,
) -> None:
    settings_path, project_root, _pins, payloads, _licences = _configure_reference_stage_fixture(
        monkeypatch, tmp_path, stage
    )
    _mock_fixture_pin_downloads(monkeypatch, payloads)
    prompts: list[str] = []

    def prompt(message: str, **kwargs: Any) -> Any:
        prompts.append(message)
        if message.startswith(f"  Choice for {stage}"):
            return "install"
        if kwargs.get("type") is bool:
            return True
        raise AssertionError(f"unexpected prompt: {message}")

    code, _summary = setup_mod.run_setup(
        settings_path=settings_path, project_root=project_root,
        non_interactive=False, env_backend=_Backend(),
        repo_root=tmp_path / "empty-repo", run_probes=False,
        prompt_fn=prompt, echo=lambda _line: None,
    )

    assert code == setup_mod.SETUP_EXIT_COMPLETE
    assert any("Accept the listed licences and install" in message for message in prompts)
    assert any(f"Accept reference-machine admission reservations for {stage}" in message for message in prompts)
    loaded = resolve_settings(settings_path, verify_paths=False).settings
    section = getattr(loaded, stage)
    assert section.required_vram_gb is not None
    assert section.required_ram_gb is not None
    assert section.required_disk_gb is not None

@pytest.mark.parametrize("failure", ["keyboard_interrupt", "download_error"])
def test_download_cleanup_failure_preserves_original_and_reports_partial_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    payload = b"complete download"
    pin = setup_mod.WeightPinSpec(
        label="fixture model",
        relative_path="diffusion_models/model.safetensors",
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        source="https://example.com/model.safetensors",
        license_id="MIT",
    )
    root = tmp_path / "weights"
    root.mkdir()
    target = setup_mod.InstallTarget(pin=pin, root=root, relative_path=pin.relative_path)
    download_error = ConnectionResetError("fixture connection reset")
    interrupt = KeyboardInterrupt()

    class _FailingResponse:
        status = 200
        headers: dict[str, str] = {}

        def __init__(self) -> None:
            self.reads = 0

        def read(self, _size: int = -1) -> bytes:
            self.reads += 1
            if self.reads == 1:
                return b"partial"
            if failure == "keyboard_interrupt":
                raise interrupt
            raise download_error

        def __enter__(self) -> _FailingResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    _mock_http(monkeypatch, lambda _request: _FailingResponse())  # type: ignore[arg-type]

    partial_paths: list[Path] = []
    original_unlink = Path.unlink

    def fail_partial_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name.endswith(".part"):
            partial_paths.append(self)
            raise PermissionError("fixture cleanup denied")
        original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_partial_unlink)

    if failure == "keyboard_interrupt":
        with pytest.raises(KeyboardInterrupt) as raised:
            setup_mod._download_target(target, token=None)
        assert raised.value is interrupt
    else:
        created_errors: list[setup_mod.SetupInstallError] = []
        original_setup_install_error = setup_mod.SetupInstallError

        class _RecordingSetupInstallError(original_setup_install_error):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                created_errors.append(self)

        monkeypatch.setattr(setup_mod, "SetupInstallError", _RecordingSetupInstallError)
        with pytest.raises(setup_mod.SetupInstallError, match="ConnectionResetError") as raised:
            setup_mod._download_target(target, token=None)
        assert len(created_errors) == 1
        assert raised.value is created_errors[0]
        assert "Download failed for fixture model" in str(raised.value)

    assert len(partial_paths) == 1
    partial_path = partial_paths[0]
    assert partial_path.exists()
    diagnostic = "\n".join(
        [
            str(raised.value),
            "\n".join(getattr(raised.value, "__notes__", ())),
            capsys.readouterr().err,
        ]
    ).lower()
    assert str(partial_path).lower() in diagnostic
    assert "could not remove" in diagnostic or "could not be removed" in diagnostic
