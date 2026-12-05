"""Read-only environment diagnostics for the FR-24 doctor operation."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil

from orchestrator.adapters.comfyui.profiles import PROFILES
from orchestrator.adapters.comfyui.runtime import COMFYUI_VERSION
from orchestrator.jobs.lease import PynvmlProbe
from orchestrator.platform.settings import Settings

_OUTPUT_LIMIT = 64 * 1024
_BINARY_TIMEOUT_SECONDS = 8.0
_BLENDER_TIMEOUT_SECONDS = 90.0


def run_doctor(settings: Settings, *, deep: bool = False) -> dict[str, Any]:
    """Report toolchain and host readiness without starting workers or writing files.

    Deep mode additionally launches Blender in factory-startup background mode to
    assign and read back the configured master render engine, and query the real
    renderer. It does not render or warm a shader cache.
    """
    checks: list[dict[str, Any]] = []
    _safe_probe(checks, "binary_blender", lambda: _check_binary(
        checks, "blender", settings.binaries.blender_exe, "--version", "5.2.0"
    ))
    _safe_probe(checks, "binary_ffmpeg", lambda: _check_binary(
        checks, "ffmpeg", settings.binaries.ffmpeg_exe, "-version", "8.1.1"
    ))
    configured_ffmpeg = settings.binaries.ffmpeg_exe
    configured_ffprobe = configured_ffmpeg.with_name("ffprobe" + configured_ffmpeg.suffix)
    if not configured_ffmpeg.is_absolute() or not configured_ffprobe.is_file():
        configured_ffprobe = Path("ffprobe")
    _safe_probe(checks, "binary_ffprobe", lambda: _check_binary(
        checks, "ffprobe", configured_ffprobe, "-version", "8.1.1"
    ))

    _safe_probe(checks, "comfyui", lambda: _check_comfyui(checks, settings))
    _safe_probe(checks, "host_resources", lambda: _check_resources(checks, settings))
    _safe_probe(checks, "model_roots", lambda: _check_model_roots(checks, settings))
    _safe_probe(checks, "freesound", lambda: checks.append(_check_freesound(settings)))
    _safe_probe(checks, "stable_audio", lambda: checks.append(_check_stable_audio(settings)))

    if deep:
        blender = _resolve_executable(settings.binaries.blender_exe)
        if blender is None:
            checks.append(_check(
                "blender_render_engine", "blocked", "Blender executable is unavailable."
            ))
        else:
            _safe_probe(
                checks, "blender_render_engine",
                lambda: checks.append(_check_blender_engine(blender, settings)),
            )
        checks.append(_check(
            "compiled_cuda_extensions", "skipped",
            "No registry identifies compiled CUDA extensions in each worker environment, "
            "so this doctor cannot execute and certify them.",
        ))
        checks.append(_check(
            "onnx_execution_providers", "skipped",
            "No ONNX preprocessor/provider registry is configured for the workers.",
        ))
        checks.append(_check(
            "blender_warmup_render", "skipped",
            "A warm-up render was not run. It needs a supervised GPU job and a contained output path.",
        ))

    status = "blocked" if any(row["status"] == "blocked" for row in checks) else "ok"
    return {"status": status, "checks": checks}


def _check_binary(
    checks: list[dict[str, Any]], name: str, configured: Path, argument: str, expected: str
) -> None:
    executable = _resolve_executable(configured)
    if executable is None:
        checks.append(_check(
            f"binary_{name}", "blocked",
            f"Configured executable {str(configured)!r} was not found. Check the binary setting or PATH.",
            path=str(configured),
        ))
        return
    try:
        return_code, output = _run_bounded([str(executable), argument], _BINARY_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        checks.append(_check(
            f"binary_{name}", "blocked", f"Could not read the executable version: {exc}",
            path=str(executable),
        ))
        return
    identity = output.decode("utf-8", errors="replace").strip()
    first_line = identity.splitlines()[0] if identity else "(no version output)"
    found_version = _version_token(name, first_line)
    expected_components = tuple(expected.split("."))
    matches = return_code == 0 and found_version == expected_components
    checks.append(_check(
        f"binary_{name}", "ok" if matches else "blocked",
        f"Found {executable}. Version output: {first_line}"
        if matches else
        f"Found {executable}, but expected version text {expected!r}. Version output: {first_line}",
        path=str(executable), version_output=first_line,
        version=".".join(found_version) if found_version else None, expected=expected,
    ))


def _version_token(name: str, first_line: str) -> tuple[str, ...] | None:
    if name == "blender":
        prefix = r"^Blender\s+"
    elif name == "ffmpeg":
        prefix = r"^ffmpeg version\s+"
    elif name == "ffprobe":
        prefix = r"^ffprobe version\s+"
    else:
        return None
    match = re.match(prefix + r"(\d+)\.(\d+)\.(\d+)(?=$|[\s+-])", first_line, re.IGNORECASE)
    return match.groups() if match else None


def _resolve_executable(configured: Path) -> Path | None:
    raw = str(configured)
    if configured.is_absolute() or len(raw) > 1 and raw[1] == ":":
        candidate = configured
    else:
        found = shutil.which(raw)
        candidate = Path(found) if found else configured
    try:
        if candidate.is_file():
            return candidate.resolve(strict=True)
    except OSError:
        return None
    return None


def _run_bounded(command: list[str], timeout: float) -> tuple[int, bytes]:
    """Run a short probe with bounded runtime and retained output."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
        creationflags=flags,
    )
    chunks: list[bytes] = []
    retained = 0

    def drain() -> None:
        nonlocal retained
        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(4096)
            if not chunk:
                return
            if retained < _OUTPUT_LIMIT:
                kept = chunk[:_OUTPUT_LIMIT - retained]
                chunks.append(kept)
                retained += len(kept)

    reader = threading.Thread(target=drain, name="doctor-output", daemon=True)
    reader.start()
    try:
        return_code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
        reader.join(timeout=1)
        raise
    reader.join(timeout=1)
    return return_code, b"".join(chunks)


def _check_comfyui(checks: list[dict[str, Any]], settings: Settings) -> None:
    embedded_python = settings.binaries.comfyui_root / "python_embeded" / "python.exe"
    install_status = "ok" if settings.binaries.comfyui_root.is_dir() and embedded_python.is_file() else "blocked"
    checks.append(_check(
        "comfyui_install", install_status,
        "ComfyUI portable root and embedded Python were found."
        if install_status == "ok" else
        f"ComfyUI root or embedded Python is missing under {settings.binaries.comfyui_root}.",
        path=str(settings.binaries.comfyui_root), embedded_python=str(embedded_python),
    ))
    url = f"http://127.0.0.1:{settings.binaries.comfyui_port}/system_stats"
    request = urllib.request.Request(url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=2.0) as response:
            raw = response.read(256 * 1024 + 1)
    except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException) as exc:
        checks.append(_check(
            "comfyui", "blocked",
            f"ComfyUI did not answer /system_stats on loopback at port "
            f"{settings.binaries.comfyui_port}: {exc}. Start it through the orchestrator before dependent jobs.",
            path=str(settings.binaries.comfyui_root), expected_version=COMFYUI_VERSION,
        ))
        return
    if len(raw) > 256 * 1024:
        checks.append(_check("comfyui", "blocked", "ComfyUI /system_stats exceeded the 256 KiB response limit."))
        return
    try:
        stats = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        checks.append(_check("comfyui", "blocked", f"ComfyUI returned invalid /system_stats JSON: {exc}"))
        return
    system = stats.get("system") if isinstance(stats, dict) else None
    version = system.get("comfyui_version") if isinstance(system, dict) else None
    gpu_rows = system.get("devices", []) if isinstance(system, dict) else []
    if version != COMFYUI_VERSION:
        checks.append(_check(
            "comfyui", "blocked",
            f"ComfyUI answered on loopback with version {version!r}; expected pinned {COMFYUI_VERSION}.",
            path=str(settings.binaries.comfyui_root), version=version,
            expected_version=COMFYUI_VERSION,
        ))
        return
    checks.append(_check(
        "comfyui", "ok",
        f"Loopback ComfyUI reports pinned version {COMFYUI_VERSION}. The endpoint's launched process identity was not verified.",
        path=str(settings.binaries.comfyui_root), version=version,
        devices=gpu_rows if isinstance(gpu_rows, list) else [],
    ))
    argv = system.get("argv") if isinstance(system, dict) else None
    if isinstance(argv, list) and all(isinstance(arg, str) for arg in argv):
        safe_nodes = "--disable-all-custom-nodes" in argv
        checks.append(_check(
            "comfyui_launch_policy", "ok" if safe_nodes else "blocked",
            "ComfyUI reports custom nodes disabled."
            if safe_nodes else
            "ComfyUI is running without --disable-all-custom-nodes. Restart it through the orchestrator.",
            custom_nodes_disabled=safe_nodes,
        ))
    else:
        checks.append(_check(
            "comfyui_launch_policy", "skipped",
            "ComfyUI did not expose its launch arguments, so custom-node policy could not be checked.",
        ))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request: Any, file_pointer: Any, code: int, message: str,
                         headers: Any, new_url: str) -> None:
        return None


def _check_resources(checks: list[dict[str, Any]], settings: Settings) -> None:
    try:
        available_ram = psutil.virtual_memory().available / 1024**3
        ram_status = "ok" if available_ram >= settings.resources.ram_floor_gb else "blocked"
        checks.append(_check(
            "host_ram", ram_status,
            f"{available_ram:.2f} GiB available; configured minimum is "
            f"{settings.resources.ram_floor_gb:.2f} GiB.",
            available_gib=round(available_ram, 3), configured_minimum_gib=settings.resources.ram_floor_gb,
        ))
    except (OSError, RuntimeError, psutil.Error) as exc:
        checks.append(_check("host_ram", "blocked", f"Could not measure available system RAM: {exc}"))

    volume = _existing_path(settings.project_root)
    try:
        free_disk = shutil.disk_usage(volume).free / 1024**3
        disk_status = "ok" if free_disk >= settings.budget.min_free_disk_gb else "blocked"
        checks.append(_check(
            "project_volume", disk_status,
            f"{free_disk:.2f} GiB free at {volume}; configured minimum is "
            f"{settings.budget.min_free_disk_gb:.2f} GiB.",
            path=str(volume), free_gib=round(free_disk, 3),
            configured_minimum_gib=settings.budget.min_free_disk_gb,
        ))
    except OSError as exc:
        checks.append(_check("project_volume", "blocked", f"Could not measure project volume space: {exc}"))

    try:
        nvml = PynvmlProbe(device_index=0)
        memory = nvml.device_memory()
    except Exception as exc:  # noqa: BLE001 - NVML failures are diagnostics and must be surfaced.
        checks.append(_check("gpu_memory", "blocked", f"NVML device 0 query failed: {type(exc).__name__}: {exc}"))
        return
    allowance = settings.resources.foreign_vram_allowance_mb
    baseline_source = "configured foreign-process allowance" if allowance is not None else "current NVML sample; idle was not verified"
    baseline = float(allowance) if allowance is not None else memory.used_mb
    try:
        processes = [
            {"pid": row.pid, "name": row.name, "used_mib": round(row.used_mb)}
            for row in nvml.process_usage()
        ]
        process_note = f" NVML attributed {len(processes)} process(es). Attribution may be incomplete on Windows."
    except Exception as exc:  # noqa: BLE001 - incomplete process access should not hide device memory.
        processes = []
        process_note = f" NVML process attribution failed: {type(exc).__name__}: {exc}."
    checks.append(_check(
        "gpu_memory", "ok",
        f"NVML device 0 reports {memory.used_mb:.0f} MiB used, {memory.free_mb:.0f} MiB free, "
        f"{memory.total_mb:.0f} MiB total. The current foreign-process baseline is "
        f"{baseline:.0f} MiB ({baseline_source}).{process_note}",
        used_mib=round(memory.used_mb), free_mib=round(memory.free_mb),
        total_mib=round(memory.total_mb), foreign_process_baseline_mib=round(baseline),
        baseline_source=baseline_source, processes=processes,
    ))


def _check_model_roots(checks: list[dict[str, Any]], settings: Settings) -> None:
    pins = PROFILES[settings.image_models.default_profile].pins
    paths = [settings.image_models.weights_dir / pin.category / pin.file_name for pin in pins]
    missing = [str(path) for path in paths if not path.is_file()]
    checks.append(_check(
        "pinned_model_weights", "blocked" if missing else "ok",
        f"Missing {len(missing)} file(s) for image profile {settings.image_models.default_profile}."
        if missing else
        f"All {len(pins)} expected weight files for {settings.image_models.default_profile} exist. Hashes were not rechecked.",
        profile=settings.image_models.default_profile, missing=missing,
    ))

    root = settings.binaries.comfyui_root
    candidates = (
        root / "extra_model_paths.yaml",
        root / "ComfyUI" / "extra_model_paths.yaml",
        root / "ComfyUI" / "ComfyUI" / "models",
    )
    existing = [str(path) for path in candidates if path.exists()]
    configured = [str(path) for path in settings.models.model_roots]
    if settings.models.extra_model_paths_file is not None:
        configured.append(str(settings.models.extra_model_paths_file))
    if configured:
        checks.append(_check(
            "configured_model_roots", "blocked",
            "Configured ambient model roots conflict with the pinned ComfyUI model-path policy.",
            paths=configured,
        ))
    else:
        checks.append(_check(
            "configured_model_roots", "ok",
            "No ambient model roots are configured in orchestrator settings.",
        ))
    checks.append(_check(
        "comfyui_model_root_audit", "blocked" if existing else "ok",
        "Found ComfyUI model-path configuration or a known unreferenced nested models directory. "
        "Review it against the pinned profile paths."
        if existing else "No known extra model-path configuration or nested models directory was found.",
        paths=existing,
    ))


def _check_freesound(settings: Settings) -> dict[str, Any]:
    policy = settings.freesound
    if not policy.enabled:
        return _check("freesound", "skipped", "Freesound is disabled.", enabled=False)
    presence = {}
    for key in ("freesound_client_id", "freesound_client_secret"):
        env_name = settings.credentials.get(key)
        presence[key] = bool(env_name and env_name in os.environ)
    token_present = bool(policy.token_file and policy.token_file.is_file())
    token_parseable = False
    if token_present:
        try:
            from orchestrator.adapters.freesound.oauth import token_file_parseable

            token_parseable = token_file_parseable(settings)
        except Exception:  # noqa: BLE001 - report readiness only, never token contents.
            token_parseable = False
    ready = all(presence.values()) and token_present and token_parseable
    return _check(
        "freesound", "ok" if ready else "blocked",
        "Configured credential variables and token file are present and parseable."
        if ready else "Freesound credentials or token file are missing or invalid; run cctv-pipeline freesound-login.",
        enabled=True,
        credentials_present=presence,
        token_file_present=token_present,
        token_file_parseable=token_parseable,
    )


def _check_stable_audio(settings: Settings) -> dict[str, Any]:
    from orchestrator.service.stable_audio import inspect_stable_audio

    status = inspect_stable_audio(settings)
    if not status["enabled"]:
        return _check("stable_audio", "skipped", "Stable Audio is disabled.", **status)
    matches = all(row["present"] and row["size_matches"] for row in status["pins"].values())
    return _check(
        "stable_audio", "ok" if matches else "blocked",
        "Stable Audio pins are present with their expected sizes."
        if matches else "Stable Audio pins are missing or have unexpected sizes.",
        **status,
    )


def _check_blender_engine(executable: Path, settings: Settings) -> dict[str, Any]:
    script = (
        "import bpy, gpu, json; s=bpy.context.scene; candidates=('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'); "
        "selected=None; failures=[]; "
        "\nfor value in candidates:\n"
        " try:\n  s.render.engine=value\n  if s.render.engine == value:\n   selected=value; break\n"
        "  failures.append(value + ' read back as ' + str(s.render.engine))\n"
        " except Exception as exc: failures.append(value + ': ' + repr(exc))\n"
        "\nif selected is None: raise RuntimeError('No supported Eevee engine: ' + repr(failures))\n"
        "gpu.init(); renderer=gpu.platform.renderer_get(); "
        "print('SHOTWRIGHT_DOCTOR=' + json.dumps({'engine':selected,'renderer':renderer}))"
    )
    command = [
        str(executable), "--background", "--factory-startup", "--disable-autoexec",
    ]
    vulkan_device = settings.binaries.blender_vulkan_device
    if vulkan_device is not None:
        command.extend((
            "--gpu-backend", "vulkan", "--gpu-device", vulkan_device,
            "--gpu-device-no-fallback",
        ))
    try:
        return_code, output = _run_bounded(
            [*command, "--python-expr", script],
            _BLENDER_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _check("blender_render_engine", "blocked", f"Blender probe failed or timed out: {exc}")
    text = output.decode("utf-8", errors="replace")
    marker = next((line.partition("SHOTWRIGHT_DOCTOR=")[2]
                   for line in text.splitlines() if "SHOTWRIGHT_DOCTOR=" in line), None)
    try:
        report = json.loads(marker) if marker else None
    except json.JSONDecodeError:
        report = None
    renderer = str(report.get("renderer", "")) if isinstance(report, dict) else ""
    if return_code != 0 or not isinstance(report, dict):
        tail = text[-1200:] or "(no diagnostic output)"
        return _check("blender_render_engine", "blocked", f"Blender engine/device probe failed: {tail}")
    looks_nvidia = any(token in renderer.casefold() for token in ("nvidia", "geforce", "rtx"))
    return _check(
        "blender_render_engine", "ok" if looks_nvidia else "blocked",
        f"Assigned Eevee engine {report.get('engine')!r}; renderer read back as {renderer!r}."
        if looks_nvidia else
        f"Assigned Eevee engine {report.get('engine')!r}, but renderer {renderer!r} does not identify the NVIDIA GPU.",
        engine=report.get("engine"), renderer=renderer,
        configured_vulkan_device=vulkan_device,
    )


def _existing_path(path: Path) -> Path:
    candidate = path.expanduser().absolute()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def _check(name: str, status: str, message: str, **details: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "message": message, **details}


def _safe_probe(checks: list[dict[str, Any]], name: str, probe: Any) -> None:
    try:
        probe()
    except Exception as exc:  # noqa: BLE001 - diagnostics return structured failures to callers.
        checks.append(_check(
            f"doctor_{name}", "blocked",
            f"Diagnostic probe failed: {type(exc).__name__}: {exc}",
        ))
