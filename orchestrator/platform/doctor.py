"""Read-only environment diagnostics for the FR-24 doctor operation."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from copy import deepcopy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psutil

from orchestrator.adapters.comfyui.profiles import (
    MATFUSE_CLIP_PINS,
    MATFUSE_PINS,
    PROFILES,
    TRELLIS_BRIA_PIN,
    TRELLIS_CUSTOM_NODE_LOCK_PATH,
    TRELLIS_CUSTOM_NODE_NAMES,
    TRELLIS_DINO_PIN,
    TRELLIS_GGUF_PINS,
)
from orchestrator.adapters.comfyui.runtime import COMFYUI_VERSION
from orchestrator.jobs.lease import PynvmlProbe
from orchestrator.platform.containment import ContainmentError, ensure_root_directory
from orchestrator.platform.errors import GPU_UNAVAILABLE_GUIDANCE
from orchestrator.platform.settings import Settings, default_settings_dir
from orchestrator.platform.runtime_locations import resolve_runtime_directory

_OUTPUT_LIMIT = 64 * 1024
_BINARY_TIMEOUT_SECONDS = 8.0
_BLENDER_TIMEOUT_SECONDS = 90.0
_BINARY_CACHE_FILENAME = "binary_verification_cache.json"
_BINARY_CACHE_LOCK = threading.Lock()
_GPU_MEMORY_CACHE_TTL_SECONDS = 5.0
_GPU_MEMORY_CACHE_LOCK = threading.Lock()
_GPU_MEMORY_CACHE: tuple[tuple[float | None, int], float, dict[str, Any]] | None = None


def _summarize_check_pins(check: dict[str, Any], *, include_pins: bool) -> dict[str, Any]:
    """Summarize per-file ``pins`` entries unless ``include_pins`` is True."""
    raw_pins = check.get("pins")
    if not isinstance(raw_pins, dict):
        return check
    ok_count = sum(
        1
        for row in raw_pins.values()
        if isinstance(row, dict) and bool(row.get("present")) and bool(row.get("size_matches", True))
    )
    total = len(raw_pins)
    summary = {"count": total, "ok": ok_count, "failed": total - ok_count}
    if include_pins:
        return {**check, "pin_summary": summary}
    compact = dict(check)
    compact.pop("pins", None)
    compact["pin_summary"] = summary
    return compact


def run_doctor(
    settings: Settings,
    *,
    deep: bool = False,
    include_pins: bool = False,
) -> dict[str, Any]:
    """Report toolchain and host readiness without starting workers or writing files.

    Deep mode additionally launches Blender in factory-startup background mode to
    assign and read back the configured master render engine, and query the real
    renderer. It does not render or warm a shader cache.
    """
    checks: list[dict[str, Any]] = []
    _safe_probe(checks, "binary_blender", lambda: checks.append(
        check_blender_binary(settings.binaries.blender_exe, run_probe=True)
    ))
    _safe_probe(checks, "blender_render_device", lambda: checks.append(
        check_blender_render_device(settings, run_probe=True)
    ))
    _safe_probe(checks, "binary_ffmpeg", lambda: _check_binary(
        checks, "ffmpeg", settings.binaries.ffmpeg_exe, "-version", "8.1.1"
    ))
    configured_ffprobe = resolve_ffprobe_path(settings.binaries.ffmpeg_exe)
    _safe_probe(checks, "binary_ffprobe", lambda: _check_binary(
        checks, "ffprobe", configured_ffprobe, "-version", "8.1.1"
    ))

    _safe_probe(checks, "comfyui", lambda: _check_comfyui(checks, settings))
    _safe_probe(checks, "host_resources", lambda: _check_resources(checks, settings))
    _safe_probe(checks, "model_roots", lambda: _check_model_roots(checks, settings))
    if settings._deprecated_keys:
        checks.append(_check(
            "deprecated_settings",
            "warning",
            "Deprecated settings keys ignored (jobs now run until done or cancelled): "
            + ", ".join(settings._deprecated_keys),
            deprecated_keys=list(settings._deprecated_keys),
        ))
    _safe_probe(checks, "freesound", lambda: checks.append(check_freesound(settings)))
    _safe_probe(checks, "stable_audio", lambda: checks.append(check_stable_audio(settings)))
    _safe_probe(checks, "trellis", lambda: checks.append(check_trellis(settings)))
    _safe_probe(checks, "matfuse", lambda: checks.append(check_matfuse(settings)))
    _safe_probe(checks, "minimax_h3_runtime", lambda: checks.append(check_minimax_h3_runtime(settings)))
    _safe_probe(checks, "qwen_review_runtime", lambda: checks.append(check_qwen_review_runtime(settings)))
    _safe_probe(checks, "indextts2_runtime", lambda: checks.append(check_indextts2_runtime(settings)))

    if deep:
        blender = resolve_executable(settings.binaries.blender_exe)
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

    if not include_pins:
        checks = [_summarize_check_pins(row, include_pins=False) for row in checks]
    else:
        checks = [_summarize_check_pins(row, include_pins=True) for row in checks]
    if any(row["status"] == "blocked" for row in checks):
        status = "blocked"
    elif any(row["status"] == "warning" for row in checks):
        status = "warning"
    else:
        status = "ok"
    return {"status": status, "checks": checks}


def resolve_ffprobe_path(ffmpeg_exe: Path) -> Path:
    """Resolve the ffprobe binary beside ``ffmpeg_exe`` or fall back to PATH."""
    configured_ffprobe = ffmpeg_exe.with_name("ffprobe" + ffmpeg_exe.suffix)
    if not ffmpeg_exe.is_absolute() or not configured_ffprobe.is_file():
        return Path("ffprobe")
    return configured_ffprobe


def _binary_cache_path() -> Path:
    return default_settings_dir() / _BINARY_CACHE_FILENAME


def _executable_identity(executable: Path) -> tuple[str, int, int] | None:
    try:
        stat = executable.stat()
    except OSError:
        return None
    return (str(executable), stat.st_size, stat.st_mtime_ns)


def _binary_cache_key(name: str, expected: str, executable: Path) -> str:
    return f"{name}:{expected}:{executable}"


def _read_cached_binary_check(
    name: str, executable: Path, expected: str,
) -> dict[str, Any] | None:
    identity = _executable_identity(executable)
    if identity is None:
        return None
    cache_path = _binary_cache_path()
    with _BINARY_CACHE_LOCK:
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        return None
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return None
    entry = entries.get(_binary_cache_key(name, expected, executable))
    if not isinstance(entry, dict):
        return None
    if (
        entry.get("path") != identity[0]
        or entry.get("size") != identity[1]
        or entry.get("mtime_ns") != identity[2]
        or entry.get("expected") != expected
        or entry.get("status") not in {"ok", "blocked"}
        or not isinstance(entry.get("message"), str)
    ):
        return None
    return _check(
        f"binary_{name}",
        entry["status"],
        entry["message"],
        path=str(executable),
        version_output=entry.get("version_output"),
        version=entry.get("version"),
        expected=expected,
        cached=True,
        verified=True,
    )


def _write_cached_binary_check(
    name: str,
    executable: Path,
    expected: str,
    *,
    status: str,
    message: str,
    version_output: str | None = None,
    version: str | None = None,
) -> None:
    if status not in {"ok", "blocked"}:
        return
    identity = _executable_identity(executable)
    if identity is None:
        return
    cache_path = _binary_cache_path()
    key = _binary_cache_key(name, expected, executable)
    with _BINARY_CACHE_LOCK:
        entries: dict[str, Any] = {}
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("schema_version") == 1 and isinstance(raw.get("entries"), dict):
                entries = dict(raw["entries"])
        except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            entries = {}
        entries[key] = {
            "name": name,
            "expected": expected,
            "path": identity[0],
            "size": identity[1],
            "mtime_ns": identity[2],
            "status": status,
            "message": message,
            "version_output": version_output,
            "version": version,
        }
        payload = json.dumps({"schema_version": 1, "entries": entries}, indent=2, sort_keys=True) + "\n"
        try:
            cache_root = ensure_root_directory(cache_path.parent)
            cache_root.write_text(cache_path.name, payload)
        except (OSError, ContainmentError):
            pass


def check_binary(
    name: str,
    configured: Path,
    argument: str,
    expected: str,
    *,
    run_probe: bool = True,
) -> dict[str, Any]:
    """Verify an executable exists and, when ``run_probe`` is true, matches ``expected`` version."""
    executable = resolve_executable(configured)
    if executable is None:
        return _check(
            f"binary_{name}", "blocked",
            f"Configured executable {str(configured)!r} was not found. Check the binary setting or PATH.",
            path=str(configured),
        )
    if not run_probe:
        cached = _read_cached_binary_check(name, executable, expected)
        if cached is not None:
            return cached
        return _check(
            f"binary_{name}", "unverified",
            f"Found {executable}, but its version has not been verified against {expected}.",
            path=str(executable), expected=expected, verified=False,
        )
    try:
        return_code, output = _run_bounded([str(executable), argument], _BINARY_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        return _check(
            f"binary_{name}", "blocked", f"Could not read the executable version: {exc}",
            path=str(executable),
        )
    except OSError as exc:
        message = f"Could not read the executable version: {exc}"
        _write_cached_binary_check(
            name, executable, expected, status="blocked", message=message,
        )
        return _check(
            f"binary_{name}", "blocked", message,
            path=str(executable), verified=True,
        )
    identity = output.decode("utf-8", errors="replace").strip()
    first_line = identity.splitlines()[0] if identity else "(no version output)"
    found_version = _version_token(name, first_line)
    expected_components = tuple(expected.split("."))
    matches = return_code == 0 and found_version == expected_components
    status = "ok" if matches else "blocked"
    version_text = ".".join(found_version) if found_version else None
    message = (
        f"Found {executable}. Version output: {first_line}"
        if matches else
        f"Found {executable}, but expected version text {expected!r}. Version output: {first_line}"
    )
    _write_cached_binary_check(
        name,
        executable,
        expected,
        status=status,
        message=message,
        version_output=first_line,
        version=version_text,
    )
    return _check(
        f"binary_{name}", status, message,
        path=str(executable), version_output=first_line,
        version=version_text, expected=expected, verified=True,
    )


def check_blender_binary(blender_exe: Path, *, run_probe: bool = True) -> dict[str, Any]:
    """Check Blender executable presence and optional version output."""
    return check_binary("blender", blender_exe, "--version", "5.2.0", run_probe=run_probe)


def check_ffmpeg_binary(ffmpeg_exe: Path, *, run_probe: bool = True) -> list[dict[str, Any]]:
    """Check both FFmpeg and sibling/PATH FFprobe executables."""
    ffprobe_exe = resolve_ffprobe_path(ffmpeg_exe)
    return [
        check_binary("ffmpeg", ffmpeg_exe, "-version", "8.1.1", run_probe=run_probe),
        check_binary("ffprobe", ffprobe_exe, "-version", "8.1.1", run_probe=run_probe),
    ]


def check_ntsc_pipe(ntsc_pipe_exe: Path) -> dict[str, Any]:
    """Check whether the optional ntsc-pipe binary exists without running it."""
    executable = resolve_executable(ntsc_pipe_exe)
    if executable is None:
        return _check(
            "binary_ntsc_pipe", "blocked",
            f"Configured executable {str(ntsc_pipe_exe)!r} was not found.",
            path=str(ntsc_pipe_exe),
        )
    return _check("binary_ntsc_pipe", "ok", f"Found {executable}.", path=str(executable))


def _check_binary(
    checks: list[dict[str, Any]], name: str, configured: Path, argument: str, expected: str
) -> None:
    checks.append(check_binary(name, configured, argument, expected, run_probe=True))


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


def resolve_executable(configured: Path) -> Path | None:
    """Resolve an explicit path or bare executable name on PATH."""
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


_resolve_executable = resolve_executable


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


def check_comfyui_install(comfyui_root: Path) -> dict[str, Any]:
    """Check ComfyUI portable root and embedded Python without contacting a running server."""
    embedded_python = comfyui_root / "python_embeded" / "python.exe"
    install_status = "ok" if comfyui_root.is_dir() and embedded_python.is_file() else "blocked"
    return _check(
        "comfyui_install", install_status,
        "ComfyUI portable root and embedded Python were found."
        if install_status == "ok" else
        f"ComfyUI root or embedded Python is missing under {comfyui_root}.",
        path=str(comfyui_root), embedded_python=str(embedded_python),
    )


def _check_comfyui(checks: list[dict[str, Any]], settings: Settings) -> None:
    checks.append(check_comfyui_install(settings.binaries.comfyui_root))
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
            f"{settings.binaries.comfyui_port}: {exc}. Jobs start ComfyUI automatically when "
            "needed; ensure nothing else occupies this port.",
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
            "ComfyUI is running without --disable-all-custom-nodes. Stop the unmanaged ComfyUI "
            "process so Shotwright jobs can restart it automatically with isolated custom-node policy.",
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
        min_free = settings.resources.min_free_disk_gb
        warn_free = max(min_free + 10.0, min_free * 2.0)
        if free_disk < min_free:
            disk_status = "blocked"
            disk_msg = (
                f"{free_disk:.2f} GiB free at {volume}; configured hard minimum is "
                f"{min_free:.2f} GiB."
            )
        elif free_disk < warn_free:
            disk_status = "warning"
            disk_msg = (
                f"{free_disk:.2f} GiB free at {volume}; disk space is getting low "
                f"(hard refusal minimum is {min_free:.2f} GiB)."
            )
        else:
            disk_status = "ok"
            disk_msg = (
                f"{free_disk:.2f} GiB free at {volume}; configured minimum is "
                f"{min_free:.2f} GiB."
            )
        checks.append(_check(
            "project_volume", disk_status,
            disk_msg,
            path=str(volume), free_gib=round(free_disk, 3),
            configured_minimum_gib=min_free,
        ))
    except OSError as exc:
        checks.append(_check("project_volume", "blocked", f"Could not measure project volume space: {exc}"))

    if settings.project_root.is_dir():
        try:
            project_gib = _directory_size_bytes(settings.project_root) / 1024**3
        except OSError as exc:
            checks.append(_check(
                "project_size", "warning",
                f"Could not measure project storage under {settings.project_root}: {exc}",
                path=str(settings.project_root),
            ))
        else:
            size_status = "warning" if project_gib >= 40.0 else "ok"
            size_msg = (
                f"Project storage under {settings.project_root} is {project_gib:.2f} GiB (>= 40 GiB; large project warning)."
                if size_status == "warning"
                else f"Project storage under {settings.project_root} is {project_gib:.2f} GiB."
            )
            checks.append(_check(
                "project_size", size_status, size_msg,
                path=str(settings.project_root), size_gib=round(project_gib, 3),
            ))

    checks.append(gpu_memory_status(settings))


def gpu_memory_status(settings: Settings) -> dict[str, Any]:
    """Return a short-lived cached NVML visibility/memory check without starting workers."""
    global _GPU_MEMORY_CACHE
    allowance = settings.resources.foreign_vram_allowance_mb
    key = (allowance, id(PynvmlProbe))
    now = time.monotonic()
    with _GPU_MEMORY_CACHE_LOCK:
        cached = _GPU_MEMORY_CACHE
        if cached is not None and cached[0] == key and cached[1] > now:
            return deepcopy(cached[2])
        result = _probe_gpu_memory_status(settings)
        _GPU_MEMORY_CACHE = (key, now + _GPU_MEMORY_CACHE_TTL_SECONDS, result)
        return deepcopy(result)


def _probe_gpu_memory_status(settings: Settings) -> dict[str, Any]:
    try:
        nvml = PynvmlProbe(device_index=0)
    except Exception as exc:  # noqa: BLE001 - NVML open/init failure means the card is not usable.
        return _check(
            "gpu_memory", "blocked",
            f"GPU admission is unavailable: {GPU_UNAVAILABLE_GUIDANCE} "
            f"NVML device 0 query failed: {type(exc).__name__}: {exc}",
            remediation=GPU_UNAVAILABLE_GUIDANCE,
            cause_type=type(exc).__name__,
            cause=str(exc),
        )
    try:
        memory = nvml.device_memory()
    except Exception as exc:  # noqa: BLE001 - a failed read blocks admission.
        return _check(
            "gpu_memory", "blocked",
            f"GPU memory could not be read through NVML: {type(exc).__name__}: {exc}",
            remediation="Check `nvidia-smi` and the NVIDIA driver; the host must fix this.",
            cause_type=type(exc).__name__,
            cause=str(exc),
        )
    allowance = settings.resources.foreign_vram_allowance_mb
    baseline_source = (
        "configured foreign-process allowance"
        if allowance is not None else "current NVML sample; idle was not verified"
    )
    baseline = float(allowance) if allowance is not None else memory.used_mb
    try:
        processes = [
            {"pid": row.pid, "name": row.name, "used_mib": round(row.used_mb)}
            for row in nvml.process_usage()
        ]
        process_note = f" NVML attributed {len(processes)} process(es). Attribution may be incomplete on Windows."
    except Exception as exc:  # noqa: BLE001 - admission requires the same process query as JobQueue.
        return _check(
            "gpu_memory", "blocked",
            f"NVML device 0 process-usage query failed: {type(exc).__name__}: {exc}",
            remediation="Check `nvidia-smi` and the NVIDIA driver; the host must fix this.",
            cause_type=type(exc).__name__,
            cause=str(exc),
        )
    return _check(
        "gpu_memory", "ok",
        f"NVML device 0 reports {memory.used_mb:.0f} MiB used, {memory.free_mb:.0f} MiB free, "
        f"{memory.total_mb:.0f} MiB total. The current foreign-process baseline is "
        f"{baseline:.0f} MiB ({baseline_source}).{process_note}",
        used_mib=round(memory.used_mb), free_mib=round(memory.free_mb),
        total_mib=round(memory.total_mb), foreign_process_baseline_mib=round(baseline),
        baseline_source=baseline_source, processes=processes,
    )


def check_pinned_image_weights(settings: Settings) -> dict[str, Any]:
    """Check whether all pinned image weights for the default profile exist on disk with expected sizes."""
    pins = PROFILES[settings.image_models.default_profile].pins
    paths = [settings.image_models.weights_dir / pin.category / pin.file_name for pin in pins]
    missing: list[str] = []
    wrong_size: list[str] = []
    pin_map: dict[str, dict[str, Any]] = {}
    for pin, path in zip(pins, paths, strict=True):
        present = path.is_file()
        observed_size: int | None = None
        if present:
            try:
                observed_size = path.stat().st_size
            except OSError:
                present = False
        size_matches = present and (pin.bytes is None or observed_size == pin.bytes)
        if not present:
            missing.append(str(path))
        elif not size_matches:
            wrong_size.append(str(path))
        pin_map[f"{pin.category}/{pin.file_name}"] = {
            "path": str(path),
            "present": present,
            "size_matches": size_matches,
        }
    blocked_parts = []
    if missing:
        blocked_parts.append(f"Missing {len(missing)} file(s)")
    if wrong_size:
        blocked_parts.append(f"size mismatch on {len(wrong_size)} file(s)")
    message = (
        f"{'; '.join(blocked_parts)} for image profile {settings.image_models.default_profile}."
        if blocked_parts else
        f"All {len(pins)} expected weight files for {settings.image_models.default_profile} exist with expected sizes. Hashes were not rechecked."
    )
    return _check(
        "pinned_model_weights", "blocked" if (missing or wrong_size) else "ok",
        message,
        profile=settings.image_models.default_profile, missing=missing, wrong_size=wrong_size, pins=pin_map,
    )


def _check_model_roots(checks: list[dict[str, Any]], settings: Settings) -> None:
    checks.append(check_pinned_image_weights(settings))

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


def check_minimax_h3_runtime(settings: Settings) -> dict[str, Any]:
    """Inspect configured H3 directories without starting ComfyUI or hashing model files."""
    runtime_dir = resolve_runtime_directory("minimax_h3", settings.minimax_h3.runtime_dir)
    from orchestrator.adapters.minimax_h3.native import minimax_h3_runtime_issues

    missing = minimax_h3_runtime_issues(runtime_dir)
    complete = not missing
    enabled = settings.minimax_h3.enabled
    status = "ok" if complete and enabled else "blocked" if enabled else "skipped"
    if not enabled:
        message = (
            f"MiniMax H3 is disabled; resolved runtime at {runtime_dir} is present."
            if complete else
            f"MiniMax H3 is disabled; optional runtime at {runtime_dir} is incomplete or missing."
        )
    elif complete:
        message = f"MiniMax H3 runtime directory is present at {runtime_dir}; no runtime was started."
    else:
        message = f"Enabled MiniMax H3 runtime is incomplete at {runtime_dir}."
    return _check(
        "minimax_h3_runtime", status, message,
        runtime_dir=str(runtime_dir), runtime_present=complete, enabled=enabled, missing=missing,
    )


def check_qwen_review_runtime(settings: Settings) -> dict[str, Any]:
    """Inspect Qwen's configured environment/model paths without starting its worker."""
    runtime_dir = resolve_runtime_directory("qwen_review", settings.qwen_review.runtime_dir)
    python_path = runtime_dir / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    model_path = runtime_dir / "model"
    missing = []
    if not python_path.is_file():
        missing.append(str(python_path))
    if not model_path.is_dir():
        missing.append(str(model_path))
    present = not missing
    skipped = "qwen_review" in settings.setup.skipped_stages
    status = "skipped" if skipped or not present else "ok"
    message = (
        f"Qwen review was skipped; resolved runtime at {runtime_dir} is "
        f"{'present' if present else 'missing or incomplete'}."
        if skipped else
        f"Resolved Qwen runtime at {runtime_dir} is present; no worker was started."
        if present else
        f"Optional Qwen runtime at {runtime_dir} is missing or incomplete."
    )
    return _check(
        "qwen_review_runtime", status, message,
        runtime_dir=str(runtime_dir), runtime_present=present, skipped=skipped, missing=missing,
    )


def check_indextts2_runtime(settings: Settings) -> dict[str, Any]:
    """Inspect IndexTTS-2 pins without launching its Python environment or loading weights."""
    runtime_dir = resolve_runtime_directory("indextts2", settings.indextts2.runtime_dir)
    enabled = settings.indextts2.enabled
    try:
        from orchestrator.adapters.tts.indextts2 import inspect_indextts2_runtime

        runtime = inspect_indextts2_runtime(runtime_dir, verify_hashes=False)
        complete = runtime.complete
        missing = list(runtime.issues)
    except Exception as exc:  # noqa: BLE001 - optional runtime inspection remains diagnostic.
        complete = False
        missing = [f"inspection failed: {type(exc).__name__}: {exc}"]
    status = "ok" if complete and enabled else "blocked" if enabled else "skipped"
    if not enabled:
        message = (
            f"IndexTTS-2 is disabled; resolved checkout at {runtime_dir} is present."
            if complete else
            f"IndexTTS-2 is disabled; optional checkout at {runtime_dir} is incomplete or missing."
        )
    elif complete:
        message = f"IndexTTS-2 checkout and pinned file sizes are ready at {runtime_dir}; no worker was started."
    else:
        message = f"Enabled IndexTTS-2 checkout at {runtime_dir} is incomplete."
    return _check(
        "indextts2_runtime", status, message,
        runtime_dir=str(runtime_dir), runtime_present=complete, enabled=enabled, missing=missing,
    )


def check_freesound(settings: Settings) -> dict[str, Any]:
    """Inspect Freesound enablement, env-var credentials, and OAuth token file."""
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
        if ready else "Freesound credentials or token file are missing or invalid; run shotwright freesound-login.",
        enabled=True,
        credentials_present=presence,
        token_file_present=token_present,
        token_file_parseable=token_parseable,
    )


_check_freesound = check_freesound


def check_stable_audio(settings: Settings) -> dict[str, Any]:
    """Inspect Stable Audio enablement and configured pin file presence and sizes."""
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


_check_stable_audio = check_stable_audio


def check_trellis(settings: Settings, *, run_probe: bool = True) -> dict[str, Any]:
    """Inspect TRELLIS.2 ComfyUI paths, node lock, model sizes, and optional Python probe."""
    policy = settings.trellis
    if not policy.enabled:
        return _check("trellis", "skipped", "TRELLIS is disabled.", enabled=False)

    missing: list[str] = []
    pins: dict[str, dict[str, Any]] = {}
    node_directories: dict[str, bool] = {}
    python_version: str | None = None
    torch_version: str | None = None

    root = policy.comfyui_root
    if root is None:
        missing.append("trellis.comfyui_root is not configured")
    else:
        comfyui = root / "ComfyUI"
        _record_directory(comfyui, "TRELLIS ComfyUI source", missing)
        _record_file(comfyui / "main.py", "TRELLIS ComfyUI main.py", missing)
        models = comfyui / "models" / "Trellis2"
        for relative, pin in TRELLIS_GGUF_PINS.items():
            _record_pinned_file(models / relative, pin.bytes, f"TRELLIS GGUF {relative}", pins, missing)
        _record_pinned_file(models / TRELLIS_DINO_PIN.path, TRELLIS_DINO_PIN.bytes,
                            "TRELLIS DINOv3", pins, missing)
        nodes_root = comfyui / "custom_nodes"
        for name in TRELLIS_CUSTOM_NODE_NAMES:
            node_path = nodes_root / name
            node_directories[name] = node_path.is_dir()
            _record_directory(node_path, f"TRELLIS custom node {name}", missing)

    if not TRELLIS_CUSTOM_NODE_LOCK_PATH.is_file():
        missing.append(f"TRELLIS node lock file is missing: {TRELLIS_CUSTOM_NODE_LOCK_PATH}")
        node_copy_bytes = None
    else:
        try:
            node_copy_bytes = _trellis_node_copy_bytes()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            node_copy_bytes = None
            missing.append(f"TRELLIS node lock file is invalid: {type(exc).__name__}")
        if node_copy_bytes is not None and node_copy_bytes > 200 * 1024 * 1024:
            missing.append(
                f"TRELLIS custom-node copy is {node_copy_bytes} bytes, above the 200 MiB staging limit"
            )

    rembg_path = policy.rembg_model_path
    if rembg_path is None:
        missing.append("trellis.rembg_model_path is not configured")
    else:
        _record_pinned_file(rembg_path, TRELLIS_BRIA_PIN.bytes, "TRELLIS BRIA ONNX", pins, missing)

    runtime_versions: dict[str, str | None] = {}
    if policy.python_exe is None:
        missing.append("trellis.python_exe is not configured")
    elif not policy.python_exe.is_file():
        missing.append(f"TRELLIS Python executable is missing: {policy.python_exe}")
    elif run_probe:
        try:
            runtime_versions = _python_runtime_versions(policy.python_exe)
            python_version = runtime_versions["python"]
            torch_version = runtime_versions["torch"]
            if torch_version is None:
                missing.append("TRELLIS Python environment has no installed torch distribution")
        except (OSError, subprocess.TimeoutExpired, ValueError, RuntimeError) as exc:
            missing.append(f"TRELLIS Python/torch version probe failed: {type(exc).__name__}")

    ready = not missing
    return _check(
        "trellis", "ready" if ready else "blocked",
        "TRELLIS paths, pinned model sizes, and worker runtime are ready; hashes are checked at job time."
        if ready else "TRELLIS is blocked; inspect the missing or mismatched runtime pieces.",
        enabled=True,
        missing=missing,
        pins=pins,
        node_directories=node_directories,
        node_copy_bytes=node_copy_bytes,
        python_version=python_version,
        torch_version=torch_version,
        required_vram_gb=policy.required_vram_gb,
        required_ram_gb=policy.required_ram_gb,
        required_disk_gb=policy.required_disk_gb,
    )


_check_trellis = check_trellis


def check_matfuse(settings: Settings, *, run_probe: bool = True) -> dict[str, Any]:
    """Inspect MatFuse model/CLIP paths and optional Python runtime probe."""
    policy = settings.matfuse
    if not policy.enabled:
        return _check("matfuse", "skipped", "MatFuse is disabled.", enabled=False)

    missing: list[str] = []
    pins: dict[str, dict[str, Any]] = {}
    if policy.model_dir is None:
        missing.append("matfuse.model_dir is not configured")
    else:
        _record_directory(policy.model_dir, "MatFuse model directory", missing)
        for relative, pin in MATFUSE_PINS.items():
            _record_pinned_file(policy.model_dir / relative, pin.bytes,
                                f"MatFuse file {relative}", pins, missing)

    if policy.clip_dir is None:
        missing.append("matfuse.clip_dir is not configured")
    else:
        _record_directory(policy.clip_dir, "CLIP model directory", missing)
        for relative, pin in MATFUSE_CLIP_PINS.items():
            _record_pinned_file(policy.clip_dir / relative, pin.bytes,
                                f"CLIP file {relative}", pins, missing)

    python_version: str | None = None
    torch_version: str | None = None
    if policy.python_exe is None:
        missing.append("matfuse.python_exe is not configured")
    elif not policy.python_exe.is_file():
        missing.append(f"MatFuse Python executable is missing: {policy.python_exe}")
    elif run_probe:
        try:
            runtime_versions = _python_runtime_versions(policy.python_exe)
            python_version = runtime_versions["python"]
            torch_version = runtime_versions["torch"]
            if torch_version is None:
                missing.append("MatFuse Python environment has no installed torch distribution")
        except (OSError, subprocess.TimeoutExpired, ValueError, RuntimeError) as exc:
            missing.append(f"MatFuse Python/torch version probe failed: {type(exc).__name__}")

    ready = not missing
    return _check(
        "matfuse", "ready" if ready else "blocked",
        "MatFuse and CLIP pinned model sizes and worker runtime are ready; hashes are checked at job time."
        if ready else "MatFuse is blocked; inspect the missing or mismatched runtime pieces.",
        enabled=True,
        missing=missing,
        pins=pins,
        python_version=python_version,
        torch_version=torch_version,
        required_vram_gb=policy.required_vram_gb,
        required_ram_gb=policy.required_ram_gb,
        required_disk_gb=policy.required_disk_gb,
    )


_check_matfuse = check_matfuse


def _record_directory(path: Path, label: str, missing: list[str]) -> None:
    if not path.is_dir():
        missing.append(f"{label} is missing: {path}")


def _record_file(path: Path, label: str, missing: list[str]) -> None:
    if not path.is_file():
        missing.append(f"{label} is missing: {path}")


def _record_pinned_file(
    path: Path,
    expected_bytes: int,
    label: str,
    pins: dict[str, dict[str, Any]],
    missing: list[str],
) -> None:
    try:
        present = path.is_file()
        actual_bytes = path.stat().st_size if present else None
    except OSError:
        present, actual_bytes = False, None
    size_matches = present and actual_bytes == expected_bytes
    pins[label] = {
        "path": str(path),
        "present": present,
        "bytes": actual_bytes,
        "expected_bytes": expected_bytes,
        "size_matches": size_matches,
    }
    if not present:
        missing.append(f"{label} is missing: {path}")
    elif not size_matches:
        missing.append(f"{label} has {actual_bytes} bytes; expected {expected_bytes}")


def _trellis_node_copy_bytes() -> int:
    manifest = json.loads(TRELLIS_CUSTOM_NODE_LOCK_PATH.read_text(encoding="utf-8"))
    nodes = manifest.get("nodes") if isinstance(manifest, dict) else None
    if not isinstance(nodes, dict):
        raise ValueError("node lock has no nodes object")
    total = 0
    for name in TRELLIS_CUSTOM_NODE_NAMES:
        entry = nodes.get(name)
        files = entry.get("files") if isinstance(entry, dict) else None
        if not isinstance(files, list):
            raise ValueError(f"node lock has no file list for {name}")
        for item in files:
            size = item.get("bytes") if isinstance(item, dict) else None
            if type(size) is not int or size < 0:
                raise ValueError(f"node lock has an invalid size for {name}")
            total += size
    return total


def _python_runtime_versions(python_exe: Path) -> dict[str, str | None]:
    code = (
        "import importlib.metadata, json, sys\n"
        "try:\n"
        " torch = importlib.metadata.version('torch')\n"
        "except importlib.metadata.PackageNotFoundError:\n"
        " torch = None\n"
        "print(json.dumps({'python': '.'.join(map(str, sys.version_info[:3])), 'torch': torch}))\n"
    )
    return_code, output = _run_bounded(
        [str(python_exe), "-I", "-c", code], _BINARY_TIMEOUT_SECONDS
    )
    if return_code != 0:
        raise RuntimeError("configured Python version probe exited unsuccessfully")
    try:
        versions = json.loads(output.decode("utf-8").strip())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("configured Python version probe returned invalid JSON") from exc
    if (not isinstance(versions, dict) or not isinstance(versions.get("python"), str)
            or versions.get("torch") is not None and not isinstance(versions["torch"], str)):
        raise ValueError("configured Python version probe returned an invalid result")
    return versions


_VULKAN_DEVICE_LINE = re.compile(
    r"^\s*(?P<index>\d+)\s+(?P<device_id>[0-9A-Fa-f]{1,8}/[0-9A-Fa-f]{1,8}/[0-9A-Fa-f]+)\s+(?P<name>.+?)\s*$"
)
_SOFTWARE_RASTERIZER_TOKENS = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "microsoft basic render",
    "software",
)
_INTEGRATED_GPU_TOKENS = (
    "890m",
    "880m",
    "780m",
    "760m",
    "740m",
    "680m",
    "660m",
    "610m",
    "vega",
    "apu",
    "integrated",
    "radeon(tm) graphics",
    "uhd graphics",
    "iris",
    "hd graphics",
)
_DISCRETE_AMD_TOKENS = ("rx ", "radeon rx", "radeon pro", "pro w", "instinct", "vega frontier")


def _classify_vulkan_adapter(vendor_hex: str, name: str) -> tuple[int, str]:
    """Return ``(preference_rank, tier_label)``; lower rank is preferred."""
    lowered = name.casefold()
    vendor = vendor_hex.casefold()
    if any(token in lowered for token in _SOFTWARE_RASTERIZER_TOKENS):
        return (4, "software")
    if any(token in lowered for token in _INTEGRATED_GPU_TOKENS):
        return (3, "integrated")
    if vendor == "10de" or any(token in lowered for token in ("nvidia", "geforce", "rtx", "quadro", "tesla")):
        return (0, "discrete")
    if vendor == "1002" and any(token in lowered for token in _DISCRETE_AMD_TOKENS):
        return (1, "discrete")
    if vendor == "8086" and "arc" in lowered:
        return (1, "discrete")
    if vendor == "8086":
        return (3, "integrated")
    if vendor == "1002":
        return (2, "discrete")
    return (2, "discrete")


def parse_blender_vulkan_adapters(text: str) -> list[dict[str, Any]]:
    """Parse ``blender --gpu-backend vulkan --gpu-device help`` adapter lines."""
    adapters: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = _VULKAN_DEVICE_LINE.match(line)
        if match is None:
            continue
        device_id = match.group("device_id")
        vendor_hex = device_id.split("/", 1)[0].lower()
        name = match.group("name").strip()
        rank, tier = _classify_vulkan_adapter(vendor_hex, name)
        adapters.append({
            "index": int(match.group("index")),
            "device_id": device_id,
            "name": name,
            "vendor_hex": vendor_hex,
            "tier": tier,
            "_rank": rank,
        })
    return adapters


def select_preferred_vulkan_adapter(
    adapters: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Prefer a discrete NVIDIA/AMD GPU over integrated/software adapters."""
    if not adapters:
        return None
    best = min(
        adapters,
        key=lambda item: (
            item.get("_rank", _classify_vulkan_adapter(
                str(item.get("vendor_hex", "")), str(item.get("name", ""))
            )[0]),
            int(item.get("index", 0)),
        ),
    )
    return {key: value for key, value in best.items() if key != "_rank"}


def probe_blender_vulkan_adapters(executable: Path) -> dict[str, Any]:
    """Query Blender's Vulkan GPU adapters without starting a render."""
    command = [
        str(executable), "--background", "--factory-startup", "--disable-autoexec",
        "--gpu-backend", "vulkan", "--gpu-device", "help",
    ]
    try:
        return_code, output = _run_bounded(command, _BINARY_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "blocked",
            "adapters": [],
            "selected_device_id": None,
            "selected_name": None,
            "selected_tier": None,
            "message": f"Blender Vulkan adapter probe failed or timed out: {exc}",
        }
    text = output.decode("utf-8", errors="replace")
    parsed = parse_blender_vulkan_adapters(text)
    selected = select_preferred_vulkan_adapter(parsed)
    adapters = [{k: v for k, v in item.items() if k != "_rank"} for item in parsed]
    if return_code != 0:
        tail = text[-600:].strip() or f"exit code {return_code}"
        return {
            "status": "blocked",
            "adapters": adapters,
            "selected_device_id": selected["device_id"] if selected else None,
            "selected_name": selected["name"] if selected else None,
            "selected_tier": selected["tier"] if selected else None,
            "message": f"Blender Vulkan adapter probe returned exit code {return_code}: {tail}",
        }
    if not adapters:
        return {
            "status": "skipped",
            "adapters": [],
            "selected_device_id": None,
            "selected_name": None,
            "selected_tier": None,
            "message": "Blender did not list any Vulkan GPU adapters.",
        }
    assert selected is not None
    return {
        "status": "ok",
        "adapters": adapters,
        "selected_device_id": selected["device_id"],
        "selected_name": selected["name"],
        "selected_tier": selected["tier"],
        "message": (
            f"Detected {len(adapters)} Vulkan adapter(s); preferred "
            f"{selected['tier']} GPU {selected['name']!r} ({selected['device_id']})."
        ),
    }


def check_blender_render_device(
    settings: Settings, *, run_probe: bool = True
) -> dict[str, Any]:
    """Inspect Blender's Vulkan GPU configuration and available adapters."""
    configured = settings.binaries.blender_vulkan_device
    blender = resolve_executable(settings.binaries.blender_exe)
    if blender is None:
        return _check(
            "blender_render_device",
            "blocked",
            "Blender executable is unavailable.",
            configured_vulkan_device=configured,
        )
    if not run_probe:
        return _check(
            "blender_render_device",
            "warning",
            f"Configured binaries.blender_vulkan_device={configured!r} is unverified (not probed)."
            if configured is not None
            else (
                "binaries.blender_vulkan_device is unset (not probed). "
                "Run `shotwright setup --stage blender` to detect and pin binaries.blender_vulkan_device."
            ),
            configured_vulkan_device=configured,
        )
    probe = probe_blender_vulkan_adapters(blender)
    adapters = probe["adapters"]
    selected_id = probe["selected_device_id"]
    selected_name = probe["selected_name"]
    selected_tier = probe["selected_tier"]
    if probe.get("status") != "ok" or not adapters:
        if configured is not None:
            return _check(
                "blender_render_device",
                "warning",
                f"Configured binaries.blender_vulkan_device={configured!r} is unverified; "
                f"{probe['message']}",
                configured_vulkan_device=configured,
                adapters=adapters,
                selected_device_id=selected_id or configured,
            )
        return _check(
            "blender_render_device",
            "skipped" if probe["status"] == "skipped" else "blocked",
            f"binaries.blender_vulkan_device is unset; {probe['message']}",
            configured_vulkan_device=None,
            adapters=adapters,
            selected_device_id=None,
        )
    matched = (
        next((item for item in adapters if item["device_id"] == configured), None)
        if configured is not None
        else None
    )
    if configured is not None and matched is None:
        return _check(
            "blender_render_device",
            "blocked",
            f"Configured binaries.blender_vulkan_device={configured!r} does not match any "
            f"detected Vulkan adapter; preferred is {selected_name!r} ({selected_id}).",
            configured_vulkan_device=configured,
            adapters=adapters,
            selected_device_id=selected_id,
            selected_name=selected_name,
            selected_tier=selected_tier,
        )
    if configured is None:
        has_integrated = any(item["tier"] == "integrated" for item in adapters)
        if has_integrated and selected_tier == "discrete":
            engine_probe = _check_blender_engine(blender, settings)
            if engine_probe.get("status") == "ok":
                resolved_renderer = str(engine_probe.get("renderer") or selected_name)
                renderer_matches_discrete = (
                    resolved_renderer.casefold() == selected_name.casefold()
                    or selected_name.casefold() in resolved_renderer.casefold()
                )
                if renderer_matches_discrete:
                    return _check(
                        "blender_render_device",
                        "warning",
                        f"binaries.blender_vulkan_device is unset, though Blender resolves "
                        f"{resolved_renderer!r} ({selected_id}). Run `shotwright setup --stage blender` "
                        f"to pin binaries.blender_vulkan_device={selected_id!r}.",
                        configured_vulkan_device=None,
                        render_device=resolved_renderer,
                        render_device_tier=selected_tier,
                        adapters=adapters,
                        selected_device_id=selected_id,
                        selected_name=selected_name,
                        selected_tier=selected_tier,
                    )
            return _check(
                "blender_render_device",
                "blocked",
                f"binaries.blender_vulkan_device is unset on a multi-GPU host with an integrated "
                f"adapter; Blender may select the integrated GPU instead of {selected_name!r} "
                f"({selected_id}). Run `shotwright setup --stage blender` or set "
                f"binaries.blender_vulkan_device={selected_id!r}.",
                configured_vulkan_device=None,
                adapters=adapters,
                selected_device_id=selected_id,
                selected_name=selected_name,
                selected_tier=selected_tier,
            )
        return _check(
            "blender_render_device",
            "ok",
            f"binaries.blender_vulkan_device is unset; detected {selected_name!r} ({selected_id}).",
            configured_vulkan_device=None,
            adapters=adapters,
            selected_device_id=selected_id,
            selected_name=selected_name,
            selected_tier=selected_tier,
        )
    assert matched is not None
    if matched["tier"] == "integrated" and selected_tier == "discrete" and selected_id != configured:
        return _check(
            "blender_render_device",
            "blocked",
            f"Configured binaries.blender_vulkan_device={configured!r} selects integrated "
            f"{matched['name']!r} instead of discrete {selected_name!r} ({selected_id}).",
            configured_vulkan_device=configured,
            render_device=matched["name"],
            render_device_tier=matched["tier"],
            adapters=adapters,
            selected_device_id=selected_id,
            selected_name=selected_name,
            selected_tier=selected_tier,
        )
    return _check(
        "blender_render_device",
        "ok",
        f"Configured Vulkan device {configured!r}: {matched['name']} ({matched['tier']}).",
        configured_vulkan_device=configured,
        render_device=matched["name"],
        render_device_tier=matched["tier"],
        adapters=adapters,
        selected_device_id=configured,
        selected_name=matched["name"],
        selected_tier=matched["tier"],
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


def _directory_size_bytes(root: Path) -> int:
    total = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        continue
        except OSError:
            raise
    return total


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
