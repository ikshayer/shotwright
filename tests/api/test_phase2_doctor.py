"""Independent FR-24 regressions for diagnostics through the shared entry points."""

from __future__ import annotations

import importlib
import json
import socket
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.platform.settings import Settings

from .conftest import TOKEN, TOKEN_HEADER, operations


def _report(*, blocked: bool = False) -> dict[str, Any]:
    return {
        "status": "blocked" if blocked else "ok",
        "checks": [{
            "name": "comfyui",
            "status": "blocked" if blocked else "ok",
            "message": "ComfyUI is stopped; start the owned worker." if blocked else "ComfyUI responds.",
        }],
    }


def _patch_doctor(
    monkeypatch: pytest.MonkeyPatch, report: dict[str, Any],
) -> list[tuple[Settings, bool]]:
    calls: list[tuple[Settings, bool]] = []

    def diagnose(
        settings: Settings, *, deep: bool = False, include_pins: bool = False,
    ) -> dict[str, Any]:
        calls.append((settings, deep))
        return report

    module = importlib.import_module("orchestrator.api.app")
    monkeypatch.setattr(module, "run_doctor", diagnose)
    return calls


def test_doctor_is_registered_with_boolean_deep_query(app: FastAPI) -> None:
    found = [operation for operation in operations(app) if operation.name == "doctor"]
    assert len(found) == 1, "doctor must use the shared operation registry"
    assert found[0].method == "GET" and found[0].path == "/doctor"
    parameters = app.openapi()["paths"]["/doctor"]["get"].get("parameters", [])
    deep = next(parameter for parameter in parameters if parameter["name"] == "deep")
    assert deep["in"] == "query"
    assert deep["schema"]["type"] == "boolean"
    assert deep["schema"].get("default") is False


@pytest.mark.parametrize("query,expected", [("", False), ("?deep=false", False), ("?deep=true", True)])
def test_doctor_http_passes_the_requested_depth(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch,
    query: str, expected: bool,
) -> None:
    report = _report()
    calls = _patch_doctor(monkeypatch, report)
    response = client.get("/doctor" + query, headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200, response.text
    assert response.json() == report
    assert calls == [(settings, expected)]


def test_doctor_returns_named_blockers_without_converting_them_to_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _report(blocked=True)
    _patch_doctor(monkeypatch, report)
    response = client.get("/doctor", headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200, response.text
    assert response.json() == report


def test_invalid_depth_is_rejected_before_diagnostics_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_doctor(monkeypatch, _report())
    response = client.get("/doctor?deep=perhaps", headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 422, response.text
    assert calls == []


def test_health_liveness_does_not_start_diagnostics(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_doctor(monkeypatch, _report(blocked=True))
    response = client.get("/health", headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok" and body["instance_id"] is None
    assert body["service"] == "shotwright"
    assert calls == []


def test_detailed_health_returns_dependency_failures(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _report(blocked=True)
    calls = _patch_doctor(monkeypatch, report)
    response = client.get("/health?detailed=true", headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["service"] == "shotwright"
    assert {key: body[key] for key in report} == report
    assert calls == [(settings, False)]


@pytest.mark.parametrize("path", ["/doctor", "/doctor?deep=true", "/health?detailed=true",
                                  "/health?detailed=false"])
def test_process_spawning_reads_require_the_loopback_token(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str,
) -> None:
    calls = _patch_doctor(monkeypatch, _report())
    response = client.get(path)
    assert response.status_code == 401, response.text
    assert calls == []


def test_plain_liveness_stays_open_without_a_token(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok" and body["instance_id"] is None
    assert body["service"] == "shotwright"


def test_health_reports_configured_instance_id_without_token(settings: Settings) -> None:
    from orchestrator.api.app import create_app

    instance_app = create_app(settings=settings, token=TOKEN, instance_id="inst-nonce-42")
    with TestClient(instance_app, base_url="http://127.0.0.1:8765") as instance_client:
        response = instance_client.get("/health")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "ok" and body["instance_id"] == "inst-nonce-42"
        assert body["service"] == "shotwright"


@pytest.mark.parametrize("blocked,exit_code", [(False, 0), (True, 1)])
def test_doctor_cli_emits_the_report_and_a_useful_exit_status(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, blocked: bool, exit_code: int,
) -> None:
    report = _report(blocked=blocked)
    calls = _patch_doctor(monkeypatch, report)
    cli = importlib.import_module("orchestrator.api.cli")
    result = CliRunner().invoke(
        cli.app, ["doctor", "--data", '{"deep":true}', "--json"],
        obj={"settings": settings},
    )
    assert result.exit_code == exit_code, result.output
    assert json.loads(result.output) == report
    assert calls == [(settings, True)]


def _offline_settings(settings: Settings, tmp_path: Path, *, blender: Path | None = None) -> Settings:
    # Keep the port reserved without listening so no unrelated local server can answer.
    # The caller retains the socket until run_doctor has completed.
    binaries = settings.binaries.model_copy(update={
        "blender_exe": blender or tmp_path / "missing-blender.exe",
        "ffmpeg_exe": tmp_path / "missing-ffmpeg.exe",
        "comfyui_root": tmp_path / "missing-comfyui",
    })
    return settings.model_copy(update={"binaries": binaries})


def _blocked_check(report: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [
        check for check in report["checks"]
        if name in str(check["name"]).lower() and check["status"] == "blocked"
    ]
    assert matches, f"{name} failure was not named in {report!r}"
    assert all(str(check.get("message", "")).strip() for check in matches)
    return matches[0]


def test_shallow_doctor_names_missing_binaries_and_stopped_comfyui(
    settings: Settings, tmp_path: Path,
) -> None:
    doctor = importlib.import_module("orchestrator.platform.doctor")
    configured = _offline_settings(settings, tmp_path)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserved:
        reserved.bind(("127.0.0.1", 0))
        configured.binaries.comfyui_port = reserved.getsockname()[1]
        report = doctor.run_doctor(configured, deep=False)
    assert report["status"] == "blocked"
    _blocked_check(report, "blender")
    _blocked_check(report, "ffmpeg")
    _blocked_check(report, "comfy")
    assert all(check["status"] in {"ok", "blocked", "skipped"} for check in report["checks"])


def test_an_existing_unsupported_binary_cannot_pass_the_blender_check(
    settings: Settings, tmp_path: Path,
) -> None:
    doctor = importlib.import_module("orchestrator.platform.doctor")
    configured = _offline_settings(settings, tmp_path, blender=Path(sys.executable))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserved:
        reserved.bind(("127.0.0.1", 0))
        configured.binaries.comfyui_port = reserved.getsockname()[1]
        report = doctor.run_doctor(configured, deep=False)
    assert report["status"] == "blocked"
    blender = _blocked_check(report, "blender")
    message = str(blender["message"]).lower()
    assert any(word in message for word in ("version", "blender", "unsupported", "expected"))
