"""Phase 4 setup readiness gating for the manifest and MCP adapter."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import manifest as manifest_module
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS, Operation
from orchestrator.platform import setup as setup_status_module
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.platform.settings import Settings

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER


def _status_provider(overrides: dict[str, str], calls: list[bool] | None = None):
    def provide(_settings: Settings) -> dict[str, Any]:
        if calls is not None:
            calls.append(True)
        return {
            "stages": [
                {
                    "stage": spec.stage_id,
                    "status": overrides.get(spec.stage_id, "ready"),
                    "reason": f"{spec.stage_id} test status: {overrides.get(spec.stage_id, 'ready')}",
                }
                for spec in STAGE_REGISTRY
            ]
        }

    return provide


def _make_app(settings: Settings, overrides: dict[str, str], status_calls: list[bool] | None = None):
    return create_app(
        settings=settings,
        token=TOKEN,
        setup_status_provider=_status_provider(overrides, status_calls),
    )


def _rpc(method: str, *, request_id: int = 1, params: Any = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


class _AppTransport:
    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.calls: list[tuple[str, str]] = []

    def request(self, method: str, path: str, *, query=None, json_body=None) -> mcp.HttpResponse:
        self.calls.append((method, path))
        response = self.client.request(
            method,
            path,
            params=query,
            json=json_body,
            headers={TOKEN_HEADER: TOKEN},
        )
        return mcp.HttpResponse(
            response.status_code,
            response.headers.get("content-type", ""),
            response.content,
        )


def _tool_names(manifest: dict[str, Any]) -> set[str]:
    return {item["name"] for item in manifest["tools"]}


@pytest.mark.parametrize("status", ["skipped", "missing", "misconfigured"])
def test_unready_required_stage_hides_tool_from_manifest_and_mcp_list(
    settings: Settings, status: str,
) -> None:
    app = _make_app(settings, {"trellis": status})
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest_response = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN})
        assert manifest_response.status_code == 200
        manifest = manifest_response.json()
        assert "generate_prop_mesh" not in _tool_names(manifest)
        blockers = manifest["hidden_tools"]["generate_prop_mesh"]
        assert {row["stage"] for row in blockers} >= {"trellis"}
        assert all(row["status"] == status for row in blockers)

        server = mcp.McpServer(_AppTransport(client))
        listed = server.handle(_rpc("tools/list"))
        assert listed is not None
        mcp_names = {item["name"] for item in listed["result"]["tools"]}
        assert "pipeline_generate_prop_mesh" not in mcp_names
        expected_mcp_names = {
            f"pipeline_{item['name']}"
            for item in manifest["tools"]
            if item["http"]["body"] != "multipart"
        } | {"read_reference"}  # the one local, always-available tool
        assert mcp_names == expected_mcp_names

        call = server.handle(_rpc(
            "tools/call",
            request_id=2,
            params={"name": "pipeline_generate_prop_mesh", "arguments": {}},
        ))
        assert call is not None
        result = call["result"]
        assert result["isError"] is True
        message = result["content"][0]["text"]
        assert "generate_prop_mesh" in message
        assert "trellis" in message
        assert status in message
        assert "trellis test status" in message
        assert "pipeline_setup_status" in message


def test_ready_required_stage_publishes_its_tool(settings: Settings) -> None:
    # Other stages may be unavailable; this operation only depends on TRELLIS.
    app = _make_app(settings, {spec.stage_id: "skipped" for spec in STAGE_REGISTRY} | {"trellis": "ready"})
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
        assert "generate_prop_mesh" in _tool_names(manifest)
        assert "generate_prop_mesh" not in manifest["hidden_tools"]
        listed = mcp.McpServer(_AppTransport(client)).handle(_rpc("tools/list"))
        assert listed is not None
        assert "pipeline_generate_prop_mesh" in {
            item["name"] for item in listed["result"]["tools"]
        }



def test_call_rechecks_stage_that_became_blocked_after_list(settings: Settings) -> None:
    statuses = {"trellis": "ready"}
    status_calls: list[bool] = []
    app = _make_app(settings, statuses, status_calls)
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        transport = _AppTransport(client)
        server = mcp.McpServer(transport)
        listed = server.handle(_rpc("tools/list"))
        assert listed is not None
        assert "pipeline_generate_prop_mesh" in {
            item["name"] for item in listed["result"]["tools"]
        }
        listed_status_checks = len(status_calls)

        statuses["trellis"] = "missing"
        response = server.handle(_rpc(
            "tools/call",
            request_id=2,
            params={
                "name": "pipeline_generate_prop_mesh",
                "arguments": {"project_id": "p1", "payload": {}},
            },
        ))

        assert response is not None
        result = response["result"]
        assert result["isError"] is True
        message = result["content"][0]["text"]
        assert "generate_prop_mesh" in message
        assert "trellis" in message and "missing" in message
        assert "trellis test status: missing" in message
        assert len(status_calls) > listed_status_checks
        assert ("POST", "/projects/p1/props/meshes") not in transport.calls


def test_call_rechecks_hidden_stage_that_became_ready_after_list(settings: Settings) -> None:
    statuses = {"trellis": "skipped"}
    status_calls: list[bool] = []
    app = _make_app(settings, statuses, status_calls)
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        transport = _AppTransport(client)
        server = mcp.McpServer(transport)
        listed = server.handle(_rpc("tools/list"))
        assert listed is not None
        assert "pipeline_generate_prop_mesh" not in {
            item["name"] for item in listed["result"]["tools"]
        }
        listed_status_checks = len(status_calls)

        statuses["trellis"] = "ready"
        response = server.handle(_rpc(
            "tools/call",
            request_id=2,
            params={
                "name": "pipeline_generate_prop_mesh",
                "arguments": {"project_id": "p1", "payload": {}},
            },
        ))

        assert response is not None
        assert "result" in response
        message = response["result"]["content"][0]["text"]
        assert "trellis test status: skipped" not in message
        assert len(status_calls) > listed_status_checks
        assert ("POST", "/projects/p1/props/meshes") in transport.calls


def test_call_for_stage_independent_tool_does_not_recheck_status(settings: Settings) -> None:
    status_calls: list[bool] = []
    app = _make_app(
        settings,
        {spec.stage_id: "skipped" for spec in STAGE_REGISTRY},
        status_calls,
    )
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        transport = _AppTransport(client)
        server = mcp.McpServer(transport)
        listed = server.handle(_rpc("tools/list"))
        assert listed is not None
        listed_status_checks = len(status_calls)

        response = server.handle(_rpc(
            "tools/call",
            request_id=2,
            params={"name": "pipeline_health", "arguments": {}},
        ))

        assert response is not None
        assert response["result"]["isError"] is False
        assert len(status_calls) == listed_status_checks
        assert ("GET", "/health") in transport.calls



def test_hidden_h3_call_reports_every_blocking_stage(settings: Settings) -> None:
    statuses = {"minimax_h3": "misconfigured", "ffmpeg": "missing"}
    app = _make_app(settings, statuses)
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
        assert "generate_h3_candidate" not in _tool_names(manifest)
        blockers = manifest["hidden_tools"]["generate_h3_candidate"]
        blocker_rows = {row["stage"]: row for row in blockers}
        assert {"minimax_h3", "ffmpeg"} <= blocker_rows.keys()
        assert blocker_rows["minimax_h3"]["status"] == "misconfigured"
        assert blocker_rows["ffmpeg"]["status"] == "missing"

        server = mcp.McpServer(_AppTransport(client))
        call = server.handle(_rpc(
            "tools/call",
            params={"name": "pipeline_generate_h3_candidate", "arguments": {}},
        ))
        assert call is not None
        result = call["result"]
        assert result["isError"] is True
        message = result["content"][0]["text"]
        for stage, status in statuses.items():
            assert stage in message
            assert status in message
            assert f"{stage} test status: {status}" in message
        assert "pipeline_setup_status" in message


def test_new_mcp_server_lists_tools_after_stage_becomes_ready(settings: Settings) -> None:
    statuses = {"trellis": "skipped"}
    app = _make_app(settings, statuses)
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        first_server = mcp.McpServer(_AppTransport(client))
        first = first_server.handle(_rpc("tools/list"))
        assert first is not None
        assert "pipeline_generate_prop_mesh" not in {
            item["name"] for item in first["result"]["tools"]
        }

        statuses["trellis"] = "ready"
        reconnected_server = mcp.McpServer(_AppTransport(client))
        reconnected = reconnected_server.handle(_rpc("tools/list"))
        assert reconnected is not None
        assert "pipeline_generate_prop_mesh" in {
            item["name"] for item in reconnected["result"]["tools"]
        }

def test_operations_without_stage_requirements_remain_published(settings: Settings) -> None:
    app = _make_app(settings, {spec.stage_id: "skipped" for spec in STAGE_REGISTRY})
    no_stage_names = {"setup_status", "doctor", "health", "list_projects"}
    declarations = {operation.name: operation for operation in OPERATIONS}
    assert all(not declarations[name].requires_stages for name in no_stage_names)

    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
        assert no_stage_names <= _tool_names(manifest)
        listed = mcp.McpServer(_AppTransport(client)).handle(_rpc("tools/list"))
        assert listed is not None
        names = {item["name"] for item in listed["result"]["tools"]}
        assert {f"pipeline_{name}" for name in no_stage_names} <= names


def test_stable_audio_tool_is_hidden_when_ffmpeg_is_missing(settings: Settings) -> None:
    app = _make_app(settings, {"ffmpeg": "missing"})
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
        assert "generate_stable_audio" not in _tool_names(manifest)
        blockers = manifest["hidden_tools"]["generate_stable_audio"]
        assert {row["stage"] for row in blockers} >= {"ffmpeg"}
        assert next(row for row in blockers if row["stage"] == "ffmpeg")["status"] == "missing"


def test_stable_audio_uses_comfyui_install_without_image_weights(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    comfy_root = tmp_path / "comfyui"
    embedded_python = comfy_root / "python_embeded" / "python.exe"
    embedded_python.parent.mkdir(parents=True)
    embedded_python.write_bytes(b"fixture embedded python")

    ffmpeg = tmp_path / "ffmpeg.exe"
    ffprobe = tmp_path / "ffprobe.exe"
    ffmpeg.write_bytes(b"fixture ffmpeg")
    ffprobe.write_bytes(b"fixture ffprobe")
    import orchestrator.service.stable_audio as stable_audio_service
    from orchestrator.adapters.comfyui.profiles import PinSpec

    checkpoint = tmp_path / "weights" / "checkpoints" / "stable_audio_3_medium.safetensors"
    text_encoder = tmp_path / "weights" / "text_encoders" / "t5gemma_b_b_ul2.safetensors"
    ckpt_data = b"tiny stable audio checkpoint"
    encoder_data = b"tiny stable audio text encoder"
    fake_pins = (
        PinSpec(
            role="checkpoint",
            category="checkpoints",
            file_name=checkpoint.name,
            sha256=hashlib.sha256(ckpt_data).hexdigest(),
            source="test:checkpoint",
            license_id="test",
            bytes=len(ckpt_data),
        ),
        PinSpec(
            role="text_encoder",
            category="text_encoders",
            file_name=text_encoder.name,
            sha256=hashlib.sha256(encoder_data).hexdigest(),
            source="test:text-encoder",
            license_id="test",
            bytes=len(encoder_data),
        ),
    )
    monkeypatch.setattr(stable_audio_service, "STABLE_AUDIO_PINS", fake_pins)
    checkpoint.parent.mkdir(parents=True)
    text_encoder.parent.mkdir(parents=True)
    checkpoint.write_bytes(ckpt_data)
    text_encoder.write_bytes(encoder_data)
    missing_image_weights = tmp_path / "missing-image-weights"

    binaries = settings.binaries.model_copy(update={
        "comfyui_root": comfy_root,
        "ffmpeg_exe": ffmpeg,
    })
    image_models = settings.image_models.model_copy(update={"weights_dir": missing_image_weights})
    stable_audio = settings.stable_audio.model_copy(update={
        "enabled": True,
        "required_vram_gb": 1.0,
        "required_ram_gb": 1.0,
        "required_disk_gb": 1.0,
        "checkpoint_path": checkpoint,
        "text_encoder_path": text_encoder,
    })
    configured = settings.model_copy(update={
        "binaries": binaries,
        "image_models": image_models,
        "stable_audio": stable_audio,
    })

    original_check_binary = setup_status_module.doctor.check_binary

    def check_binary(name: str, path: Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if name in {"ffmpeg", "ffprobe"}:
            return {"status": "ok", "path": str(path), "message": f"{name} fixture is ready"}
        return original_check_binary(name, path, *args, **kwargs)

    monkeypatch.setattr(setup_status_module.doctor, "check_binary", check_binary)

    app = create_app(
        settings=configured, token=TOKEN,
        setup_status_provider=lambda candidate: setup_status_module.get_setup_status(
            candidate, repo_root=tmp_path,
        ),
    )
    manifest = manifest_module.build_manifest(app)
    stages = {
        row["stage"]: row
        for row in setup_status_module.get_setup_status(configured, repo_root=tmp_path)["stages"]
    }

    assert stages["stable_audio"]["status"] == "ready"
    assert stages["ffmpeg"]["status"] == "ready"
    assert stages["comfyui"]["status"] != "ready"
    assert "generate_stable_audio" in _tool_names(manifest)
    assert "generate_stable_audio" not in manifest["hidden_tools"]


def test_stable_audio_status_reports_missing_comfyui_install(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_root = tmp_path / "missing-comfyui"
    stable_audio = settings.stable_audio.model_copy(update={
        "enabled": True,
        "required_vram_gb": 1.0,
        "required_ram_gb": 1.0,
        "required_disk_gb": 1.0,
        "checkpoint_path": tmp_path / "checkpoint.safetensors",
        "text_encoder_path": tmp_path / "text-encoder.safetensors",
    })
    binaries = settings.binaries.model_copy(update={"comfyui_root": missing_root})
    configured = settings.model_copy(update={"binaries": binaries, "stable_audio": stable_audio})
    monkeypatch.setattr(
        setup_status_module.doctor,
        "check_stable_audio",
        lambda _settings: pytest.fail("Stable Audio weights were checked without ComfyUI"),
    )

    stages = {
        row["stage"]: row
        for row in setup_status_module.get_setup_status(configured, repo_root=tmp_path)["stages"]
    }
    assert stages["stable_audio"]["status"] == "missing"
    assert "ComfyUI" in stages["stable_audio"]["reason"]
    assert str(missing_root) in stages["stable_audio"]["reason"]



def test_hidden_tool_still_has_http_route_and_cli_command(settings: Settings) -> None:
    app = _make_app(settings, {"trellis": "skipped"})
    route_path = "/projects/{project_id}/props/meshes"
    assert "post" in app.openapi()["paths"][route_path]

    from .test_parity import _cli, _command_names

    cli_names = _command_names(_cli())
    assert {"generate_prop_mesh", "generate-prop-mesh"} & cli_names


def test_initialize_explains_unready_stage_tools() -> None:
    server = mcp.McpServer(object())  # initialize is local and makes no transport request
    response = server.handle(_rpc("initialize"))
    assert response is not None
    instructions = response["result"]["instructions"].lower()
    assert "hidden" in instructions
    assert "setup_status" in instructions
    assert "enable" in instructions


def test_operation_declaration_rejects_unknown_required_stage() -> None:
    with pytest.raises(ValueError, match="stage"):
        Operation(
            "bad_stage_declaration",
            "GET",
            "/__test__/bad-stage",
            "",
            False,
            "test",
            None,
            lambda _context, _payload: None,
            requires_stages=("trelis_typo",),
        )
