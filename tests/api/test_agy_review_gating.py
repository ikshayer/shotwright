"""Any-of stage gating for agy/Qwen audio review across manifest and MCP listing."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.platform.settings import Settings
from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER


def _status_provider(statuses: dict[str, str]):
    def provide(_settings: Settings) -> dict[str, Any]:
        return {
            "stages": [
                {"stage": stage.stage_id,
                 "status": statuses.get(stage.stage_id, "ready"),
                 "reason": f"{stage.stage_id} fixture status"}
                for stage in STAGE_REGISTRY
            ]
        }
    return provide


class _Transport:
    def __init__(self, client: TestClient) -> None:
        self.client = client

    def request(self, method: str, path: str, *, query=None, json_body=None) -> mcp.HttpResponse:
        response = self.client.request(
            method, path, params=query, json=json_body, headers={TOKEN_HEADER: TOKEN},
        )
        return mcp.HttpResponse(
            response.status_code,
            response.headers.get("content-type", ""),
            response.content,
        )


def _rpc() -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}


def _tools(settings: Settings, statuses: dict[str, str]) -> tuple[dict[str, Any], set[str]]:
    app = create_app(settings, TOKEN, setup_status_provider=_status_provider(statuses))
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
        response = mcp.McpServer(_Transport(client)).handle(_rpc())
        assert response is not None
        listed = {row["name"] for row in response["result"]["tools"]}
        return manifest, listed


def test_review_audio_declares_ffmpeg_all_of_and_one_backend_any_of() -> None:
    operation = next(row for row in OPERATIONS if row.name == "review_audio")
    assert operation.requires_stages == ("ffmpeg",)
    assert operation.requires_any_stages == ("agy_review", "qwen_review")


def test_review_audio_is_visible_if_either_review_backend_is_ready(settings: Settings) -> None:
    for statuses in (
        {"agy_review": "ready", "qwen_review": "skipped"},
        {"agy_review": "skipped", "qwen_review": "ready"},
    ):
        manifest, listed = _tools(settings, statuses)
        assert "review_audio" in {tool["name"] for tool in manifest["tools"]}
        assert "pipeline_review_audio" in listed


def test_review_audio_is_hidden_if_ffmpeg_or_both_review_backends_are_unready(
    settings: Settings,
) -> None:
    manifest, listed = _tools(settings, {
        "ffmpeg": "missing", "agy_review": "ready", "qwen_review": "ready",
    })
    assert "review_audio" not in {tool["name"] for tool in manifest["tools"]}
    assert "pipeline_review_audio" not in listed

    manifest, listed = _tools(settings, {
        "agy_review": "skipped", "qwen_review": "misconfigured",
    })
    assert "review_audio" not in {tool["name"] for tool in manifest["tools"]}
    assert "pipeline_review_audio" not in listed
    assert manifest["hidden_tools"]["review_audio"]


def test_manifest_carries_any_of_metadata_for_generic_mcp_filtering(settings: Settings) -> None:
    manifest, _listed = _tools(settings, {"agy_review": "ready", "qwen_review": "skipped"})
    tool = next(tool for tool in manifest["tools"] if tool["name"] == "review_audio")
    assert tool["requires_stages"] == ["ffmpeg"]
    assert tool["requires_any_stages"] == ["agy_review", "qwen_review"]