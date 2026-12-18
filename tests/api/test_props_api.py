"""HTTP, operation registry, real store registration and MCP image envelope for props."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.domain.entities import Asset, GenerationRun, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.service.assets import register_asset_record
from orchestrator.store.json_store import ProjectStore
from tests.adapters.comfyui.test_trellis_contract import _PNG_1X1
from tests.api.conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER
from tests.api.test_mcp_adapter import AppTransport, _rpc, _tool_result
from tests.service import test_prop_mesh_and_register as prop_fixtures


def _on_event_loop() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class CaptureRunner:
    """Capture route submissions while keeping the HTTP/store code real."""

    def __init__(self) -> None:
        self.submissions: list[tuple[str, Any]] = []

    def submit(self, project_id: str, request: Any) -> SimpleNamespace:
        self.submissions.append((project_id, request))
        self.submitted_on_event_loop = _on_event_loop()
        payload = request.payload
        inner = payload.get("request") if isinstance(payload, dict) else None
        run_id = getattr(inner, "run_id", None) or getattr(payload, "run_id", None) or "prop-run"
        return SimpleNamespace(
            job_id="prop-job", state="queued", run_id=run_id,
            shot_id=None, episode_id=None, target_id=request.record_id,
        )


@pytest.fixture
def props_api(tmp_path: Path):
    project_root = tmp_path / "projects"
    project_path = project_root / "p1"
    project_path.mkdir(parents=True)
    settings = Settings.model_validate({"project_root": project_root})
    runner = CaptureRunner()
    app = create_app(settings=settings, token=TOKEN, job_runner=runner)
    root = ProjectRoot(project_path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="Props API fixture", output_profile="dvr-2005"), expected_version=0)
    client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)
    client.__enter__()
    try:
        yield client, app, settings, root, store, runner
    finally:
        client.__exit__(None, None, None)


def _auth() -> dict[str, str]:
    return {TOKEN_HEADER: TOKEN}


def _seed_reference(root: ProjectRoot, store: ProjectStore, *, asset_id: str = "ref-1") -> Asset:
    relative = f"props/references/{asset_id}/ref-run-1/reference.png"
    root.write_bytes(relative, _PNG_1X1)
    checksum = hashlib.sha256(_PNG_1X1).hexdigest()
    with store.command():
        asset = register_asset_record(
            store, file_path=relative, asset_id=asset_id, asset_type="reference",
            generated=True, provider="comfyui-z-image", license="Apache-2.0",
            model_or_voice_license="Z-Image text encoder, VAE and RealGen LoRA: Apache-2.0",
            reuse_scope="project", expected_version=0, expected_checksum=checksum,
        )
        store.save(GenerationRun(
            run_id="ref-run-1", tool="comfyui", tool_version="fixture", invocation="{}",
            seed=7, output_paths=[relative], output_hashes={relative: checksum}, status="completed",
        ), expected_version=0)
    return asset


def test_prop_operations_have_contract_paths_and_image_read_metadata(props_api) -> None:
    _client, app, *_ = props_api
    from orchestrator.api.routes import OPERATIONS

    operations = {operation.name: operation for operation in OPERATIONS}
    expected = {
        "generate_prop_reference": ("POST", "/projects/{project_id}/props/references"),
        "get_prop_reference": ("GET", "/projects/{project_id}/props/references/{asset_id}"),
        "generate_prop_mesh": ("POST", "/projects/{project_id}/props/meshes"),
        "render_prop_turntable": ("POST", "/projects/{project_id}/props/meshes/{run_id}/turntable"),
        "get_prop_turntable": ("GET", "/projects/{project_id}/props/turntables/{turntable_run_id}"),
        "register_prop": ("POST", "/projects/{project_id}/props/meshes/{run_id}/register"),
        "generate_surface_maps": ("POST", "/projects/{project_id}/props/surface-maps"),
    }
    for name, (method, path) in expected.items():
        assert (operations[name].method, operations[name].path) == (method, path)
    assert operations["get_prop_reference"].returns_images is True
    assert operations["get_prop_turntable"].returns_images is True
    assert operations["sample_references"].returns_images is True
    assert all(name in {route.name for route in app.routes} for name in expected)


def test_reference_submission_is_a_project_job_bound_to_its_asset_id(props_api) -> None:
    client, _app, _settings, _root, _store, runner = props_api
    response = client.post(
        "/projects/p1/props/references",
        json={"asset_id": "pan-reference", "subject": "a chipped enamel pan", "seed": 47},
        headers=_auth(),
    )
    assert response.status_code == 202, response.text
    assert runner.submitted_on_event_loop is False, "prop submission blocked the event loop"
    assert response.json()["state"] == "queued"
    assert response.json()["target_id"] == "pan-reference"
    assert response.json()["shot_id"] is None and response.json()["episode_id"] is None
    assert len(runner.submissions) == 1
    project_id, request = runner.submissions[0]
    assert project_id == "p1"
    assert request.binding == "project"
    assert request.record_id == "pan-reference" and request.record_version == 0
    assert request.episode_id is None
    # §5 / Amendment 2: reservations match generate_media, which reserves the profile's
    # VRAM and no RAM or disk unless the caller supplies them.
    assert request.required_vram_gb > 0
    assert request.required_ram_gb == 0.0 and request.required_disk_gb == 0.0
    composed = request.payload["request"].image_request
    assert composed.asset_id == "pan-reference" and composed.seed == 47
    assert "documentary product photograph" in composed.prompt.lower()


def test_reference_target_collision_is_rejected_before_job_submission(props_api) -> None:
    client, _app, _settings, _root, store, runner = props_api
    store.save(Asset(asset_id="taken-ref", type="reference", generated=False, license="CC0"),
               expected_version=0)
    before = sorted(path.relative_to(store._root.path).as_posix()
                    for path in store._root.path.rglob("*") if path.is_file())
    response = client.post(
        "/projects/p1/props/references",
        json={"asset_id": "taken-ref", "subject": "a chipped pot", "seed": 1},
        headers=_auth(),
    )
    assert response.status_code == 409, response.text
    assert runner.submissions == []
    after = sorted(path.relative_to(store._root.path).as_posix()
                   for path in store._root.path.rglob("*") if path.is_file())
    assert after == before


def test_get_prop_reference_uses_real_registration_and_returns_verified_image_envelope(props_api) -> None:
    client, _app, _settings, root, store, _runner = props_api
    asset = _seed_reference(root, store)
    response = client.get("/projects/p1/props/references/ref-1", headers=_auth())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["asset_id"] == asset.asset_id
    assert body["checksum"] == asset.checksum
    assert body["images"] == [{
        # A1.9 requires a descriptive label but does not prescribe its exact wording.
        "label": "Generated prop reference: ref-1", "mime_type": "image/png",
        "data_base64": base64.b64encode(_PNG_1X1).decode("ascii"),
    }]
    reopened = ProjectStore(ProjectRoot(root.path))
    assert reopened.load(Asset, "ref-1").checksum == asset.checksum
    assert reopened.load(GenerationRun, "ref-run-1").status == "completed"


def test_mcp_reads_the_flagged_prop_image_envelope_and_strips_base64_from_text(props_api) -> None:
    client, _app, *_ = props_api
    from orchestrator.api import mcp

    _seed_reference(props_api[3], props_api[4])
    server = mcp.McpServer(AppTransport(client))
    listed = server.handle(_rpc("tools/list"))
    assert listed is not None
    manifest_tool = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
    raw_tool = next(item for item in manifest_tool["tools"] if item["name"] == "get_prop_reference")
    assert raw_tool["returns_images"] is True

    response = server.handle(_rpc(
        "tools/call",
        params={"name": "pipeline_get_prop_reference", "arguments": {"project_id": "p1", "asset_id": "ref-1"}},
    ))
    assert response is not None
    result = _tool_result(response)
    assert result["isError"] is False
    assert result["content"][0]["type"] == "text"
    text = result["content"][0]["text"]
    assert "data_base64" not in text
    assert json.loads(text)["body"]["asset_id"] == "ref-1"
    assert result["content"][1] == {
        "type": "image", "data": base64.b64encode(_PNG_1X1).decode("ascii"), "mimeType": "image/png",
    }


def test_sample_references_keeps_the_existing_mcp_response_shape() -> None:
    from orchestrator.api import mcp

    payload = {
        "reference_id": "mood-1",
        "frames": [{"at_sec": 1.25, "mime_type": "image/jpeg", "data_base64": "c2FtcGxlLWZyYW1l"}],
    }
    response = mcp.HttpResponse(200, "application/json", json.dumps(payload).encode("utf-8"))
    rendered = mcp._render_reference_samples(response)
    assert rendered["isError"] is False
    assert rendered["content"] == [
        {"type": "text", "text": json.dumps({
            "http_status": 200,
            "body": {"reference_id": "mood-1", "frames": [{"at_sec": 1.25, "mime_type": "image/jpeg"}]},
        }, ensure_ascii=False)},
        {"type": "image", "data": "c2FtcGxlLWZyYW1l", "mimeType": "image/jpeg"},
    ]


def test_register_prop_api_persists_asset_and_model_frame_for_reopening(props_api) -> None:
    client, _app, _settings, root, store, _runner = props_api
    prop_fixtures._save_reference(root, store)
    prop_fixtures._save_mesh_and_turntable(root, store)
    response = client.post(
        "/projects/p1/props/meshes/mesh-run-1/register",
        json={
            "asset_id": "api-prop", "front_yaw_deg": 180,
            "nominal_dimensions_m": [0.4, 0.3, 0.2],
            "turntable_run_id": "turntable-1", "expected_version": 0,
        },
        headers=_auth(),
    )
    assert response.status_code == 200, response.text
    reopened = ProjectStore(ProjectRoot(root.path))
    asset = reopened.load(Asset, "api-prop")
    assert asset.model_frame.front_yaw_deg == 180
    assert asset.model_frame.source_run_id == "mesh-run-1"
    assert asset.model_frame.turntable_run_id == "turntable-1"
    assert response.json()["model_frame"]["sheet_sha256"] == asset.model_frame.sheet_sha256


def test_prop_api_rejects_invalid_and_unknown_requests_without_submitting(props_api) -> None:
    client, _app, _settings, _root, _store, runner = props_api
    invalid = client.post(
        "/projects/p1/props/references",
        json={"asset_id": "bad/id", "subject": "a pan", "seed": 1}, headers=_auth(),
    )
    missing_project = client.post(
        "/projects/missing/props/references",
        json={"asset_id": "good-id", "subject": "a pan", "seed": 1}, headers=_auth(),
    )
    assert invalid.status_code == 422
    assert missing_project.status_code == 404
    assert runner.submissions == []
