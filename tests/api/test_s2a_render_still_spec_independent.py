"""S2a items 1 and 5 (outputs): render_still, render_preview text, list_shot_outputs latest.

Written from the S2a brief only. Blender and the GPU are never started: HTTP validation is
checked on a missing project (a validation failure is 422, an accepted body reaches the
project lookup and is 404), and the job lifecycle runs through the service runner with the
fake adapter.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import manifest as manifest_module
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import ASYNC_ADAPTER_OPERATIONS, OPERATIONS
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY

from .conftest import TOKEN, TOKEN_HEADER
from .test_mcp_adapter import AppTransport, _rpc

_AUTH = {TOKEN_HEADER: TOKEN}


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {
        "stages": [
            {"stage": spec.stage_id, "status": "ready", "reason": "test"}
            for spec in STAGE_REGISTRY
        ]
    }


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


def _operation(name: str):
    return next(op for op in OPERATIONS if op.name == name)


def _still_url() -> str:
    return _operation("render_still").path.format(project_id="nope", episode_id="e", shot_id="s")


def _post_still(client: TestClient, body: dict[str, Any]):
    return client.post(_still_url(), json=body, headers=_AUTH)


# --- existence on both surfaces -------------------------------------------------------


def test_render_still_is_a_post_async_gpu_adapter_operation() -> None:
    operation = _operation("render_still")
    assert operation.method == "POST"
    assert "render_still" in ASYNC_ADAPTER_OPERATIONS
    assert "blender" in tuple(operation.requires_stages)


def test_render_still_is_in_the_http_route_table(app: FastAPI) -> None:
    paths = app.openapi()["paths"]
    assert _operation("render_still").path in paths
    assert "post" in paths[_operation("render_still").path]


def test_render_still_is_an_asynchronous_mcp_tool_in_the_manifest(app: FastAPI) -> None:
    tools = {tool["name"]: tool for tool in manifest_module.build_manifest(app)["tools"]}
    assert "render_still" in tools
    assert tools["render_still"]["asynchronous"] is True
    assert "render_preview" in tools


def test_render_still_is_listed_by_the_mcp_server(client: TestClient) -> None:
    server = mcp.McpServer(AppTransport(client))
    response = server.handle(_rpc("tools/list"))
    names = {tool["name"] for tool in response["result"]["tools"]}
    assert "pipeline_render_still" in names


def test_render_preview_text_says_flat_grey_framing_and_points_to_render_still(
    app: FastAPI,
) -> None:
    tools = {tool["name"]: tool for tool in manifest_module.build_manifest(app)["tools"]}
    for text in (tools["render_preview"]["description"], _operation("render_preview").summary):
        lowered = text.casefold()
        assert "flat-grey" in lowered or "flat grey" in lowered
        assert "framing" in lowered
        assert "render_still" in text


def test_render_still_text_mentions_engines_and_the_job_result_fields(app: FastAPI) -> None:
    tools = {tool["name"]: tool for tool in manifest_module.build_manifest(app)["tools"]}
    text = tools["render_still"]["description"].casefold()
    for needle in ("cycles", "eevee", "output_id", "image_path"):
        assert needle in text


# --- request validation (422 = rejected, 404 = accepted, project is missing) -----------


@pytest.mark.parametrize("engine", ["cycles", "eevee"])
def test_engine_cycles_and_eevee_are_accepted(client: TestClient, engine: str) -> None:
    assert _post_still(client, {"engine": engine}).status_code == 404


def test_unknown_engine_is_rejected(client: TestClient) -> None:
    assert _post_still(client, {"engine": "luxcore"}).status_code == 422


def test_empty_payload_is_accepted_with_defaults(client: TestClient) -> None:
    assert _post_still(client, {}).status_code == 404


@pytest.mark.parametrize("samples", [1, 64, 512, 4096])
def test_samples_are_accepted(client: TestClient, samples: int) -> None:
    assert _post_still(client, {"samples": samples}).status_code == 404


@pytest.mark.parametrize("samples", [0, -5, 1.5, "many"])
def test_non_positive_or_non_integer_samples_are_rejected(
    client: TestClient, samples: Any,
) -> None:
    assert _post_still(client, {"samples": samples}).status_code == 422


@pytest.mark.parametrize("denoise", [True, False])
def test_denoise_toggle_is_accepted(client: TestClient, denoise: bool) -> None:
    assert _post_still(client, {"denoise": denoise}).status_code == 404


@pytest.mark.parametrize(
    ("width", "height", "aspect"),
    [
        (1920, 1080, "16:9"),
        (2390, 1000, "239:100"),  # anamorphic 2.39:1
        (1080, 1920, "9:16"),  # portrait
        (1000, 1000, "1:1"),
        (4096, 4096, None),
        (7680, 4320, None),
    ],
)
def test_odd_and_large_resolutions_and_aspects_are_accepted(
    client: TestClient, width: int, height: int, aspect: str | None,
) -> None:
    body: dict[str, Any] = {"width": width, "height": height}
    if aspect is not None:
        body["display_aspect_ratio"] = aspect
    assert _post_still(client, body).status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"width": 0, "height": 768},
        {"width": 1024, "height": 0},
        {"width": -1024, "height": 768},
        {"width": 1024, "height": -768},
        {"width": 1.5, "height": 768},
        {"width": 1024},  # width without height
        {"height": 768},  # height without width
    ],
)
def test_non_positive_or_unpaired_dimensions_are_rejected(
    client: TestClient, body: dict[str, Any],
) -> None:
    assert _post_still(client, body).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"width": 20_000, "height": 20_000},  # 400 megapixels
        {"width": 65_536, "height": 65_536},
        {"width": 70_000, "height": 100},  # past the per-axis limit
    ],
)
def test_pixel_counts_over_the_limit_are_rejected(
    client: TestClient, body: dict[str, Any],
) -> None:
    assert _post_still(client, body).status_code == 422


@pytest.mark.parametrize("transform", ["AgX", "Filmic", "Standard"])
def test_view_transforms_are_accepted(client: TestClient, transform: str) -> None:
    assert _post_still(client, {"view_transform": transform}).status_code == 404


def test_unknown_view_transform_is_rejected(client: TestClient) -> None:
    assert _post_still(client, {"view_transform": "Neon"}).status_code == 422


@pytest.mark.parametrize("exposure", [-3, 0, 1.5, 4])
def test_exposure_is_accepted(client: TestClient, exposure: float) -> None:
    assert _post_still(client, {"exposure": exposure}).status_code == 404


def test_non_finite_exposure_is_rejected(client: TestClient) -> None:
    response = client.post(
        _still_url(), content='{"exposure": NaN}',
        headers={**_AUTH, "Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_frame_selection_is_accepted_and_zero_is_rejected(client: TestClient) -> None:
    assert _post_still(client, {"frame": 12}).status_code == 404
    assert _post_still(client, {"frame": 0}).status_code == 422


def test_unknown_fields_are_rejected(client: TestClient) -> None:
    assert _post_still(client, {"surprise": 1}).status_code == 422


def test_render_still_schema_declares_the_controls_the_brief_requires(app: FastAPI) -> None:
    spec = app.openapi()
    body = spec["paths"][_operation("render_still").path]["post"]["requestBody"]
    ref = body["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
    properties = set(spec["components"]["schemas"][ref]["properties"])
    for name in ("engine", "samples", "denoise", "width", "height", "display_aspect_ratio",
                 "view_transform", "exposure"):
        assert name in properties, f"render_still does not expose {name!r}"


# --- list_shot_outputs latest=true ----------------------------------------------------


def test_list_shot_outputs_latest_is_a_boolean_query_on_http_and_mcp(app: FastAPI) -> None:
    operation = _operation("list_shot_outputs")
    assert "latest" in operation.request_model.model_fields
    tools = {tool["name"]: tool for tool in manifest_module.build_manifest(app)["tools"]}
    properties = tools["list_shot_outputs"]["input_schema"]["properties"]
    assert properties["latest"]["type"] == "boolean"
    assert properties["latest"].get("default") is False


def test_list_shot_outputs_latest_over_http(client: TestClient, app: FastAPI) -> None:
    from orchestrator.domain.entities import (
        CameraProfile,
        Episode,
        Project,
        Shot,
        ShotOutput,
        ShotOutputKind,
    )
    from orchestrator.platform.containment import ProjectRoot
    from orchestrator.store.json_store import ProjectStore
    from tests.location_support import create_built_location

    root = ProjectRoot(app.state.settings.project_root)
    root.make_dir("p1")
    store = ProjectStore(ProjectRoot(root.resolve("p1")))
    store.save(Project(project_id="p1", title="Latest", output_profile="dvr-2005"), expected_version=0)
    store.save(
        Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
        expected_version=0,
    )
    store.create(CameraProfile(camera_id="dvr-2005", profile_name="Cam", camera_mode="cctv"))
    create_built_location(store)
    store.create(Shot(
        shot_id="s1", episode_id="ep1", location_id="loc-test", duration_sec=5,
        camera_profile="dvr-2005",
    ))
    import hashlib

    for index in range(3):
        relative = f"renders/s1/still-{index}.png"
        data = f"png-{index}".encode()
        store._root.write_bytes(relative, data)
        store.append_shot_output(
            ShotOutput(
                output_id=f"out-{index}", episode_id="ep1", shot_id="s1", record_version=1,
                kind=ShotOutputKind.STILL, relative_path=relative,
                content_sha256=hashlib.sha256(data).hexdigest(),
            ),
            expected_version=index,
        )
    url = _operation("list_shot_outputs").path.format(
        project_id="p1", episode_id="ep1", shot_id="s1",
    )

    everything = client.get(url, headers=_AUTH)
    newest = client.get(url, params={"latest": "true"}, headers=_AUTH)

    assert everything.status_code == 200, everything.text
    assert [row["output_id"] for row in everything.json()] == ["out-0", "out-1", "out-2"]
    assert newest.status_code == 200, newest.text
    assert [row["output_id"] for row in newest.json()] == ["out-2"]
    assert json.dumps(newest.json())  # serialisable


def test_decimal_aspect_literal_2_39_to_1_is_accepted(client: TestClient) -> None:
    """The brief names '2.39:1' as an odd aspect a still must accept."""
    response = _post_still(
        client, {"width": 2390, "height": 1000, "display_aspect_ratio": "2.39:1"},
    )
    assert response.status_code == 404, response.text
