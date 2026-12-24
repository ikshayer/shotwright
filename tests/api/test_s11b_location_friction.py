"""Round S11b contract tests for script reuse and compact Location MCP edits.

Written from the round brief. These tests use project-local JSON and fake job records;
they never start Blender, ComfyUI, a GPU job, or a network request.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Asset, AssetPlacement, GenerationRun, Job, Location, Project
from orchestrator.jobs.journal import append_job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.service.dependencies import create_project
from orchestrator.service.runner import AdapterKind
from orchestrator.store.json_store import ProjectStore
from tests.api.conftest import TOKEN, TOKEN_HEADER
from tests.api.test_mcp_adapter import AppTransport, _rpc, _tool_result
from tests.api.test_mcp_agent_feedback_round2_spec_independent import (
    _SCRIPT,
    _save_model_asset,
)

_AUTH = {TOKEN_HEADER: TOKEN}
_SOURCE_SCRIPT = "import bpy\nLAMP_WATTS = 40\n"
_SOURCE_PATCHED_SCRIPT = "import bpy\nLAMP_WATTS = 20\n"


def _new_store(settings, project_id: str = "p1") -> ProjectStore:
    workspace = ProjectRoot(settings.project_root)
    workspace.make_dir(project_id)
    store = ProjectStore(ProjectRoot(workspace.resolve(project_id)))
    create_project(
        store,
        Project(project_id=project_id, title="S11b fixture", output_profile="dvr-2005"),
    )
    return store


def _save_texture(store: ProjectStore, asset_id: str) -> None:
    relative = f"assets/textures/{asset_id}/base.png"
    content = b"s11b texture fixture " + asset_id.encode("utf-8")
    store._root.write_bytes(relative, content)
    store.save(Asset(
        asset_id=asset_id,
        type="texture",
        generated=True,
        license="CC0",
        file_path=relative,
        checksum=hashlib.sha256(content).hexdigest(),
    ), expected_version=0)


def _create_location(
    client: TestClient,
    location_id: str,
    *,
    script: str,
    **fields: Any,
):
    return client.post(
        f"/projects/p1/locations/{location_id}",
        headers=_AUTH,
        json={"location": {"location_id": location_id, "build_script": script, **fields}},
    )


def test_create_location_copies_current_script_and_bound_assets_at_submission(
    client: TestClient, settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "structure-source")
    _save_texture(store, "wall-map")
    source = _create_location(
        client,
        "source-room",
        script=_SOURCE_SCRIPT,
        structure_asset_ids=["structure-source"],
        material_overrides={
            "Plaster": {"maps": {"base_color": "wall-map"}},
        },
    )
    assert source.status_code == 200, source.text

    revised_source = client.post(
        "/projects/p1/locations/source-room/revise",
        headers=_AUTH,
        json={"expected_version": 1, "changes": {"build_script": _SOURCE_PATCHED_SCRIPT}},
    )
    assert revised_source.status_code == 200, revised_source.text

    copied = client.post(
        "/projects/p1/locations/copied-room",
        headers=_AUTH,
        json={
            "location": {
                "location_id": "copied-room",
                "camera_rigs": ["warm-cam"],
            },
            "script_source_location_id": "source-room",
        },
    )

    assert copied.status_code == 200, copied.text
    body = copied.json()
    assert body["script_source"] == {"location_id": "source-room", "version": 2}
    destination = store.load(Location, "copied-room")
    assert destination.build_script == _SOURCE_PATCHED_SCRIPT
    assert destination.structure_asset_ids == ["structure-source"]
    assert destination.material_overrides["Plaster"].maps == {"base_color": "wall-map"}
    assert destination.camera_rigs == ["warm-cam"]

    # The copied version is a submission-time snapshot; another source edit has no effect.
    changed_again = client.post(
        "/projects/p1/locations/source-room/revise",
        headers=_AUTH,
        json={"expected_version": 2, "changes": {"build_script": "import bpy\nLAMP_WATTS = 10\n"}},
    )
    assert changed_again.status_code == 200, changed_again.text
    assert store.load(Location, "copied-room").build_script == _SOURCE_PATCHED_SCRIPT


def test_create_location_can_copy_an_explicit_historical_script_version(
    client: TestClient, settings,
) -> None:
    store = _new_store(settings)
    source = _create_location(client, "source-room", script=_SOURCE_SCRIPT)
    assert source.status_code == 200, source.text
    revised = client.post(
        "/projects/p1/locations/source-room/revise", headers=_AUTH,
        json={"expected_version": 1, "changes": {"build_script": _SOURCE_PATCHED_SCRIPT}},
    )
    assert revised.status_code == 200, revised.text

    copied = client.post(
        "/projects/p1/locations/historical-copy", headers=_AUTH,
        json={
            "location": {"location_id": "historical-copy"},
            "script_source_location_id": "source-room",
            "script_source_version": 1,
        },
    )

    assert copied.status_code == 200, copied.text
    assert copied.json()["script_source"] == {"location_id": "source-room", "version": 1}
    assert store.load(Location, "historical-copy").build_script == _SOURCE_SCRIPT


def test_create_location_can_patch_a_copied_script_at_submission(
    client: TestClient, settings,
) -> None:
    store = _new_store(settings)
    source = _create_location(client, "source-room", script=_SOURCE_SCRIPT)
    assert source.status_code == 200, source.text

    copied = client.post(
        "/projects/p1/locations/patched-copy",
        headers=_AUTH,
        json={
            "location": {"location_id": "patched-copy", "camera_rigs": ["warm-cam"]},
            "script_source_location_id": "source-room",
            "script_patch": [{"old_text": "LAMP_WATTS = 40", "new_text": "LAMP_WATTS = 20"}],
        },
    )

    assert copied.status_code == 200, copied.text
    assert copied.json()["script_source"] == {"location_id": "source-room", "version": 1}
    destination = store.load(Location, "patched-copy")
    assert destination.build_script == _SOURCE_PATCHED_SCRIPT
    assert destination.camera_rigs == ["warm-cam"]


@pytest.mark.parametrize("form", ["changes", "location", "placement_operations"])
def test_revise_location_source_copy_applies_explicit_fields_for_every_form(
    client: TestClient, settings, form: str,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "structure-source")
    _save_model_asset(store, "placement-local")
    source = _create_location(
        client, "source-room", script=_SOURCE_SCRIPT,
        structure_asset_ids=["structure-source"],
    )
    destination = _create_location(client, "destination", script="import bpy\nOLD = 1\n")
    assert source.status_code == destination.status_code == 200, (source.text, destination.text)

    common: dict[str, Any] = {
        "expected_version": 1,
        "script_source_location_id": "source-room",
        "changes": {"structure_asset_ids": [], "camera_rigs": ["local-cam"]},
    }
    if form == "location":
        common.pop("changes")
        common["location"] = {
            "location_id": "destination",
            "structure_asset_ids": [],
            "camera_rigs": ["local-cam"],
        }
    elif form == "placement_operations":
        common["placement_additions"] = [{
            "asset_id": "placement-local",
            "position": [1.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]

    response = client.post(
        "/projects/p1/locations/destination/revise", headers=_AUTH, json=common,
    )

    assert response.status_code == 200, response.text
    assert response.json()["script_source"] == {"location_id": "source-room", "version": 1}
    current = store.load(Location, "destination")
    assert current.build_script == _SOURCE_SCRIPT
    assert current.structure_asset_ids == []
    assert current.camera_rigs == ["local-cam"]
    assert len(current.placements) == (1 if form == "placement_operations" else 0)


def test_revise_location_applies_script_patch_after_source_copy_and_combines_changes(
    client: TestClient, settings,
) -> None:
    store = _new_store(settings)
    source = _create_location(client, "source-room", script=_SOURCE_SCRIPT)
    destination = _create_location(client, "destination", script="import bpy\nOLD = 1\n")
    assert source.status_code == destination.status_code == 200, (source.text, destination.text)

    response = client.post(
        "/projects/p1/locations/destination/revise",
        headers=_AUTH,
        json={
            "expected_version": 1,
            "script_source_location_id": "source-room",
            "script_source_version": 1,
            "script_patch": [{"old_text": "LAMP_WATTS = 40", "new_text": "LAMP_WATTS = 20"}],
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["script_source"] == {"location_id": "source-room", "version": 1}
    assert store.load(Location, "destination").build_script == _SOURCE_PATCHED_SCRIPT

    # A source-only copy can combine with the existing `changes` form as well.
    response = client.post(
        "/projects/p1/locations/destination/revise",
        headers=_AUTH,
        json={
            "expected_version": 2,
            "script_source_location_id": "source-room",
            "changes": {"camera_rigs": ["cam-a"]},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["script_source"] == {"location_id": "source-room", "version": 1}
    current = store.load(Location, "destination")
    assert current.build_script == _SOURCE_SCRIPT
    assert current.camera_rigs == ["cam-a"]


@pytest.mark.parametrize(
    ("source_id", "source_version", "expected_text"),
    [
        ("missing-source", None, "missing-source"),
        ("source-room", 99, "99"),
    ],
)
def test_location_script_copy_errors_name_unknown_source_or_version(
    client: TestClient, settings, source_id: str, source_version: int | None,
    expected_text: str,
) -> None:
    store = _new_store(settings)
    _create_location(client, "source-room", script=_SOURCE_SCRIPT)
    body: dict[str, Any] = {
        "location": {"location_id": "copy"},
        "script_source_location_id": source_id,
    }
    if source_version is not None:
        body["script_source_version"] = source_version

    response = client.post("/projects/p1/locations/copy", headers=_AUTH, json=body)

    assert 400 <= response.status_code < 500, response.text
    assert expected_text in response.text
    assert "copy" not in store.ids(Location)


@pytest.mark.parametrize("missing_binding", ["structure asset", "material texture"])
def test_copying_a_persisted_location_with_a_missing_bound_asset_names_that_asset(
    client: TestClient, settings, missing_binding: str,
) -> None:
    store = _new_store(settings)
    missing_id = f"missing-{missing_binding.replace(' ', '-')}"
    fields: dict[str, Any]
    if missing_binding == "structure asset":
        fields = {"structure_asset_ids": [missing_id]}
    else:
        fields = {
            "material_overrides": {
                "Plaster": {"maps": {"base_color": missing_id}},
            },
        }
    # Model JSON can preserve a historical binding even if its project file is gone.
    # Reusing it must report the missing source dependency instead of dropping it.
    store.create(Location(
        location_id="broken-source",
        build_script=_SOURCE_SCRIPT,
        **fields,
    ))

    response = client.post(
        "/projects/p1/locations/copied-room",
        headers=_AUTH,
        json={
            "location": {"location_id": "copied-room"},
            "script_source_location_id": "broken-source",
        },
    )

    assert 400 <= response.status_code < 500, response.text
    assert missing_id in response.text
    assert "copied-room" not in store.ids(Location)


def test_unrelated_api_location_revision_accepts_completed_cascade_after_asset_replacement(
    client: TestClient,
    settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "cascade-structure")
    created = _create_location(
        client,
        "cascade-room",
        script=_SOURCE_SCRIPT,
        structure_asset_ids=["cascade-structure"],
    )
    assert created.status_code == 200, created.text
    location, location_token = store.load_with_version(Location, "cascade-room")

    from orchestrator.service.compose import location_build_input_hashes

    blend_path = "generations/s11b-cascade-build/structure.blend"
    report_path = "generations/s11b-cascade-build/report.json"
    blend_bytes = b"structure bytes retained by the completed cascade"
    report_bytes = b'{"success": true}\n'
    store._root.write_bytes(blend_path, blend_bytes)
    store._root.write_bytes(report_path, report_bytes)
    run = GenerationRun(
        run_id="s11b-cascade-build",
        tool="blender_location_build",
        tool_version="test",
        invocation=f"location={location.location_id}@{location.version}",
        settings={"report_path": report_path},
        output_paths=[blend_path, report_path],
        output_hashes={
            blend_path: hashlib.sha256(blend_bytes).hexdigest(),
            report_path: hashlib.sha256(report_bytes).hexdigest(),
        },
        status="completed",
        target_kind="location",
        target_id=location.location_id,
        target_version=location.version,
        input_hashes=location_build_input_hashes(store, location),
        completion_order=1,
    )
    store.save(run, expected_version=0)
    cascade_id = "a" * 32
    store.record_cascade({
        "cascade_id": cascade_id,
        "entity_type": "LocationStructure",
        "before": {
            "location_id": location.location_id,
            "location_version": location.version,
            "prior_structure_sha256s": [hashlib.sha256(b"prior structure").hexdigest()],
        },
        "after": {
            "location_id": location.location_id,
            "location_version": location.version,
            "build_run_id": run.run_id,
            "blend_path": blend_path,
            "structure_sha256": run.output_hashes[blend_path],
        },
        "expected_version": location_token,
        "episode_ids": ["cascade-episode"],
        "affected": [{
            "episode_id": "cascade-episode",
            "shot_id": "cascade-shot",
            "version": 1,
            "scope": "location_structure",
        }],
    })
    store.complete_cascade(cascade_id)

    asset, asset_token = store.load_with_version(Asset, "cascade-structure")
    replacement = b"replacement bytes for the same structure asset id"
    assert asset.file_path is not None
    store._root.write_bytes(asset.file_path, replacement)
    store.save(
        asset.model_copy(update={"checksum": hashlib.sha256(replacement).hexdigest()}),
        expected_version=asset_token,
    )

    revised = client.post(
        "/projects/p1/locations/cascade-room/revise",
        headers=_AUTH,
        json={
            "expected_version": location_token,
            "changes": {"camera_rigs": ["unrelated-camera-rig"]},
        },
    )

    assert revised.status_code == 200, revised.text
    assert store.load(Location, "cascade-room").camera_rigs == ["unrelated-camera-rig"]


def test_location_script_copy_is_scoped_to_the_requested_project(
    client: TestClient, settings,
) -> None:
    _new_store(settings, "p1")
    _create_location(client, "source-room", script=_SOURCE_SCRIPT)
    _new_store(settings, "p2")

    response = client.post(
        "/projects/p2/locations/copied-room",
        headers=_AUTH,
        json={
            "location": {"location_id": "copied-room"},
            "script_source_location_id": "source-room",
        },
    )

    assert 400 <= response.status_code < 500, response.text
    assert "source-room" in response.text


def test_location_tools_and_served_reference_document_name_copy_and_compact_reply_fields() -> None:
    from pathlib import Path

    by_name = {operation.name: operation for operation in OPERATIONS}
    create_summary = by_name["create_location"].summary
    revise_summary = by_name["revise_location"].summary
    for name in ("script_source_location_id", "script_source_version"):
        assert name in create_summary
        assert name in revise_summary
    for name in (
        "changed_fields", "build_script_fingerprint", "placement_count", "changed_placements",
    ):
        assert name in revise_summary

    resource = (
        Path(__file__).resolve().parents[2]
        / "orchestrator" / "api" / "mcp_resources" / "location_scripts.md"
    ).read_text(encoding="utf-8")
    for name in (
        "script_source_location_id", "script_source_version", "script_source",
        "changed_fields", "changed_placements", "get_location",
    ):
        assert name in resource


def test_location_manifest_exposes_script_source_fields_for_create_and_revise(
    client: TestClient,
) -> None:
    manifest = client.get("/tool-manifest", headers=_AUTH)
    assert manifest.status_code == 200, manifest.text
    tools = {tool["name"]: tool for tool in manifest.json()["tools"]}
    openapi = client.get("/openapi.json", headers=_AUTH).json()
    schemas = openapi["components"]["schemas"]
    for tool_name in ("create_location", "revise_location"):
        properties = tools[tool_name]["input_schema"]["properties"]
        payload_ref = properties["payload"]["$ref"]
        payload_schema = schemas[payload_ref.rsplit("/", 1)[-1]]
        payload_properties = payload_schema["properties"]
        assert "script_source_location_id" in payload_properties
        assert "script_source_version" in payload_properties


def test_mcp_create_location_accepts_script_source_fields(
    client: TestClient, settings,
) -> None:
    from orchestrator.api import mcp

    store = _new_store(settings)
    source = _create_location(client, "source-room", script=_SOURCE_SCRIPT)
    assert source.status_code == 200, source.text

    response = mcp.McpServer(AppTransport(client)).handle(_rpc(
        "tools/call",
        params={
            "name": mcp.TOOL_PREFIX + "create_location",
            "arguments": {
                "project_id": "p1",
                "location_id": "mcp-copy",
                "payload": {
                    "location": {"location_id": "mcp-copy"},
                    "script_source_location_id": "source-room",
                },
            },
        },
    ))

    assert response is not None
    result = _tool_result(response)
    assert result["isError"] is False
    assert store.load(Location, "mcp-copy").build_script == _SOURCE_SCRIPT


def test_revise_location_returns_changed_placement_subset_and_get_still_returns_all(
    client: TestClient, settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "prop-a")
    _save_model_asset(store, "prop-b")
    created = _create_location(
        client,
        "hall",
        script=_SCRIPT,
        placements=[
            {"asset_id": "prop-a", "position": [0, 0, 0], "dimensions": [1, 1, 1]},
            {"asset_id": "prop-a", "position": [2, 0, 0], "dimensions": [1, 1, 1]},
        ],
    )
    assert created.status_code == 200, created.text

    response = client.post(
        "/projects/p1/locations/hall/revise",
        headers=_AUTH,
        json={
            "expected_version": 1,
            "changes": {"camera_rigs": ["cam-warm"]},
            "placement_edits": [{"index": 0, "set": {"position": [1, 0, 0]}}],
            "placement_removals": [1],
            "placement_additions": [
                {"asset_id": "prop-b", "position": [3, 0, 0], "dimensions": [0.5, 0.5, 0.5]},
            ],
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["invalidated"] == []
    assert "script_source" not in body
    summary = body["location"]
    assert summary["location_id"] == "hall"
    assert summary["version"] == 2
    assert summary["expected_version"] == 2
    assert set(summary["changed_fields"]) == {"camera_rigs", "placements"}
    assert len(summary["build_script_fingerprint"]) in range(8, 17)
    assert summary["placement_count"] == 2
    assert [row["index"] for row in summary["changed_placements"]] == [0, 1]
    assert [row["placement"]["asset_id"] for row in summary["changed_placements"]] == ["prop-a", "prop-b"]
    assert "placements" not in summary
    assert len(response.text) < 1800
    assert len(store.load(Location, "hall").placements) == 2

    read_back = client.get("/projects/p1/locations/hall", headers=_AUTH)
    assert read_back.status_code == 200, read_back.text
    assert len(read_back.json()["placements"]) == 2
    assert read_back.json()["placements"][0]["position"] == [1, 0, 0]


def test_manifest_marks_every_body_without_required_fields_optional_and_cancel_needs_no_payload(
    app, client: TestClient, settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orchestrator.api import mcp

    store = _new_store(settings)
    manifest = client.get("/tool-manifest", headers=_AUTH)
    assert manifest.status_code == 200, manifest.text
    tools = {tool["name"]: tool for tool in manifest.json()["tools"]}
    for operation in OPERATIONS:
        model = operation.request_model
        if model is None or not operation.mutating:
            continue
        if any(field.is_required() for field in model.model_fields.values()):
            continue
        if operation.name not in tools:
            continue  # stage-gated tools are absent from this fixture's manifest
        required = tools[operation.name]["input_schema"].get("required", [])
        assert "payload" not in required, operation.name

    append_job(store._root, Job(job_id="cancel-s11b", type="scene", state="queued"))
    runner = app.state.context.job_runner
    monkeypatch.setattr(
        runner,
        "cancel",
        lambda *_args, **_kwargs: Job(job_id="cancel-s11b", type="scene", state="cancelled"),
    )
    cancelled = client.post("/projects/p1/jobs/cancel-s11b/cancel", headers=_AUTH)
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["state"] == "cancelled"

    server = mcp.McpServer(AppTransport(client))
    response = server.handle(_rpc(
        "tools/call",
        params={
            "name": mcp.TOOL_PREFIX + "cancel_job",
            "arguments": {"project_id": "p1", "job_id": "cancel-s11b"},
        },
    ))
    assert response is not None
    result = _tool_result(response)
    assert result["isError"] is False
    assert '"state": "cancelled"' in result["content"][0]["text"]


@pytest.mark.parametrize(
    ("operation", "path", "job_type", "target_id", "run_id", "state"),
    [
        *[
            (
                "get_prop_reference", "/projects/p1/props/references/pending-ref",
                AdapterKind.PROP_REFERENCE, "pending-ref", "reference-run", state,
            )
            for state in ("queued", "running")
        ],
        *[
            (
                "get_prop_turntable", "/projects/p1/props/turntables/pending-turntable",
                AdapterKind.PROP_TURNTABLE, "pending-turntable", "pending-turntable", state,
            )
            for state in ("queued", "running")
        ],
        *[
            (
                "get_location_build_report", "/projects/p1/locations/hall/builds/pending-build",
                AdapterKind.LOCATION_BUILD, "hall", "pending-build", state,
            )
            for state in ("queued", "running")
        ],
    ],
)
def test_pending_prop_or_location_artifact_names_the_job_and_state(
    client: TestClient, settings, operation: str, path: str, job_type: AdapterKind,
    target_id: str, run_id: str, state: str,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(
        job_id=f"job-{operation}", type=job_type.value, state=state,
        target_id=target_id, run_id=run_id,
    ))

    response = client.get(path, headers=_AUTH)

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["kind"] == "not_finished"
    assert body["details"]["job_id"] == f"job-{operation}"
    assert body["details"]["state"] == state


@pytest.mark.parametrize(
    ("operation", "path", "job_type", "target_id", "run_id"),
    [
        (
            "get_prop_reference", "/projects/p1/props/references/failed-ref",
            AdapterKind.PROP_REFERENCE, "failed-ref", "reference-run",
        ),
        (
            "get_prop_turntable", "/projects/p1/props/turntables/failed-turntable",
            AdapterKind.PROP_TURNTABLE, "failed-turntable", "failed-turntable",
        ),
        (
            "get_location_build_report", "/projects/p1/locations/hall/builds/failed-build",
            AdapterKind.LOCATION_BUILD, "hall", "failed-build",
        ),
    ],
)
def test_failed_prop_or_location_artifact_names_the_failed_job(
    client: TestClient, settings, operation: str, path: str, job_type: AdapterKind,
    target_id: str, run_id: str,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(
        job_id=f"failed-{operation}", type=job_type.value,
        state="failed", target_id=target_id, run_id=run_id,
        error_kind="internal", error_message="fixture failure",
    ))

    response = client.get(path, headers=_AUTH)

    assert response.status_code >= 400, response.text
    assert "failed" in response.text.casefold()
    assert f"failed-{operation}" in response.text


@pytest.mark.parametrize(
    ("operation", "path", "job_type", "target_id", "run_id", "tool", "target_kind", "state"),
    [
        (
            "get_prop_reference", "/projects/p1/props/references/failed-ref-receipt",
            AdapterKind.PROP_REFERENCE, "failed-ref-receipt", "failed-ref-run", "comfyui", None, "failed",
        ),
        (
            "get_prop_reference", "/projects/p1/props/references/cancelled-ref-receipt",
            AdapterKind.PROP_REFERENCE, "cancelled-ref-receipt", "cancelled-ref-run", "comfyui", None, "cancelled",
        ),
        (
            "get_prop_turntable", "/projects/p1/props/turntables/failed-turntable-receipt",
            AdapterKind.PROP_TURNTABLE, "failed-turntable-receipt", "failed-turntable-receipt", "blender", None, "failed",
        ),
        (
            "get_prop_turntable", "/projects/p1/props/turntables/cancelled-turntable-receipt",
            AdapterKind.PROP_TURNTABLE, "cancelled-turntable-receipt", "cancelled-turntable-receipt", "blender", None, "cancelled",
        ),
        (
            "get_location_build_report", "/projects/p1/locations/hall/builds/failed-build-receipt",
            AdapterKind.LOCATION_BUILD, "hall", "failed-build-receipt", "blender", "location", "failed",
        ),
        (
            "get_location_build_report", "/projects/p1/locations/hall/builds/cancelled-build-receipt",
            AdapterKind.LOCATION_BUILD, "hall", "cancelled-build-receipt", "blender", "location", "cancelled",
        ),
    ],
)
def test_terminal_generation_receipts_still_name_the_producer_job(
    client: TestClient,
    settings,
    operation: str,
    path: str,
    job_type: AdapterKind,
    target_id: str,
    run_id: str,
    tool: str,
    target_kind: str | None,
    state: str,
) -> None:
    store = _new_store(settings)
    run_fields: dict[str, Any] = {
        "run_id": run_id,
        "tool": tool,
        "tool_version": "fixture",
        "invocation": "terminal fixture",
        "status": state,
    }
    if target_kind == "location":
        run_fields.update({
            "target_kind": "location",
            "target_id": target_id,
            "target_version": 1,
            "input_hashes": {"script": hashlib.sha256(_SOURCE_SCRIPT.encode("utf-8")).hexdigest()},
        })
    store.save(GenerationRun.model_validate(run_fields), expected_version=0)
    if job_type is AdapterKind.PROP_REFERENCE:
        store.save(Asset(
            asset_id=target_id,
            type="reference",
            generated=True,
            provider="comfyui-z-image",
            license="CC0",
            file_path=f"props/references/{target_id}/{run_id}/reference.png",
            checksum="0" * 64,
        ), expected_version=0)
    job_id = f"receipt-{operation}-{state}"
    append_job(store._root, Job(
        job_id=job_id,
        type=job_type.value,
        state=state,
        target_id=target_id,
        run_id=run_id,
        error_kind="internal" if state == "failed" else None,
        error_message="fixture failure" if state == "failed" else None,
    ))

    response = client.get(path, headers=_AUTH)

    assert response.status_code >= 400, response.text
    assert job_id in response.text
    assert state in response.text.casefold()


def test_all_null_shading_overrides_are_absent() -> None:
    placement = AssetPlacement(
        asset_id="prop",
        position=(0.0, 0.0, 0.0),
        dimensions=(1.0, 1.0, 1.0),
        shading_overrides={"metallic": None, "roughness": None},
    )
    assert placement.shading_overrides is None


def test_api_treats_all_null_shading_overrides_as_no_overrides(
    client: TestClient, settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "unshaded-prop")
    response = _create_location(
        client,
        "null-shading",
        script=_SCRIPT,
        placements=[{
            "asset_id": "unshaded-prop",
            "position": [0, 0, 0],
            "dimensions": [1, 1, 1],
            "shading_overrides": {"metallic": None, "roughness": None},
        }],
    )

    assert response.status_code == 200, response.text
    assert store.load(Location, "null-shading").placements[0].shading_overrides is None

