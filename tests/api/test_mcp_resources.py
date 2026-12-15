"""Conformance tests for MCP Part D (reference documents as resources), from MCP_CONTRACT.md only."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from orchestrator.api import mcp

from .test_mcp_adapter import AppTransport, _rpc, _rpc_error

SCENE_REALISM_URI = "shotwright://references/scene-realism"
RESOURCES_DIR = Path(mcp.__file__).resolve().parent / "mcp_resources"


class ForbiddenTransport:
    """Fails the test if the adapter makes any request at all."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def request(self, method: str, path: str, **kwargs: Any) -> mcp.HttpResponse:
        self.calls.append((method, path))
        pytest.fail(f"resource operation contacted the orchestrator: {method} {path}")


@pytest.fixture
def offline() -> tuple[mcp.McpServer, ForbiddenTransport]:
    transport = ForbiddenTransport()
    return mcp.McpServer(transport), transport


def _result(response: dict[str, Any] | None) -> dict[str, Any]:
    assert response is not None
    assert response["jsonrpc"] == "2.0"
    assert "error" not in response, response
    return response["result"]


def _resource_uri(resource: mcp.ReferenceResource) -> str:
    return mcp.RESOURCE_URI_PREFIX + resource.slug


def test_uri_prefix_is_contracted() -> None:
    assert mcp.RESOURCE_URI_PREFIX == "shotwright://references/"


def test_registry_holds_scene_realism() -> None:
    entries = {r.slug: r for r in mcp.REFERENCE_RESOURCES}
    assert "scene-realism" in entries
    assert entries["scene-realism"].file == "scene_realism.md"
    assert entries["scene-realism"].title
    assert entries["scene-realism"].description
    assert _resource_uri(entries["scene-realism"]) == SCENE_REALISM_URI
    assert len({r.slug for r in mcp.REFERENCE_RESOURCES}) == len(mcp.REFERENCE_RESOURCES)


CRAFT_RESOURCES = {
    "horror-direction": ("horror_direction.md", ("planning", "horror")),
    "cinematography": ("cinematography.md", ("framing", "lighting")),
    "sound-design": ("sound_design.md", ("spotting", "sound")),
    "preview-review": ("preview_review.md", ("judging", "preview")),
}


def test_registry_holds_craft_resources_in_contract_order() -> None:
    assert [r.slug for r in mcp.REFERENCE_RESOURCES] == [
        "scene-realism",
        *CRAFT_RESOURCES,
        "camera-profile-fields",
        "script-fields",
        "location-scripts",
        "shot-fields",
    ]
    entries = {r.slug: r for r in mcp.REFERENCE_RESOURCES}
    for slug, (file, _) in CRAFT_RESOURCES.items():
        assert entries[slug].file == file
        assert entries[slug].title
        assert entries[slug].description.startswith("Read this before")
    assert entries["camera-profile-fields"].file == "camera_profile_fields.md"
    assert entries["camera-profile-fields"].schema_model == "CameraProfile"
    assert not hasattr(mcp.ReferenceResource, "include_camera_profile_schema")
    assert entries["camera-profile-fields"].description.startswith("Read this before")
    assert entries["script-fields"].file == "script_fields.md"
    assert entries["script-fields"].schema_model == "Script"
    assert entries["script-fields"].title
    assert entries["script-fields"].description
    assert entries["shot-fields"].file == "shot_fields.md"
    assert entries["shot-fields"].schema_model == "Shot"
    assert entries["shot-fields"].title
    assert entries["shot-fields"].description


def test_initialize_says_when_to_read_each_craft_resource(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    server, transport = offline
    result = _result(
        server.handle(_rpc("initialize", params={"protocolVersion": "2025-06-18", "capabilities": {}}))
    )
    guidance = result["instructions"].split("Read scene-realism", 1)[1].lower()  # past the URI list
    first = min(CRAFT_RESOURCES, key=guidance.index)
    assert f"read {first} before " in guidance  # one directive governs the listed clauses
    starts = sorted((guidance.index(slug), slug) for slug in CRAFT_RESOURCES)
    for (start, slug), (end, _) in zip(starts, [*starts[1:], (len(guidance), "")], strict=True):
        clause = guidance[start:end]  # bounded by the next resource's name
        assert clause.startswith(f"{slug} before "), (slug, clause)
        assert all(word in clause for word in CRAFT_RESOURCES[slug][1]), (slug, clause)
    assert transport.calls == []


def test_initialize_says_when_to_read_script_and_shot_fields_resources(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    server, transport = offline
    result = _result(
        server.handle(_rpc("initialize", params={"protocolVersion": "2025-06-18", "capabilities": {}}))
    )
    instructions = result["instructions"]
    lowered = instructions.lower()
    for slug, keywords in (
        ("script-fields", ("script", "draft", "revise")),
        ("shot-fields", ("shot", "propose", "revise")),
    ):
        uri = mcp.RESOURCE_URI_PREFIX + slug
        assert uri in instructions
        assert slug in lowered
        relevant_lines = [line for line in lowered.splitlines() if slug in line]
        assert relevant_lines
        combined = " ".join(relevant_lines)
        assert "before" in combined or "when" in combined, (slug, combined)
        assert any(word in combined for word in keywords), (slug, combined)
    assert transport.calls == []


def test_craft_resources_depend_only_on_served_documents(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    """A client without the repository can follow them: they name other guidance only by
    served slug, use no relative links, and cite only the evidence register by file."""
    server, transport = offline
    served = {r.slug for r in mcp.REFERENCE_RESOURCES}
    for slug in CRAFT_RESOURCES:
        result = _result(
            server.handle(_rpc("resources/read", params={"uri": mcp.RESOURCE_URI_PREFIX + slug}))
        )
        text = result["contents"][0]["text"]
        assert text.startswith("# "), slug
        assert "../" not in text and "](" not in text, slug  # no links a client cannot follow
        assert set(re.findall(r"[\w./-]+\.md\b", text)) == {
            "docs/filmmaking-knowledge/PROFESSIONAL_SOURCES.md"
        }, slug
        for named in re.findall(r"`([a-z]+(?:-[a-z]+)+)`", text):
            assert named in served, (slug, named)
        assert not re.findall(r"\bT-\d{2}\b", text), slug  # technique cards are not served
    assert transport.calls == []


def test_initialize_advertises_resources_and_names_scene_realism(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    server, transport = offline
    result = _result(
        server.handle(_rpc("initialize", params={"protocolVersion": "2025-06-18", "capabilities": {}}))
    )
    assert result["capabilities"]["resources"] == {"subscribe": False, "listChanged": False}
    instructions = result["instructions"]
    assert isinstance(instructions, str)
    assert SCENE_REALISM_URI in instructions
    lowered = instructions.lower()
    for word in ("before", "building", "dressing", "lighting"):
        assert word in lowered
    for resource in mcp.REFERENCE_RESOURCES:
        assert _resource_uri(resource) in instructions
    assert transport.calls == []


def test_resources_list_matches_registry_without_transport(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    server, transport = offline
    result = _result(server.handle(_rpc("resources/list")))
    listed = result["resources"]
    assert [item["uri"] for item in listed] == [_resource_uri(r) for r in mcp.REFERENCE_RESOURCES]
    for item, resource in zip(listed, mcp.REFERENCE_RESOURCES, strict=True):
        assert item["name"] == resource.slug
        assert item["title"] == resource.title
        assert item["description"] == resource.description
        assert item["mimeType"] == "text/markdown"
    assert "nextCursor" not in result
    assert transport.calls == []


def test_resources_read_returns_exact_packaged_text_without_transport(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    server, transport = offline
    expected = (RESOURCES_DIR / "scene_realism.md").read_text(encoding="utf-8")
    assert expected.strip()
    result = _result(server.handle(_rpc("resources/read", params={"uri": SCENE_REALISM_URI})))
    assert result["contents"] == [
        {"uri": SCENE_REALISM_URI, "mimeType": "text/markdown", "text": expected}
    ]
    assert transport.calls == []


def test_every_registered_resource_reads_its_file(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    from orchestrator.domain.entities import CameraProfile, Script, Shot

    schema_models = {
        "CameraProfile": CameraProfile,
        "Script": Script,
        "Shot": Shot,
    }
    server, transport = offline
    for resource in mcp.REFERENCE_RESOURCES:
        expected = (RESOURCES_DIR / resource.file).read_text(encoding="utf-8")
        contents = _result(
            server.handle(_rpc("resources/read", params={"uri": _resource_uri(resource)}))
        )["contents"]
        text = contents[0]["text"]
        if resource.schema_model is not None:
            model = schema_models[resource.schema_model]
            assert text.startswith(expected.rstrip())
            assert json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False) in text
        else:
            assert text == expected
    assert transport.calls == []


def test_camera_profile_fields_resource_includes_guidance_and_live_schema(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    from orchestrator.domain.entities import CameraProfile

    server, transport = offline
    uri = mcp.RESOURCE_URI_PREFIX + "camera-profile-fields"
    listed = _result(server.handle(_rpc("resources/list")))["resources"]
    assert any(item["uri"] == uri and item["mimeType"] == "text/markdown" for item in listed)

    expected = (RESOURCES_DIR / "camera_profile_fields.md").read_text(encoding="utf-8")
    result = _result(server.handle(_rpc("resources/read", params={"uri": uri})))
    text = result["contents"][0]["text"]
    assert text.startswith(expected.rstrip())
    for token in (
        "bitrate_kbps",
        "decimation_pattern",
        "noise_model",
        "chroma_smearing",
        "block_artifacts",
        "sharpening",
        "grade_white_balance",
        "overlay_model",
        "analog_artifacts",
        "ntsc_pipe_sha256",
        "tools/build_ntsc_pipe.ps1",
        "field_of_view_mm",
        "monochrome_night",
    ):
        assert token in text
    schema_heading = "## CameraProfile JSON Schema"
    assert schema_heading in text, "CameraProfile JSON Schema heading missing"
    markdown_part = text.split(schema_heading, 1)[0]
    lowered = markdown_part.lower()
    assert "resetting that nested setting to its neutral default" not in lowered
    assert "resets a nested" not in lowered
    sections = [section for section in re.split(r"(?m)^##\s+", lowered) if "{}" in section]
    merge_passages = [section for section in sections if "merge" in section] or sections
    assert merge_passages, "resource markdown must state the {} merge rule"
    assert any(
        re.search(r"\bnull\b", passage)
        and re.search(r"\banalog_artifacts\b|\bgroups?\b", passage)
        for passage in merge_passages
    ), f"resource merge rule must explain null with analog groups: {merge_passages}"
    for passage in sections:
        assert not re.search(
            r"\balways\b[^.;!?\n]{0,40}(?<![-\w])neutral\b"
            r"|(?<![-\w])neutral\b[^.;!?\n]{0,40}\balways\b",
            passage,
        ), f"resource merge rule must not make a universal neutral claim: {passage}"

    match = re.search(r"## CameraProfile JSON Schema\s+```json\n(.*?)\n```", text, re.DOTALL)
    assert match is not None, "CameraProfile JSON Schema block missing"
    assert json.loads(match.group(1)) == CameraProfile.model_json_schema()
    assert transport.calls == []


@pytest.mark.parametrize(
    ("slug", "filename", "schema_heading", "model_name"),
    [
        ("script-fields", "script_fields.md", "## Script JSON Schema", "Script"),
        ("shot-fields", "shot_fields.md", "## Shot JSON Schema", "Shot"),
    ],
)
def test_script_and_shot_fields_resources_include_guidance_and_live_schema(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
    slug: str,
    filename: str,
    schema_heading: str,
    model_name: str,
) -> None:
    from orchestrator.domain.entities import Script, Shot

    models = {"Script": Script, "Shot": Shot}
    model = models[model_name]
    server, transport = offline
    uri = mcp.RESOURCE_URI_PREFIX + slug
    listed = _result(server.handle(_rpc("resources/list")))["resources"]
    assert any(item["uri"] == uri and item["mimeType"] == "text/markdown" for item in listed)

    expected = (RESOURCES_DIR / filename).read_text(encoding="utf-8")
    result = _result(server.handle(_rpc("resources/read", params={"uri": uri})))
    text = result["contents"][0]["text"]
    assert text.startswith(expected.rstrip())
    assert schema_heading in text, f"{schema_heading} missing from {slug}"
    match = re.search(
        rf"{re.escape(schema_heading)}\s+```json\n(.*?)\n```",
        text,
        re.DOTALL,
    )
    assert match is not None, f"{schema_heading} JSON block missing from {slug}"
    assert json.loads(match.group(1)) == model.model_json_schema()
    if slug == "shot-fields":
        assert 'clear it with `{"anomaly": null}` first' not in text
    assert transport.calls == []


def test_read_is_not_cached(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Same file, different contents between two reads: an edited document is served
    # without a restart. The package directory is redirected to tmp_path, never written.
    document = tmp_path / "mcp_resources" / "scene_realism.md"
    document.parent.mkdir()
    monkeypatch.setattr(mcp.importlib.resources, "files", lambda _package: tmp_path)
    server, _ = offline

    def read_text() -> str:
        result = _result(server.handle(_rpc("resources/read", params={"uri": SCENE_REALISM_URI})))
        return result["contents"][0]["text"]

    document.write_text("version A", encoding="utf-8")
    assert read_text() == "version A"
    document.write_text("version B, longer", encoding="utf-8")
    assert read_text() == "version B, longer"


@pytest.mark.parametrize(
    "uri",
    [
        "shotwright://references/does-not-exist",
        "shotwright://references/",
        "https://example.invalid/scene-realism",
        SCENE_REALISM_URI + "/",
    ],
)
def test_unknown_uri_is_resource_not_found(
    offline: tuple[mcp.McpServer, ForbiddenTransport], uri: str
) -> None:
    server, transport = offline
    error = _rpc_error(server.handle(_rpc("resources/read", params={"uri": uri})), -32002)
    assert uri in error["message"]
    assert transport.calls == []


@pytest.mark.parametrize(
    "params",
    [
        None,
        {},
        {"uri": None},
        {"uri": 7},
        {"uri": ["a"]},
        {"uri": {"x": 1}},
        {"uri": True},
        {"other": SCENE_REALISM_URI},
        [SCENE_REALISM_URI],
        SCENE_REALISM_URI,
    ],
)
def test_read_with_missing_or_non_string_uri_is_invalid_params(
    offline: tuple[mcp.McpServer, ForbiddenTransport], params: Any
) -> None:
    server, transport = offline
    _rpc_error(server.handle(_rpc("resources/read", params=params)), -32602)
    assert transport.calls == []


def test_resource_templates_list_is_empty(
    offline: tuple[mcp.McpServer, ForbiddenTransport],
) -> None:
    server, transport = offline
    assert _result(server.handle(_rpc("resources/templates/list"))) == {"resourceTemplates": []}
    assert transport.calls == []


@pytest.mark.parametrize("method", ["resources/subscribe", "resources/unsubscribe"])
def test_subscribe_and_unsubscribe_are_method_not_found(
    offline: tuple[mcp.McpServer, ForbiddenTransport], method: str
) -> None:
    server, _ = offline
    _rpc_error(server.handle(_rpc(method, params={"uri": SCENE_REALISM_URI})), -32601)


def test_missing_packaged_file_is_internal_error_naming_the_file(
    offline: tuple[mcp.McpServer, ForbiddenTransport], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, transport = offline
    missing = "no_such_document_xyz.md"
    assert not (RESOURCES_DIR / missing).exists()
    ghost = mcp.ReferenceResource("ghost", missing, "Ghost", "A document that is not packaged.")
    monkeypatch.setattr(mcp, "REFERENCE_RESOURCES", (*mcp.REFERENCE_RESOURCES, ghost))
    uri = mcp.RESOURCE_URI_PREFIX + "ghost"
    response = server.handle(_rpc("resources/read", params={"uri": uri}))
    error = _rpc_error(response, -32603)
    assert missing in error["message"]
    assert "result" not in response
    assert transport.calls == []


def test_tools_list_contains_no_resource(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = mcp.McpServer(AppTransport(client))
    result = _result(server.handle(_rpc("tools/list")))
    names = {tool["name"] for tool in result["tools"]}
    assert names
    forbidden = {r.slug for r in mcp.REFERENCE_RESOURCES} | {
        r.slug.replace("-", "_") for r in mcp.REFERENCE_RESOURCES
    }
    for name in names:
        assert not any(slug in name for slug in forbidden)
    for tool in result["tools"]:
        assert SCENE_REALISM_URI not in str(tool)


def test_every_shipped_resource_file_exists() -> None:
    assert mcp.REFERENCE_RESOURCES
    for resource in mcp.REFERENCE_RESOURCES:
        path = RESOURCES_DIR / resource.file
        assert path.is_file(), f"{resource.file} missing from {RESOURCES_DIR}"
        assert path.read_text(encoding="utf-8").strip()
