"""Independent FR-17/18 regressions through the shared typed API.

The parent supplied the request envelopes and route names. Assertions come from the
Step 5 contract and use actual private files and persisted JSON history.
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import socket
import subprocess
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from orchestrator.api import cli
from orchestrator.domain.entities import Episode, Project, Reference, Shot, StyleBible
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER, make_app

PID = "p1"
BASE = f"/projects/{PID}/references"
STYLE = f"/projects/{PID}/style-bible"
AUTH = {TOKEN_HEADER: TOKEN}


@pytest.fixture
def store(settings: Settings) -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir(PID)
    selected = ProjectStore(ProjectRoot(root.resolve(PID)))
    selected.save(Project(project_id=PID, title="Reference contract", output_profile="dvr-2005"), expected_version=0)
    selected.save(Episode(episode_id="ep1", project_id=PID, number=1,
                          duration_target_sec=30), expected_version=0)
    selected.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=4, camera_profile="dvr-2005"))
    return selected


def _reference(reference_id: str = "r1", **fields: Any) -> dict[str, Any]:
    return {
        "reference_id": reference_id,
        "input_kind": "hosted_url",
        "role": "mood",
        "owner_scope": "project",
        "path_or_url": "https://example.invalid/creator-annotated-video",
        "notes": "Creator wants the low fixed camera angle.",
        "inspection_tier": 1,
        **fields,
    }


def _post(client: TestClient, url: str, body: dict[str, Any]):
    return client.post(url, json=body, headers=AUTH)


def _create(client: TestClient, reference: dict[str, Any] | None = None):
    return _post(client, BASE, {"reference": reference or _reference(), "expected_version": 0})


def _png() -> bytes:
    target = io.BytesIO()
    Image.new("RGB", (80, 60), (48, 80, 112)).save(target, format="PNG")
    return target.getvalue()


def _upload(client: TestClient, *, reference_id: str = "image1", role: str = "mood",
            filename: str = "room.png", content: bytes | None = None):
    reference = _reference(reference_id, input_kind="image_upload", role=role,
                           path_or_url=filename)
    return client.post(
        BASE + "/upload", headers=AUTH,
        data={"reference_json": json.dumps(reference), "expected_version": "0"},
        files={"files": (filename, _png() if content is None else content, "image/png")},
    )


def _records(store: ProjectStore) -> dict[str, bytes]:
    root = store._root.path
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def _style(**fields: Any) -> dict[str, Any]:
    return {"project_id": PID, **fields}


def _image_payloads(value: Any) -> list[bytes]:
    found: list[bytes] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"data_base64", "image_base64", "png_base64"} and isinstance(child, str):
                found.append(base64.b64decode(child, validate=True))
            else:
                found.extend(_image_payloads(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_image_payloads(child))
    return found


def _sample_timestamps(value: Any) -> list[float]:
    found: list[float] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"timestamp_sec", "time_sec"} and isinstance(child, (int, float)):
                found.append(float(child))
            else:
                found.extend(_sample_timestamps(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_sample_timestamps(child))
    return found


def test_reference_operations_are_in_openapi(app: FastAPI) -> None:
    paths = app.openapi()["paths"]
    expected = {
        "/projects/{project_id}/references": {"get", "post"},
        "/projects/{project_id}/references/upload": {"post"},
        "/projects/{project_id}/references/{reference_id}": {"get"},
        "/projects/{project_id}/references/{reference_id}/revise": {"post"},
        "/projects/{project_id}/references/{reference_id}/remove": {"post"},
        "/projects/{project_id}/references/sample": {"post"},
        "/projects/{project_id}/style-bible": {"post"},
    }
    for path, methods in expected.items():
        assert path in paths, path
        assert methods <= paths[path].keys(), path


def test_hosted_reference_is_explicitly_uninspected_and_portable(
    client: TestClient, store: ProjectStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tier 1 reference handling attempted outbound access")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    result = _create(client)
    assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["expected_version"] == 1
    reference = payload["reference"]
    assert reference["inspection_tier"] == 1
    assert reference["copy_retained"] is False
    assert reference["analysis_status"] == "not_inspected"
    reopened = ProjectStore(ProjectRoot(store._root.path)).load(Reference, "r1")
    assert reopened.path_or_url == _reference()["path_or_url"]
    readback = client.get(BASE + "/r1", headers=AUTH)
    assert readback.status_code == 200, readback.text
    assert readback.json() == payload
    sampled = _post(client, BASE + "/sample", {"reference_id": "r1", "max_frames": 3})
    assert sampled.status_code == 200, sampled.text
    assert "not_inspected" in json.dumps(sampled.json())
    assert _image_payloads(sampled.json()) == []


def test_revision_is_append_only_and_stale_writers_get_409(
    client: TestClient, store: ProjectStore,
) -> None:
    first = _create(client)
    assert first.status_code == 200, first.text
    before = _records(store)
    current = first.json()["reference"]
    revised = {**current, "notes": "Use the long pauses, with less grain."}
    result = _post(client, BASE + "/r1/revise",
                   {"reference": revised, "expected_version": 1})
    assert result.status_code == 200, result.text
    assert result.json()["expected_version"] == 2
    assert result.json()["reference"]["version"] == 2
    assert result.json()["reference"]["supersedes"] == 1
    assert store.load(Reference, "r1", version=1).notes == current["notes"]
    for relative, content in before.items():
        if relative.startswith("references/"):
            assert store._root.resolve(relative).read_bytes() == content
    conflict = _post(client, BASE + "/r1/revise",
                     {"reference": revised, "expected_version": 1})
    assert conflict.status_code == 409, conflict.text
    assert store.load(Reference, "r1").version == 2


@pytest.mark.parametrize("change", [
    {"inspection_tier": 3,
     "attestation": {"authorised_by": "creator", "method": "cli", "recorded_at": "2026-12-04"}},
    {"copy_retained": True},
    {"media_duration_sec": 12.0},
])
def test_revision_cannot_change_creation_decided_fields(
    client: TestClient, store: ProjectStore, change: dict,
) -> None:
    first = _create(client)
    assert first.status_code == 200, first.text
    before = _records(store)
    revised = {**first.json()["reference"], **change}
    result = _post(client, BASE + "/r1/revise", {"reference": revised, "expected_version": 1})
    assert 400 <= result.status_code < 500, result.text
    if "inspection_tier" in change:
        # The entity accepts an attested tier 3, so only the revision rule stops it.
        assert "fixed at creation" in result.text
    assert _records(store) == before
    assert store.load(Reference, "r1").version == 1


def test_duplicate_create_cannot_replace_reference(client: TestClient, store: ProjectStore) -> None:
    assert _create(client).status_code == 200
    before = _records(store)
    duplicate = _create(client, _reference(notes="Unexpected replacement"))
    assert duplicate.status_code == 409, duplicate.text
    assert _records(store) == before


def test_remove_is_versioned_and_retains_history(client: TestClient, store: ProjectStore) -> None:
    created = _create(client)
    assert created.status_code == 200, created.text
    removed = _post(client, BASE + "/r1/remove", {"expected_version": 1})
    assert removed.status_code == 200, removed.text
    assert removed.json()["expected_version"] == 2
    assert store.load(Reference, "r1", version=1).notes == _reference()["notes"]
    listed = client.get(BASE, headers=AUTH)
    assert listed.status_code == 200, listed.text
    assert listed.json()["references"] == []
    repeated = _post(client, BASE + "/r1/remove", {"expected_version": 1})
    assert repeated.status_code == 409, repeated.text


@pytest.mark.parametrize("tier", [2, 3])
def test_unsupported_hosted_copy_and_inspection_are_refused(
    client: TestClient, store: ProjectStore, tier: int,
) -> None:
    before = _records(store)
    fields: dict[str, Any] = {"inspection_tier": tier}
    if tier == 3:
        fields["attestation"] = {"authorised_by": "Creator", "method": "Local lawful copy",
                                 "recorded_at": "2026-11-24"}
    result = _create(client, _reference(**fields))
    assert result.status_code in {400, 403, 422}, result.text
    assert _records(store) == before


def test_uploaded_image_remains_private_and_source_hash_is_checked(
    client: TestClient, store: ProjectStore,
) -> None:
    uploaded = _upload(client)
    assert uploaded.status_code == 200, uploaded.text
    reference = uploaded.json()["reference"]
    relative = reference["path_or_url"]
    assert relative.startswith("references/")
    assert store._root.resolve(relative).read_bytes() == _png()
    assert reference["copy_retained"] is True
    assert not list(store._root.resolve("assets/registry").glob("*.json"))
    sampled = _post(client, BASE + "/sample", {"reference_id": "image1", "max_frames": 1})
    assert sampled.status_code == 200, sampled.text
    images = _image_payloads(sampled.json())
    assert len(images) == 1
    with Image.open(io.BytesIO(images[0])) as image:
        assert image.width > 0 and image.height > 0
    store._root.write_bytes(relative, _png() + b"changed after registration")
    tampered = _post(client, BASE + "/sample", {"reference_id": "image1", "max_frames": 1})
    assert tampered.status_code in {400, 409, 422}, tampered.text


@pytest.mark.parametrize("filename,content", [
    ("room.png", b"not an image"),
    ("room.mp4", b"\x89PNG\r\n\x1a\nwrong container"),
])
def test_reference_upload_refuses_magic_mismatch_without_records(
    client: TestClient, store: ProjectStore, filename: str, content: bytes,
) -> None:
    before = _records(store)
    result = _upload(client, filename=filename, content=content)
    assert result.status_code in {400, 415, 422}, result.text
    assert store.ids(Reference) == []
    assert _records(store) == before


def test_reference_upload_enforces_configured_size_limit(
    settings: Settings, store: ProjectStore,
) -> None:
    limited = settings.model_copy(update={
        "upload": settings.upload.model_copy(update={"max_image_bytes": 32}),
    })
    with TestClient(make_app(limited), base_url=LOOPBACK_BASE,
                    raise_server_exceptions=False) as client:
        result = _upload(client)
    assert result.status_code in {400, 413, 422}, result.text
    assert "max_image_bytes" in result.text
    assert "32" in result.text
    assert store.ids(Reference) == []


def test_reference_path_cannot_escape_project(client: TestClient, store: ProjectStore) -> None:
    before = _records(store)
    result = _create(client, _reference(input_kind="image_upload", path_or_url="../outside.png"))
    assert result.status_code in {400, 422}, result.text
    assert _records(store) == before


@pytest.mark.parametrize("scope", ["episode:missing", "shot:ep1/missing", "shot:missing/s1"])
def test_reference_scope_must_exist(
    client: TestClient, store: ProjectStore, scope: str,
) -> None:
    before = _records(store)
    result = _create(client, _reference(owner_scope=scope))
    assert result.status_code in {400, 404, 422}, result.text
    assert _records(store) == before


@pytest.mark.parametrize("max_frames", [0, -1, 100000])
def test_reference_sampling_has_a_finite_frame_bound(
    client: TestClient, store: ProjectStore, max_frames: int,
) -> None:
    uploaded = _upload(client)
    assert uploaded.status_code == 200, uploaded.text
    result = _post(client, BASE + "/sample", {"reference_id": "image1", "max_frames": max_frames})
    assert result.status_code in {400, 422}, result.text


def test_local_video_sample_is_bounded_deterministic_and_timestamped(
    client: TestClient, store: ProjectStore,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is not on PATH")
    fixture = subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "testsrc2=size=96x72:rate=10:duration=4",
        "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "frag_keyframe+empty_moov",
        "-f", "mp4", "pipe:1",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False)
    assert fixture.returncode == 0, fixture.stderr.decode("utf-8", errors="replace")
    reference = _reference("video1", input_kind="video_upload", path_or_url="room.mp4",
                           start_sec=1, end_sec=2.8)
    uploaded = client.post(
        BASE + "/upload", headers=AUTH,
        data={"reference_json": json.dumps(reference), "expected_version": "0"},
        files={"files": ("room.mp4", fixture.stdout, "video/mp4")},
    )
    assert uploaded.status_code == 200, uploaded.text
    samples = []
    for _ in range(2):
        result = _post(client, BASE + "/sample", {"reference_id": "video1", "max_frames": 3})
        assert result.status_code == 200, result.text
        samples.append(result.json())
    assert samples[0] == samples[1]
    images = _image_payloads(samples[0])
    assert 1 <= len(images) <= 3
    timestamps = _sample_timestamps(samples[0])
    assert len(timestamps) == len(images), samples[0]
    assert timestamps == sorted(timestamps)
    assert all(1 <= timestamp <= 2.8 for timestamp in timestamps)
    for data in images:
        with Image.open(io.BytesIO(data)) as image:
            assert image.width > 0 and image.height > 0
            assert image.width / image.height == pytest.approx(4 / 3, abs=0.02)


def test_framing_reference_cannot_become_style_evidence(
    client: TestClient, store: ProjectStore,
) -> None:
    uploaded = _upload(client, reference_id="panel", role="framing")
    assert uploaded.status_code == 200, uploaded.text
    result = _post(client, STYLE, {
        "expected_version": 0,
        "style_bible": _style(lighting=[{
            "claim": "Match the pencil shading as room lighting.",
            "evidence_tier": "observed", "reference_id": "panel", "timestamp_sec": 0,
        }]),
    })
    assert result.status_code in {400, 422}, result.text
    assert store.versions(StyleBible, PID) == []


def test_hosted_annotation_cannot_be_claimed_as_observed(
    client: TestClient, store: ProjectStore,
) -> None:
    assert _create(client).status_code == 200
    result = _post(client, STYLE, {
        "expected_version": 0,
        "style_bible": _style(camera=[{
            "claim": "Observed locked-off overhead framing.",
            "evidence_tier": "observed", "reference_id": "r1", "timestamp_sec": 2,
        }]),
    })
    assert result.status_code in {400, 422}, result.text
    assert store.versions(StyleBible, PID) == []


def test_style_revision_preserves_provenance_and_unrelated_shot(
    client: TestClient, store: ProjectStore,
) -> None:
    assert _create(client).status_code == 200
    shot_before = store.load(Shot, "s1", episode_id="ep1").model_dump(mode="json")
    bible = _style(camera=[{
        "claim": "Creator requests the reference camera angle.",
        "evidence_tier": "creator", "reference_id": "r1",
    }])
    created = _post(client, STYLE, {"style_bible": bible, "expected_version": 0})
    assert created.status_code == 200, created.text
    first = created.json()["style_bible"]
    revised = {**first, "desired": [{"claim": "Keep the room quiet.", "evidence_tier": "creator"}]}
    changed = _post(client, STYLE, {"style_bible": revised, "expected_version": 1})
    assert changed.status_code == 200, changed.text
    assert changed.json()["expected_version"] == 2
    assert changed.json()["style_bible"]["supersedes"] == 1
    assert store.load(StyleBible, PID, version=1).camera[0].reference_id == "r1"
    conflict = _post(client, STYLE, {"style_bible": revised, "expected_version": 1})
    assert conflict.status_code == 409, conflict.text
    assert store.load(Shot, "s1", episode_id="ep1").model_dump(mode="json") == shot_before


def test_reference_create_is_callable_through_generated_cli(
    settings: Settings, store: ProjectStore, capsys: pytest.CaptureFixture[str],
) -> None:
    result = cli.main([
        "create-reference", "--project-id", PID,
        "--data", json.dumps({"reference": _reference("cli-ref"), "expected_version": 0}),
        "--json",
    ], settings=settings)
    captured = capsys.readouterr()
    assert result == 0, captured.err
    assert json.loads(captured.out)["reference"]["reference_id"] == "cli-ref"
    assert store.load(Reference, "cli-ref").notes == _reference()["notes"]
