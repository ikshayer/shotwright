"""CameraProfile and PostProfile creation/composition coverage.

The composition contract names the operations but not their route templates,
request envelopes, or composition function signatures. These tests assume item
routes ending in a profile identifier, ``create_post_profile`` wrapping
``post_profile``, ``create_camera_profile`` taking ``profile_name`` /
``based_on`` / ``overrides``, and direct composition functions
``compose_render_request(store, *, shot_id, episode_id, run_id, mode)`` and
``compose_post_profile_spec(store)``.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.adapters.blender.scene import RenderRequest
from orchestrator.adapters.postprofile.profile import (
    EncodeSpec,
    OverlaySpec,
    PostProfileSpec,
    build_filter_graph,
    validate_profile,
)
from orchestrator.domain.base import Invalidation
from orchestrator.domain.entities import (
    ArtifactScheduleEntry,
    CameraProfile,
    Episode,
    PostProfile,
    Project,
    Shot,
)
from orchestrator.domain.invalidation import field_invalidation
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.store.json_store import ProjectStore, RecordNotFound
from tests.location_support import create_built_location

from .conftest import TOKEN, TOKEN_HEADER, Op, operations
from .test_parity import _cli

PROFILE_OPERATION_NAMES = {"create_camera_profile", "create_post_profile"}


def _profile_operations(app: FastAPI) -> dict[str, Op]:
    found = {op.name: op for op in operations(app) if op.name in PROFILE_OPERATION_NAMES}
    assert set(found) == PROFILE_OPERATION_NAMES, (
        f"profile creation operations missing from route table: {PROFILE_OPERATION_NAMES - set(found)}"
    )
    return found


def _path(op: Op, *, project_id: str, profile_id: str) -> str:
    path = op.path
    profile_params = []
    for parameter in op.route.dependant.path_params:
        if parameter.name == "project_id":
            value = project_id
        else:
            profile_params.append(parameter.name)
            value = profile_id
        path = path.replace("{" + parameter.name + "}", value)
    assert profile_params, (
        f"{op.key} has no URL profile identifier to compare with the body; "
        "the contract requires URL/body identifier matching"
    )
    return path


def _body(name: str, profile_id: str, *, invalid: bool = False) -> dict[str, Any]:
    if name == "create_camera_profile":
        overrides: dict[str, Any] = {}
        if invalid:
            overrides["field_of_view_mm"] = 0
        return {
            "profile_name": "Test DVR profile",
            "based_on": "dvr-2005",
            "overrides": overrides,
        }
    if name == "create_post_profile":
        return {
            "post_profile": {
                "name": profile_id,
                "semver": "not-semver" if invalid else "1.2.3",
                "stages": [],
            }
        }
    raise AssertionError(name)


def _store(root: Path, project_id: str = "p1") -> ProjectStore:
    projects = ProjectRoot(root)
    projects.make_dir(project_id)
    store = ProjectStore(ProjectRoot(projects.resolve(project_id)))
    store.save(Project(project_id=project_id, title="Profile test", output_profile="dvr-2005"), expected_version=0)
    store.create(CameraProfile(camera_id="dvr-2005", profile_name="dvr-2005", camera_mode="cctv"))
    return store


def _load_profile(store: ProjectStore, name: str, profile_id: str):
    if name == "create_camera_profile":
        return store.load(CameraProfile, profile_id)
    return store.load(PostProfile, profile_id)


def _post(client: TestClient, op: Op, body: dict[str, Any], *, profile_id: str) -> Any:
    return client.request(
        op.method,
        _path(op, project_id="p1", profile_id=profile_id),
        json=body,
        headers={TOKEN_HEADER: TOKEN},
    )


@pytest.mark.parametrize("name", sorted(PROFILE_OPERATION_NAMES))
def test_profile_creation_persists_a_readable_project_local_record(
    app: FastAPI, client: TestClient, name: str,
) -> None:
    store = _store(app.state.settings.project_root)
    op = _profile_operations(app)[name]
    body = _body(name, "profile-created")

    response = _post(client, op, body, profile_id="profile-created")

    assert response.status_code == 200, f"{op.key}: {response.status_code} {response.text}"
    created = _load_profile(store, name, "profile-created")
    assert created.model_dump(mode="json")
    if isinstance(created, CameraProfile):
        assert created.camera_id == "profile-created"
        assert created.profile_name == "Test DVR profile"
        assert created.version == 1
        assert created.supersedes is None
    else:
        assert created.name == "profile-created"


@pytest.mark.parametrize("name", sorted(PROFILE_OPERATION_NAMES))
def test_profile_creation_conflicts_without_overwriting_the_original(
    app: FastAPI, client: TestClient, name: str,
) -> None:
    store = _store(app.state.settings.project_root)
    op = _profile_operations(app)[name]
    body = _body(name, "profile-once")
    first = _post(client, op, body, profile_id="profile-once")
    assert first.status_code == 200, first.text
    original = _load_profile(store, name, "profile-once")

    replacement = json.loads(json.dumps(body))
    if name == "create_camera_profile":
        replacement["profile_name"] = "must not overwrite"
    else:
        replacement["post_profile"]["semver"] = "9.8.7"
    second = _post(client, op, replacement, profile_id="profile-once")

    assert second.status_code == 409, f"{op.key}: {second.status_code} {second.text}"
    assert second.json().get("expected") == 0, second.text
    after = _load_profile(store, name, "profile-once")
    assert after.model_dump(mode="json") == original.model_dump(mode="json")


def test_profile_creation_rejects_url_body_identifier_mismatch(
    app: FastAPI, client: TestClient,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_post_profile"]
    body = _body("create_post_profile", "body-profile")

    response = _post(client, op, body, profile_id="url-profile")

    assert response.status_code == 400, response.text
    assert response.json().get("error") == "request_mismatch", response.text


@pytest.mark.parametrize(
    "forbidden_key",
    ["camera_id", "version", "supersedes", "schema_version", "profile_name"],
)
def test_camera_profile_creation_refuses_server_managed_keys_in_overrides(
    app: FastAPI, client: TestClient, forbidden_key: str,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_camera_profile"]
    body = {
        "profile_name": "Valid Name",
        "based_on": "dvr-2005",
        "overrides": {forbidden_key: "bad" if forbidden_key in {"camera_id", "profile_name"} else 2},
    }

    response = _post(client, op, body, profile_id="cam-bad-override")

    assert response.status_code == 422, response.text
    payload = response.json()
    assert payload.get("error") == "validation_error", payload
    assert forbidden_key in payload.get("message", ""), payload


def test_camera_profile_creation_rejects_unknown_nested_override_with_field_path(
    app: FastAPI, client: TestClient,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_camera_profile"]
    body = {
        "profile_name": "Bad Nested",
        "based_on": "dvr-2005",
        "overrides": {"analog_artifacts": {"vhs": {"nonexistent_flag": True}}},
    }

    response = _post(client, op, body, profile_id="cam-bad-nested")

    assert response.status_code == 422, response.text
    payload = response.json()
    assert payload.get("error") == "validation_error", payload
    assert "analog_artifacts.vhs.nonexistent_flag" in payload.get("message", ""), payload


def test_camera_profile_creation_missing_based_on_returns_404(
    app: FastAPI, client: TestClient,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_camera_profile"]
    body = {"profile_name": "Missing Base", "based_on": "no-such-camera"}

    response = _post(client, op, body, profile_id="cam-missing-base")

    assert response.status_code == 404, response.text
    assert response.json().get("error") == "not_found", response.text


def test_camera_profile_creation_without_based_on_uses_defaults_when_camera_mode_given(
    app: FastAPI, client: TestClient,
) -> None:
    store = _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_camera_profile"]
    body = {"profile_name": "No Base", "overrides": {"camera_mode": "non_cctv"}}

    response = _post(client, op, body, profile_id="cam-no-base")

    assert response.status_code in (200, 201), response.text
    created = store.load(CameraProfile, "cam-no-base")
    assert created.render_semantics_version == 2
    assert created.storage_resolution == (1920, 1080)
    assert created.display_aspect_ratio == "16:9"
    assert created.fps == 24.0
    assert created.camera_mode == "non_cctv"


def test_camera_profile_creation_without_based_on_or_camera_mode_is_refused_and_writes_nothing(
    app: FastAPI, client: TestClient,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_camera_profile"]
    before = _tree_snapshot(app.state.settings.project_root)

    response = _post(client, op, {"profile_name": "No Base"}, profile_id="cam-no-base")

    assert 400 <= response.status_code < 500, response.text
    assert "camera_mode" in response.text, response.text
    assert _tree_snapshot(app.state.settings.project_root) == before


@pytest.mark.parametrize(
    ("based_on", "expected_mode", "expected_res", "expected_fps", "expected_mono"),
    [
        ("dvr-2005", "cctv", [640, 480], 12.0, False),
        ("low-light-bw", "cctv", [352, 288], 10.0, True),
        ("consumer-2002", "non_cctv", [640, 480], 30.0, False),
    ],
)
def test_camera_profile_creation_from_seeded_and_custom_bases(
    app: FastAPI,
    client: TestClient,
    based_on: str,
    expected_mode: str,
    expected_res: list[int],
    expected_fps: float,
    expected_mono: bool,
) -> None:
    create_proj = next(op for op in operations(app) if op.name == "create_project")
    proj_resp = client.request(
        create_proj.method,
        create_proj.path,
        json=Project(project_id="p1", title="Seeded bases", output_profile="dvr-2005").model_dump(mode="json"),
        headers={TOKEN_HEADER: TOKEN},
    )
    assert proj_resp.status_code == 200, proj_resp.text

    op = _profile_operations(app)["create_camera_profile"]
    derived_id = f"from-{based_on}"
    resp = _post(
        client,
        op,
        {
            "profile_name": f"Wide {based_on}",
            "based_on": based_on,
            "overrides": {"field_of_view_mm": 8.0},
        },
        profile_id=derived_id,
    )
    assert resp.status_code == 200, resp.text
    created = resp.json()
    assert created["camera_id"] == derived_id
    assert created["profile_name"] == f"Wide {based_on}"
    assert created["version"] == 1
    assert created["supersedes"] is None
    assert created["camera_mode"] == expected_mode
    assert created["storage_resolution"] == expected_res
    assert created["fps"] == expected_fps
    assert created["monochrome_night"] is expected_mono
    assert created["field_of_view_mm"] == 8.0

    # Also verify creating from a user-made profile inherits its overrides.
    child = _post(
        client,
        op,
        {
            "profile_name": f"Child of {derived_id}",
            "based_on": derived_id,
            "overrides": {"sharpening": 1.25},
        },
        profile_id=f"child-{based_on}",
    )
    assert child.status_code == 200, child.text
    child_data = child.json()
    assert child_data["camera_id"] == f"child-{based_on}"
    assert child_data["field_of_view_mm"] == 8.0
    assert child_data["sharpening"] == 1.25
    assert child_data["camera_mode"] == expected_mode


@pytest.mark.parametrize("name", sorted(PROFILE_OPERATION_NAMES))
def test_profile_creation_uses_the_domain_entity_validators(
    app: FastAPI, client: TestClient, name: str,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)[name]
    body = _body(name, "invalid-profile", invalid=True)

    response = _post(client, op, body, profile_id="invalid-profile")

    assert response.status_code == 422, response.text
    assert response.json().get("error") == "validation_error", response.text
    message = response.json().get("message", "").lower()
    expected = "greater than 0" if name == "create_camera_profile" else "semver must be"
    assert expected in message, response.text


@pytest.mark.parametrize("name", sorted(PROFILE_OPERATION_NAMES))
def test_profile_creation_enters_the_command_boundary_without_a_cascade(
    app: FastAPI,
    client: TestClient,
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)[name]
    body = _body(name, "profile-command")
    active = threading.local()
    original_command = ProjectStore.command
    original_create = ProjectStore.create
    original_save = ProjectStore.save
    calls = {"command": 0, "writes": 0, "cascade": 0}

    @contextmanager
    def tracked_command(self):
        calls["command"] += 1
        with original_command(self):
            active.held = True
            try:
                yield
            finally:
                active.held = False

    def tracked_create(self, entity):
        calls["writes"] += 1
        assert getattr(active, "held", False), "profile creation wrote outside ProjectStore.command()"
        return original_create(self, entity)

    def tracked_save(self, entity, *, expected_version):
        calls["writes"] += 1
        assert getattr(active, "held", False), "profile creation wrote outside ProjectStore.command()"
        return original_save(self, entity, expected_version=expected_version)

    def tracked_cascade(self, plan):
        calls["cascade"] += 1
        raise AssertionError(f"new profile creation must not persist invalidation cascade: {plan}")

    monkeypatch.setattr(ProjectStore, "command", tracked_command)
    monkeypatch.setattr(ProjectStore, "create", tracked_create)
    monkeypatch.setattr(ProjectStore, "save", tracked_save)
    monkeypatch.setattr(ProjectStore, "record_cascade", tracked_cascade)

    response = _post(client, op, body, profile_id="profile-command")

    assert response.status_code == 200, f"{op.key}: {response.status_code} {response.text}"
    assert calls["command"] >= 1
    assert calls["writes"] >= 1
    assert calls["cascade"] == 0


def test_profile_creation_api_and_cli_parity_is_derived_from_the_route_table(
    app: FastAPI,
    client: TestClient,
    tmp_path: Path,
) -> None:
    from click.testing import CliRunner

    entries = _profile_operations(app)
    cli_root = tmp_path / "cli-projects"
    cli_root.mkdir()
    _store(app.state.settings.project_root)
    _store(cli_root)

    for name, op in entries.items():
        profile_id = f"parity-{name}"
        body = _body(name, profile_id)
        api_response = _post(client, op, body, profile_id=profile_id)
        assert api_response.status_code == 200, f"API {op.key}: {api_response.text}"

        args = [
            "--project-root", str(cli_root), name,
            "--data", json.dumps(body), "--json",
        ]
        for parameter in op.route.dependant.path_params:
            value = "p1" if parameter.name == "project_id" else profile_id
            args.extend(["--" + parameter.name.replace("_", "-"), value])
        result = CliRunner().invoke(_cli(), args)

        assert result.exit_code == 0, f"CLI {op.key}: {result.stderr or result.output}"
        assert json.loads(result.stdout) == api_response.json()


def _tree_snapshot(root: Path) -> tuple[tuple[str, str, bytes | None], ...]:
    entries: list[tuple[str, str, bytes | None]] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            entries.append((relative, "directory", None))
        elif path.is_file():
            entries.append((relative, "file", path.read_bytes()))
    return tuple(sorted(entries))


def _json_documents(root: Path) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for path in root.rglob("*.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


def test_fresh_project_materializes_default_profiles_on_disk_and_composes_without_authoring(
    app: FastAPI,
    client: TestClient,
) -> None:
    from orchestrator.service.compose import compose_post_profile_spec, compose_render_request

    project_id = "fresh-project"
    project = Project(project_id=project_id, title="Fresh project", output_profile="dvr-2005")
    create_project = next(op for op in operations(app) if op.name == "create_project")
    response = client.request(
        create_project.method,
        create_project.path,
        json=project.model_dump(mode="json"),
        headers={TOKEN_HEADER: TOKEN},
    )
    assert response.status_code == 200, response.text

    project_root = ProjectRoot(app.state.settings.project_root).resolve(project_id)
    store = ProjectStore(ProjectRoot(project_root))
    saved_project = store.load(Project)
    camera_profile = store.load(CameraProfile, "dvr-2005")
    post_profile = store.load(PostProfile, saved_project.output_profile)
    low_light_camera = store.load(CameraProfile, "low-light-bw")
    low_light_post = store.load(PostProfile, "low-light-bw")
    measured = json.loads(
        (Path(__file__).resolve().parents[2] / "orchestrator" / "service" / "data" / "post_profile.json")
        .read_text(encoding="utf-8")
    )

    documents = _json_documents(project_root)
    assert any(document.get("camera_id") == camera_profile.camera_id for document in documents)
    assert any(document.get("name") == saved_project.output_profile for document in documents)
    assert camera_profile.camera_id == "dvr-2005"
    assert post_profile.name == saved_project.output_profile == "dvr-2005"
    assert low_light_camera.camera_id == low_light_post.name == "low-light-bw"
    assert low_light_camera.monochrome_night is True
    assert low_light_camera.storage_resolution == (352, 288)
    assert low_light_camera.display_aspect_ratio == "4:3"
    assert low_light_camera.fps == 10.0
    assert field_invalidation(CameraProfile, "monochrome_night") is Invalidation.REBUILD
    assert "UNMEASURED PLACEHOLDER" in low_light_post.provenance
    assert post_profile.semver == measured["profile_version"]
    ffmpeg_identity = post_profile.pinned_binaries["ffmpeg"]
    ffmpeg_identity_lines = ffmpeg_identity.splitlines()
    assert ffmpeg_identity.startswith("ffmpeg version ")
    assert "\r" not in ffmpeg_identity
    assert len(ffmpeg_identity_lines) > 1
    assert any(line.startswith("configuration: ") for line in ffmpeg_identity_lines)
    assert any(line.startswith("libav") for line in ffmpeg_identity_lines)
    assert [stage.name for stage in post_profile.stages] == [stage["name"] for stage in measured["stages"]]
    for actual, source in zip(post_profile.stages, measured["stages"], strict=True):
        expected_params = dict(source.get("params", {}))
        if "from_schedule" in source:
            expected_params["from_schedule"] = source["from_schedule"]
        assert actual.filter == source["filter"]
        assert actual.params == expected_params
        assert actual.seed_source == ("shot_degrade_seed" if source.get("seeded") else None)

    store.save(
        Episode(episode_id="ep-default", project_id=project_id, number=1, duration_target_sec=30),
        expected_version=0,
    )
    create_built_location(store)
    shot = Shot(
        shot_id="shot-default",
        episode_id="ep-default",
        location_id="loc-test",
        camera_profile=camera_profile.camera_id,
        duration_sec=5.625,
        degrade_seed=15062025,
    )
    store.create(shot)

    # No camera is invented: the seeded profile has no camera_position, so composing
    # fails with a clear "place the camera" error until the creator places one.
    assert camera_profile.camera_position is None
    with pytest.raises(JobError, match="camera_position"):
        compose_render_request(
            store, shot_id=shot.shot_id, episode_id=shot.episode_id,
            run_id="run-unplaced-camera", mode="master",
        )
    placed = camera_profile.model_copy(
        update={**camera_profile.next_version(), "camera_position": (0.0, -1.5, 1.5)},
    )
    _, camera_token = store.load_with_version(CameraProfile, "dvr-2005")
    store.revise(placed, expected_version=camera_token)
    camera_profile = store.load(CameraProfile, "dvr-2005")

    before = _tree_snapshot(project_root)
    request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id,
        run_id="run-fresh-project", mode="master",
    )
    profile_spec = compose_post_profile_spec(store, camera_profile)
    after = _tree_snapshot(project_root)

    assert isinstance(request, RenderRequest)
    assert request.camera_profile == camera_profile
    assert request.duration_sec == 5.625
    assert request.degrade_seed == 15062025
    assert isinstance(profile_spec, PostProfileSpec)
    assert profile_spec.identity == post_profile
    assert profile_spec.output_fps == measured["output_fps"]
    assert profile_spec.storage_resolution == tuple(measured["storage_resolution"])
    assert profile_spec.sample_aspect_ratio == measured["sample_aspect_ratio"]
    assert profile_spec.artifact_schedule == tuple(
        ArtifactScheduleEntry.model_validate(item) for item in measured["artifact_schedule"]
    )
    overlay_stage = next(stage for stage in measured["stages"] if stage["filter"] == "drawtext")
    assert profile_spec.overlay == OverlaySpec(
        **overlay_stage["params"],
        placement="in_recording",
    )
    assert profile_spec.encode == EncodeSpec.model_validate(measured["encode"])
    assert after == before, "composition changed the project tree"

    low_light_spec = PostProfileSpec(
        identity=low_light_post,
        output_fps=int(low_light_camera.fps),
        storage_resolution=low_light_camera.storage_resolution,
        sample_aspect_ratio="12/11",
        artifact_schedule=tuple(low_light_camera.frame_drop_schedule),
        overlay=OverlaySpec.model_validate(
            low_light_post.overlay.model_dump(
                exclude={"schema_version": True, "font_relative": True,
                         "indicator": {"schema_version"}}
            )
        ),
        encode=EncodeSpec.model_validate(
            low_light_post.encode.model_dump(exclude={"schema_version"})
            | {"codec": low_light_camera.codec}
        ),
    )
    # Real composition of a profile with a battery/REC indicator. The nested indicator
    # entity's schema_version must not leak into the FFmpeg spec (it broke when entity
    # records moved to schema 2 while the indicator spec stayed at 1).
    low_light_override = Shot(
        shot_id="shot-low-light-override", episode_id="ep-default",
        camera_profile=low_light_camera.camera_id, duration_sec=5.625,
        post_profile=low_light_post.name,
    )
    assert compose_post_profile_spec(store, low_light_camera, shot=low_light_override) == low_light_spec
    assert Fraction(*low_light_spec.storage_resolution) == Fraction(11, 9)
    assert Fraction(*low_light_spec.storage_resolution) * Fraction(12, 11) == Fraction(4, 3)
    low_light_checked = validate_profile(
        low_light_spec, low_light_camera, master_frames=300, master_rate=Fraction(60, 1),
    )
    assert low_light_checked.profile.sample_aspect_ratio == "12/11"
    low_light_graph = build_filter_graph(
        low_light_checked, shot_id="shot-low-light", degrade_seed=71,
        font_path="assets/fonts/overlay.ttf",
    )
    assert low_light_graph.endswith("setsar=12/11")
    assert low_light_graph.count("drawtext=") == 2
    assert low_light_graph.index("text='CAM 03") < low_light_graph.index(r"text='REC \[||||\]'")
    assert r"text='REC \[||||\]':x=8:y=8:fontsize=12:fontcolor=white:box=1:boxcolor=black@0.4" in low_light_graph
    assert low_light_graph.index(r"text='REC \[||||\]'") < low_light_graph.index("noise=")
    assert low_light_post.overlay.indicator.placement == "in_recording"
    assert "saturation=0" not in low_light_graph

    low_light_shot = Shot(
        shot_id="shot-low-light",
        episode_id="ep-default",
        location_id="loc-test",
        camera_profile=low_light_camera.camera_id,
        duration_sec=5.625,
    )
    store.create(low_light_shot)
    low_light_placed = low_light_camera.model_copy(
        update={**low_light_camera.next_version(), "camera_position": (0.0, -1.5, 1.5)},
    )
    _, low_light_token = store.load_with_version(CameraProfile, "low-light-bw")
    store.revise(low_light_placed, expected_version=low_light_token)
    low_light_camera = store.load(CameraProfile, "low-light-bw")
    low_light_render = compose_render_request(
        store, shot_id=low_light_shot.shot_id, episode_id=low_light_shot.episode_id,
        run_id="run-low-light", mode="master",
    )
    assert low_light_render.camera_profile == low_light_camera

    # Select a second, project-local profile copied from the materialized default.
    # The identity assertion distinguishes using Project.output_profile from always
    # returning a hard-coded dvr-2005 identity.
    selected_profile = post_profile.model_copy(update={"name": "selected-profile"})
    store.save(selected_profile, expected_version=0)
    current_project, mutation_token = store.load_with_version(Project)
    store.save(
        current_project.model_copy(update={"output_profile": selected_profile.name}),
        expected_version=mutation_token,
    )
    before_selected = _tree_snapshot(project_root)
    selected_spec = compose_post_profile_spec(store, camera_profile)
    after_selected = _tree_snapshot(project_root)

    assert selected_spec.identity == selected_profile
    assert selected_spec.identity.name == "selected-profile"
    assert after_selected == before_selected, "PostProfile composition changed the project tree"


def test_project_can_be_created_without_an_output_profile_or_implicit_degradation(
    app: FastAPI,
    client: TestClient,
) -> None:
    from orchestrator.service.compose import compose_post_profile_spec

    create_op = next(op for op in operations(app) if op.name == "create_project")
    response = client.request(
        create_op.method,
        create_op.path,
        json={"project_id": "photographic-stills", "title": "Photographic stills"},
        headers={TOKEN_HEADER: TOKEN},
    )

    assert response.status_code == 200, response.text
    assert response.json()["output_profile"] is None
    project_dir = ProjectRoot(app.state.settings.project_root).resolve("photographic-stills")
    store = ProjectStore(ProjectRoot(project_dir))
    project = store.load(Project)
    assert project.output_profile is None
    # Seeded profile records remain available for projects that opt into a look, but
    # omission must not silently pick one for this photographic stills project.
    assert store.load(PostProfile, "dvr-2005").name == "dvr-2005"
    with pytest.raises(RecordNotFound):
        compose_post_profile_spec(store, store.load(CameraProfile, "dvr-2005"))


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("output_fps", 12),
        ("storage_resolution", [640, 480]),
        ("sample_aspect_ratio", "1/1"),
        ("artifact_schedule", []),
    ],
)
def test_create_post_profile_refuses_removed_post_profile_fields(
    app: FastAPI, client: TestClient, field_name: str, value: object,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_post_profile"]
    body = {
        "post_profile": {
            "name": "bad-fields",
            "semver": "1.0.0",
            "stages": [],
            field_name: value,
        }
    }

    response = _post(client, op, body, profile_id="bad-fields")

    assert response.status_code == 422, response.text
    payload = response.json()
    assert payload.get("error") == "validation_error", payload
    assert field_name in payload.get("message", ""), payload


def test_create_post_profile_refuses_codec_on_encode(
    app: FastAPI, client: TestClient,
) -> None:
    _store(app.state.settings.project_root)
    op = _profile_operations(app)["create_post_profile"]
    body = {
        "post_profile": {
            "name": "bad-encode-codec",
            "semver": "1.0.0",
            "stages": [],
            "encode": {
                "codec": "libx264",
                "preset": "medium",
                "crf": 30,
                "pix_fmt": "yuv420p",
                "threads": 1,
            },
        }
    }

    response = _post(client, op, body, profile_id="bad-encode-codec")

    assert response.status_code == 422, response.text
    payload = response.json()
    assert payload.get("error") == "validation_error", payload
    assert "codec" in payload.get("message", ""), payload


def test_seed_profiles_produce_same_spec_values_for_paired_cameras(tmp_path: Path) -> None:
    from orchestrator.service.compose import compose_post_profile_spec
    from orchestrator.service.dependencies import create_project
    from orchestrator.service.runner import postprofile_spec_from_camera

    store = ProjectStore(ProjectRoot(tmp_path))
    create_project(store, Project(project_id="seed-check", title="Seed check", output_profile="dvr-2005"))
    store.save(
        Episode(episode_id="ep1", project_id="seed-check", number=1, duration_target_sec=30),
        expected_version=0,
    )

    expected = {
        "dvr-2005": (
            12,
            (640, 480),
            "1/1",
            "libx264",
            (
                ArtifactScheduleEntry(type="drop", start_frame=24, count=6),
                ArtifactScheduleEntry(type="freeze", start_frame=48, count=11),
            ),
        ),
        "low-light-bw": (10, (352, 288), "12/11", "libx264", ()),
        "consumer-2002": (30, (640, 480), "1/1", "libx264", ()),
    }

    for profile_id, (fps, res, sar, codec, schedule) in expected.items():
        camera = store.load(CameraProfile, profile_id)
        shot = Shot(
            shot_id=f"shot-{profile_id}",
            episode_id="ep1",
            camera_profile=profile_id,
            post_profile=profile_id,
            duration_sec=10.0,
        )
        base = compose_post_profile_spec(store, camera, shot=shot)
        derived = postprofile_spec_from_camera(camera, base)
        for spec in (base, derived):
            assert spec.output_fps == fps
            assert spec.storage_resolution == res
            assert spec.sample_aspect_ratio == sar
            assert spec.encode.codec == codec
            assert spec.artifact_schedule == schedule
