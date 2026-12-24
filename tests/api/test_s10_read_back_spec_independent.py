"""Round S10: the AI can read back what it made. Written from the S10 brief.

Everything about what the AI sees goes through the MCP adapter in front of the real app.
Jobs are journal records and materials are small fixed PNGs; nothing starts a worker.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageChops, ImageDraw

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.domain.entities import (
    CameraProfile,
    Episode,
    Job,
    Location,
    Project,
    Script,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.jobs.journal import append_job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.dependencies import create_project
from orchestrator.store.json_store import ProjectStore
from tests.service import test_surface_maps as material_fixtures

from .conftest import TOKEN
from .test_mcp_adapter import AppTransport, _rpc


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {"stages": [
        {"stage": spec.stage_id, "status": "ready", "reason": "test"} for spec in STAGE_REGISTRY
    ]}


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


@pytest.fixture
def server(client: TestClient) -> mcp.McpServer:
    return mcp.McpServer(AppTransport(client))


@pytest.fixture
def store(settings: Settings) -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir("p1")
    project = ProjectStore(ProjectRoot(root.resolve("p1")))
    create_project(project, Project(project_id="p1", title="S10", output_profile="dvr-2005"))
    return project


# -- MCP helpers -------------------------------------------------------------


def _raw(server: mcp.McpServer, name: str, **arguments: Any) -> tuple[bool, str, list[dict[str, Any]]]:
    response = server.handle(_rpc(
        "tools/call", request_id=7, params={"name": f"pipeline_{name}", "arguments": arguments},
    ))
    assert response is not None and "result" in response, response
    result = response["result"]
    text = "\n".join(block["text"] for block in result["content"] if block.get("type") == "text")
    return bool(result.get("isError")), text, result["content"]


def _call(server: mcp.McpServer, name: str, **arguments: Any) -> Any:
    failed, text, _ = _raw(server, name, project_id="p1", **arguments)
    assert not failed, f"{name} failed: {text}"
    payload = json.loads(text)
    return payload.get("body", payload)


def _refused(server: mcp.McpServer, name: str, **arguments: Any) -> dict[str, Any]:
    failed, text, _ = _raw(server, name, project_id="p1", **arguments)
    assert failed, f"{name} unexpectedly succeeded: {text}"
    payload = json.loads(text[text.index("{"):])
    return payload.get("body", payload)


def _only_shot(payload: Any) -> dict[str, Any]:
    rows = payload if isinstance(payload, list) else payload.get("shots", [payload])
    assert len(rows) == 1
    return rows[0]


def _episode(server: mcp.McpServer) -> dict[str, Any]:
    return _call(server, "create_episode", payload={"episode": {
        "episode_id": "ep1", "project_id": "p1", "number": 1, "duration_target_sec": 60,
    }})


def _draft(server: mcp.McpServer, logline: str = "Draft") -> dict[str, Any]:
    return _call(server, "draft_script", episode_id="ep1", payload={
        "script": {"script_id": "sc", "episode_id": "ep1", "logline": logline},
    })


def _shot_body(shot_id: str, **extra: Any) -> dict[str, Any]:
    return {"shot_id": shot_id, "episode_id": "ep1", "duration_sec": 3,
            "camera_profile": "dvr-2005", **extra}


# -- 1. the mutation token round trip ----------------------------------------

# kind -> (class, record id, episode id, id arguments, revise tool, result key)
_KINDS: dict[str, tuple[type, str, str | None, dict[str, str], str, str]] = {
    "script": (Script, "sc", "ep1", {"episode_id": "ep1", "script_id": "sc"}, "revise_script", "script"),
    "shot": (Shot, "sh", "ep1", {"episode_id": "ep1", "shot_id": "sh"}, "revise_shot", "shot"),
    "camera": (CameraProfile, "cam-a", None, {"camera_id": "cam-a"},
               "revise_camera_profile", "camera_profile"),
    "location": (Location, "hall", None, {"location_id": "hall"}, "revise_location", "location"),
}


def _create(server: mcp.McpServer, kind: str) -> int:
    """Create the entity and return the token the create result itself states."""
    if kind == "location":
        return _call(server, "create_location", location_id="hall", payload={
            "location": {"location_id": "hall", "build_script": "import bpy\n"},
        })["expected_version"]
    if kind == "camera":
        return _call(server, "create_camera_profile", camera_id="cam-a", payload={
            "based_on": "dvr-2005", "profile_name": "A",
        })["expected_version"]
    _episode(server)
    if kind == "script":
        return _draft(server)["expected_version"]
    return _only_shot(_call(server, "propose_shots", episode_id="ep1", payload={
        "shots": [_shot_body("sh")],
    }))["expected_version"]


def _revision(kind: str, step: int, token: int) -> dict[str, Any]:
    changes = {
        "location": {"build_script": f"import bpy\n# {step}\n"},
        "camera": {"camera_target": [step, 1, 1]},
        "script": {"logline": f"Logline {step}"},
        "shot": {"narrative_beat": f"Beat {step}"},
    }[kind]
    return {**_KINDS[kind][3], "payload": {"changes": changes, "expected_version": token}}


def _revise(server: mcp.McpServer, kind: str, step: int, token: int) -> int:
    """Revise and return the token the revise result itself states."""
    result = _call(server, _KINDS[kind][4], **_revision(kind, step, token))
    return result.get(_KINDS[kind][5], result)["expected_version"]


def _read(server: mcp.McpServer, kind: str) -> dict[str, Any]:
    tool = "get_camera_profile" if kind == "camera" else f"get_{kind}"
    result = _call(server, tool, **_KINDS[kind][3])
    nested = result.get(_KINDS[kind][5])
    return nested if isinstance(nested, dict) else result


def _move_token_ahead(store: ProjectStore, kind: str) -> None:
    """Rewrite the record unchanged, as status changes do: the token moves, `version` does not."""
    cls, record_id, episode_id = _KINDS[kind][:3]
    record, token = store.load_with_version(cls, record_id, episode_id=episode_id)
    store.update(record, expected_version=token)


@pytest.mark.parametrize("kind", list(_KINDS))
def test_tokens_from_mutations_reads_and_conflicts_are_accepted_by_the_next_revise(
    server: mcp.McpServer, store: ProjectStore, kind: str,
) -> None:
    # From the create result, then from the revise result, with no read in between.
    token = _create(server, kind)
    token = _revise(server, kind, 1, token)
    token = _revise(server, kind, 2, token)

    # From the read tool, after the token has moved ahead of the content version.
    _move_token_ahead(store, kind)
    _move_token_ahead(store, kind)
    seen = _read(server, kind)
    assert seen["expected_version"] != seen["version"], "scenario must separate token from version"
    _revise(server, kind, 3, seen["expected_version"])

    # From the conflict a stale token raises.
    error = _refused(server, _KINDS[kind][4], **_revision(kind, 4, token))
    assert error["kind"] == "version_conflict", error
    assert error["actual"] == error["expected_version"], error
    _revise(server, kind, 4, error["expected_version"])


def test_heads_nested_in_get_shot_get_episode_and_profile_listing_give_working_tokens(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _create(server, "location")
    _create(server, "camera")
    _episode(server)
    _draft(server)
    _call(server, "propose_shots", episode_id="ep1", payload={
        "shots": [_shot_body("sh", location_id="hall", camera_profile="cam-a")],
    })
    for kind in _KINDS:
        _move_token_ahead(store, kind)

    shot = _call(server, "get_shot", episode_id="ep1", shot_id="sh")
    assert shot["camera_profile"]["camera_id"] == "cam-a"
    assert shot["location"]["location_id"] == "hall"
    _revise(server, "location", 1, shot["location"]["expected_version"])
    _revise(server, "camera", 1, shot["camera_profile"]["expected_version"])

    listed = _call(server, "get_camera_profile")["profiles"]
    row = next(item for item in listed if item["camera_id"] == "cam-a")
    _revise(server, "camera", 2, row["expected_version"])

    episode = _call(server, "get_episode", episode_id="ep1")
    _revise(server, "script", 1, episode["scripts"][0]["expected_version"])
    _revise(server, "shot", 1, episode["shots"][0]["expected_version"])


def test_derivation_accepts_read_tokens_returns_new_ones_and_conflicts_recover(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _episode(server)
    drafted = _call(server, "draft_script", episode_id="ep1", payload={"script": {
        "script_id": "sc", "episode_id": "ep1", "logline": "A hallway shifts.",
        "beats": [{"beat_id": "b1", "target_sec": 5, "subtlety": 1, "scene_direction": {
            "location_id": "hall", "camera_profile": "dvr-2005", "framing": "wide",
        }}],
        "beat_to_shot": {"b1": "sh"},
        "scenes": [{"location_id": "hall", "build_script": "import bpy\n"}],
    }})

    def bump_episode() -> None:
        record, token = store.load_with_version(Episode, "ep1")
        store.save(record, expected_version=token)

    bump_episode()  # the Episode token moves ahead of anything the AI might guess
    episode_token = _call(server, "get_episode", episode_id="ep1")["episode"]["expected_version"]
    derive = {"episode_id": "ep1", "script_id": "sc"}
    first = _call(server, "derive_script_scene_plan", **derive, payload={
        "expected_version": drafted["expected_version"], "expected_episode_version": episode_token,
        "expected_shot_versions": {"sh": 0}, "expected_location_versions": {"hall": 0},
    })

    def tokens() -> dict[str, Any]:
        shot = _call(server, "get_shot", episode_id="ep1", shot_id="sh")
        return {
            "expected_version": _call(server, "get_script", **derive)["expected_version"],
            "expected_episode_version":
                _call(server, "get_episode", episode_id="ep1")["episode"]["expected_version"],
            "expected_shot_versions": {"sh": shot["shot"]["expected_version"]},
            "expected_location_versions": {
                "hall": _call(server, "get_location", location_id="hall")["expected_version"],
            },
        }

    current = tokens()
    for key, head in (("expected_version", "script"), ("expected_episode_version", "episode")):
        assert first[head]["expected_version"] == current[key], head
    _call(server, "derive_script_scene_plan", **derive, payload=current)

    # A stale Episode token: the conflict's token must be the one that unblocks the call.
    current = tokens()
    bump_episode()
    error = _refused(server, "derive_script_scene_plan", **derive, payload=current)
    assert error["kind"] == "version_conflict", error
    _call(server, "derive_script_scene_plan", **derive, payload={
        **current, "expected_episode_version": error["expected_version"],
    })

    # A stale Shot token, likewise.
    current = tokens()
    _move_token_ahead(store, "shot")
    error = _refused(server, "derive_script_scene_plan", **derive, payload=current)
    assert error["kind"] == "version_conflict", error
    _call(server, "derive_script_scene_plan", **derive, payload={
        **current, "expected_shot_versions": {"sh": error["expected_version"]},
    })


# -- 2 and 3. reading Episodes, Shots and CameraProfiles ----------------------


def _append_output(
    store: ProjectStore, shot_id: str, output_id: str, kind: ShotOutputKind, position: int,
) -> None:
    relative = f"renders/{output_id}.bin"
    data = output_id.encode()
    store._root.write_bytes(relative, data)
    rendered = kind is ShotOutputKind.PREVIEW
    store.append_shot_output(ShotOutput(
        output_id=output_id, episode_id="ep1", shot_id=shot_id, record_version=1, kind=kind,
        relative_path=relative, content_sha256=hashlib.sha256(data).hexdigest(),
        engine_id="BLENDER_EEVEE" if rendered else None,
        engine_build="5.2.0" if rendered else None,
    ), expected_version=position)


def test_episode_lists_shots_in_story_order_with_the_newest_visual_output(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _episode(server)
    order = ["z-opening", "a-middle", "m-ending"]  # neither sorted nor reverse sorted
    for shot_id in order:
        _call(server, "propose_shots", episode_id="ep1", payload={
            "shots": [_shot_body(shot_id, narrative_beat=f"beat of {shot_id}")],
        })
    _append_output(store, "z-opening", "prev-old", ShotOutputKind.PREVIEW, 0)
    _append_output(store, "z-opening", "still-new", ShotOutputKind.STILL, 1)
    _append_output(store, "z-opening", "scene-newest", ShotOutputKind.SCENE, 2)
    _append_output(store, "a-middle", "scene-only", ShotOutputKind.SCENE, 0)

    body = _call(server, "get_episode", episode_id="ep1")

    assert body["scripts"] == []
    assert body["episode"]["episode_id"] == "ep1"
    rows = body["shots"]
    assert [row["shot_id"] for row in rows] == order
    assert [row["latest_output_id"] for row in rows] == ["still-new", None, None]
    assert [row["narrative_beat"] for row in rows] == [f"beat of {item}" for item in order]
    assert {"duration_sec", "location_id", "camera_profile", "status"} <= set(rows[0])


def _beat_script(server: mcp.McpServer, script_id: str, mapped: list[str]) -> None:
    """A Script whose beats, in order, map to the given Shot ids."""
    _call(server, "draft_script", episode_id="ep1", payload={"script": {
        "script_id": script_id, "episode_id": "ep1", "logline": script_id,
        "beats": [{"beat_id": f"b{n}", "target_sec": 3, "subtlety": 1} for n in range(len(mapped))],
        "beat_to_shot": {f"b{n}": shot_id for n, shot_id in enumerate(mapped)},
    }})


def _listed_shots(server: mcp.McpServer) -> list[str]:
    return [row["shot_id"] for row in _call(server, "get_episode", episode_id="ep1")["shots"]]


def test_episode_lists_shots_in_script_beat_order_then_the_rest(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _episode(server)
    _call(server, "propose_shots", episode_id="ep1", payload={
        "shots": [_shot_body(shot_id) for shot_id in ("s-a", "s-x", "s-c", "s-y")],
    })
    _beat_script(server, "sc", ["s-c", "s-a"])

    assert _listed_shots(server) == ["s-c", "s-a", "s-x", "s-y"]


def test_episode_stays_readable_while_scripts_are_unfinished_or_disagree(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _episode(server)
    _call(server, "propose_shots", episode_id="ep1", payload={
        "shots": [_shot_body("s-a"), _shot_body("s-b")],
    })
    # Beats that name a Shot not derived yet: normal between drafting and deriving.
    _beat_script(server, "early", ["s-b", "not-derived-yet", "s-a"])
    assert sorted(_listed_shots(server)) == ["s-a", "s-b"]
    # Two drafts that order the same Shots differently must not make the Episode unreadable.
    _beat_script(server, "other", ["s-a", "s-b"])
    assert sorted(_listed_shots(server)) == ["s-a", "s-b"]


def test_episode_names_the_newest_output_without_reading_output_files(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _episode(server)
    _call(server, "propose_shots", episode_id="ep1", payload={"shots": [_shot_body("sh")]})
    for position, output_id in enumerate(("gone", "edited", "newest")):
        _append_output(store, "sh", output_id, ShotOutputKind.STILL, position)
    (store._root.resolve("renders") / "gone.bin").unlink()
    (store._root.resolve("renders") / "edited.bin").write_bytes(b"changed on disk")

    row = _call(server, "get_episode", episode_id="ep1")["shots"][0]
    assert row["latest_output_id"] == "newest"

    (store._root.resolve("renders") / "newest.bin").write_bytes(b"changed too")
    row = _call(server, "get_episode", episode_id="ep1")["shots"][0]
    assert row["latest_output_id"] == "newest"


def test_empty_episode_reads_and_missing_ids_say_404(
    server: mcp.McpServer, client: TestClient, store: ProjectStore,
) -> None:
    _episode(server)
    body = _call(server, "get_episode", episode_id="ep1")
    assert body["shots"] == [] and body["scripts"] == []

    for path, missing in (
        ("/projects/p1/episodes/nope", "nope"),
        ("/projects/p1/episodes/ep1/scripts/no-script", "no-script"),
        ("/projects/p1/episodes/ep1/shots/no-shot", "no-shot"),
        ("/projects/p1/camera-profiles?camera_id=no-cam", "no-cam"),
    ):
        response = client.get(path)
        assert response.status_code == 404, (path, response.status_code, response.text)
        assert missing in response.text, (path, response.text)


def test_thirty_realistic_shots_fit_in_15000_characters(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _episode(server)
    _draft(server, "The stuck lift climbs past floors the building does not have.")
    beat = "The lift stops between floors; the lamp dips and someone breathes near the door panel. "
    _call(server, "propose_shots", episode_id="ep1", payload={"shots": [
        _shot_body(f"shot-{index:02d}", narrative_beat=beat) for index in range(30)
    ]})
    for index in range(30):
        _append_output(store, f"shot-{index:02d}", f"{index:032x}", ShotOutputKind.STILL, 0)

    failed, text, _ = _raw(server, "get_episode", project_id="p1", episode_id="ep1")

    assert not failed, text
    assert len(text) < 15_000, len(text)
    payload = json.loads(text)
    rows = payload.get("body", payload)["shots"]
    assert [row["shot_id"] for row in rows] == [f"shot-{index:02d}" for index in range(30)]
    assert [row["latest_output_id"] for row in rows] == [f"{index:032x}" for index in range(30)]


def test_get_shot_follows_current_heads_and_camera_profile_reads_full_and_listed(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    _create(server, "location")
    pose = {
        "camera_position": [1.5, -2.0, 1.6], "camera_target": [0.0, 1.0, 1.2],
        "field_of_view_mm": 28, "exposure_ev": -0.7, "focus_distance_m": 3.25,
    }
    created = _call(server, "create_camera_profile", camera_id="cam-a", payload={
        "based_on": "dvr-2005", "profile_name": "A", "overrides": pose,
    })
    _episode(server)
    _call(server, "propose_shots", episode_id="ep1", payload={"shots": [
        _shot_body("sh", location_id="hall", camera_profile="cam-a", narrative_beat="hold"),
        _shot_body("bare", camera_profile="cam-a"),
    ]})
    _call(server, "revise_camera_profile", camera_id="cam-a", payload={
        "changes": {"camera_target": [2.0, 2.0, 2.0]}, "expected_version": created["expected_version"],
    })
    pose["camera_target"] = [2.0, 2.0, 2.0]

    shot = _call(server, "get_shot", episode_id="ep1", shot_id="sh")
    assert shot["shot"]["narrative_beat"] == "hold"
    assert shot["camera_profile"]["version"] == store.load(CameraProfile, "cam-a").version == 2
    assert shot["location"]["version"] == 1
    assert _call(server, "get_shot", episode_id="ep1", shot_id="bare")["location"] is None

    full = _call(server, "get_camera_profile", camera_id="cam-a")
    full = full.get("camera_profile", full)
    listed = _call(server, "get_camera_profile")["profiles"]
    row = next(item for item in listed if item["camera_id"] == "cam-a")
    for entry in (full, row):
        for field, value in pose.items():
            assert entry[field] == pytest.approx(value), field
        assert entry["depth_of_field"] == full["depth_of_field"]
    assert {"consumer-2002", "dvr-2005", "low-light-bw", "cam-a"} <= {item["camera_id"] for item in listed}


# -- 4. smaller job lists ----------------------------------------------------


def _job(store: ProjectStore, index: int, **fields: Any) -> str:
    job_id = f"{index:08x}" + "f" * 24
    stamp = f"2026-12-24T00:{index // 60:02d}:{index % 60:02d}Z"
    append_job(store._root, Job(**{
        "job_id": job_id, "type": "scene", "state": "completed", "progress": 1.0,
        "created_at": stamp, "started_at": stamp, "finished_at": stamp,
        "current_phase": "complete", **fields,
    }))
    return job_id


def test_job_type_combines_with_state_and_paging(server: mcp.McpServer, store: ProjectStore) -> None:
    jobs: dict[str, tuple[str, str]] = {}
    for index in range(36):
        job_type = ("scene", "render", "location_build")[index % 3]
        state = "failed" if index % 4 == 0 else "completed"
        jobs[_job(store, index, type=job_type, state=state)] = (job_type, state)

    def walk(job_type: list[str], state: str | None = None) -> list[str]:
        filters: dict[str, Any] = {"job_type": job_type, **({"state": state} if state else {})}
        newest_first = [
            job_id for job_id, (kind, job_state) in reversed(list(jobs.items()))
            if kind in job_type and state in (None, job_state)
        ]
        seen: list[str] = []
        offset = 0
        while True:
            page = _call(server, "report_jobs", limit=4, offset=offset, **filters)
            assert page["total"] == len(newest_first), page["total"]
            seen += [row["job_id"] for row in page["jobs"]]
            assert seen == newest_first[:offset + 4]
            if page.get("next_offset") is None:
                assert seen == newest_first
                return seen
            assert page["next_offset"] == offset + 4
            offset = page["next_offset"]

    assert len(walk(["render"])) == 12
    assert len(walk(["scene", "location_build"])) == 24
    assert len(walk(["scene", "render"], "failed")) == 6
    past = _call(server, "report_jobs", job_type=["scene"], offset=50)
    assert past["jobs"] == [] and past["total"] == 12 and past.get("next_offset") is None


@pytest.mark.parametrize("requested", [["not-a-job"], ["scene", "not-a-job"]])
def test_unknown_job_type_is_an_error_that_lists_the_known_types(
    server: mcp.McpServer, store: ProjectStore, requested: list[str],
) -> None:
    failed, text, _ = _raw(server, "report_jobs", project_id="p1", job_type=requested)

    assert failed, text
    assert "not-a-job" in text
    for known in ("location_build", "scene", "render", "degrade", "prop_reference", "prop_mesh",
                  "prop_turntable", "surface_maps", "cut_assembly", "export", "generate_audio"):
        assert known in text, known


def test_hundred_finished_jobs_list_stays_small_and_detail_stays_available(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    warnings = [
        f"placement {index}: 'asset-{index:02d}' intersects 'room_wall' by 0.04 m; "
        "move it away from the wall or confirm the contact is intended"
        for index in range(60)
    ]
    result = {
        "output_ids": [f"{index:032x}" for index in range(12)],
        "output_path": "renders/ep1/shot-01/still-000000000001.png",
        "placement_report": [{"name": f"prop-{index}", "bounds": [0, 0, 0, 1, 1, 1]} for index in range(90)],
        "warning_details": [
            {"code": f"placement_code_{index % 5}", "message": message}
            for index, message in enumerate(warnings)
        ],
    }
    error = "Blender build script failed: NameError: name 'wall_material' is not defined (line 212)"
    ids = []
    for index in range(100):
        failed = index % 10 == 0
        ids.append(_job(
            store, index, warnings=warnings, result=None if failed else result,
            state="failed" if failed else "completed",
            error_kind="adapter_error" if failed else None,
            error_message=error if failed else None,
            error_traceback="Traceback line\n" * 300 if failed else None,
        ))

    failed_call, text, _ = _raw(server, "report_jobs", project_id="p1", limit=100)

    assert not failed_call, text
    assert len(text) < 75_000, len(text)
    payload = json.loads(text)
    body = payload.get("body", payload)
    rows = {row["job_id"]: row for row in body["jobs"]}
    assert set(rows) == set(ids)
    assert "name 'wall_material' is not defined" in json.dumps(rows[ids[0]]["error"])
    good = rows[ids[1]]
    assert (good["type"], good["state"], good["progress"]) == ("scene", "completed", 1.0)
    assert good["output_path"] == result["output_path"]
    assert good["output_ids"] and set(good["output_ids"]) <= set(result["output_ids"])
    assert "intersects" not in text and "Traceback line" not in text

    for tool in ("report_jobs", "wait_for_job"):
        failed_call, detail, _ = _raw(server, tool, project_id="p1", job_id=ids[1])
        assert not failed_call, detail
        assert "intersects 'room_wall'" in detail, f"{tool} lost the placement warnings"


def test_job_list_says_where_the_detail_is(server: mcp.McpServer, store: ProjectStore) -> None:
    _job(store, 1)

    payload = _call(server, "report_jobs")

    outside_rows = json.dumps({key: value for key, value in payload.items() if key != "jobs"})
    assert "wait_for_job" in outside_rows or "job_id" in outside_rows, outside_rows


def test_include_traceback_returns_tracebacks_on_the_listing(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    for index in range(2):
        _job(
            store, index, state="failed", error_kind="adapter_error", error_message="boom",
            error_traceback=f"Traceback (most recent call last): marker-{index}",
        )

    _, plain, _ = _raw(server, "report_jobs", project_id="p1")
    assert "marker-" not in plain
    failed, text, _ = _raw(server, "report_jobs", project_id="p1", include_traceback=True)
    assert not failed, text
    assert "marker-0" in text and "marker-1" in text


def _code_count(node: Any, code: str) -> int | None:
    """The count a compact row states for a warning code, whatever the field is called."""
    if isinstance(node, dict):
        if type(node.get(code)) is int:
            return node[code]
        if node.get("code") == code and type(node.get("count")) is int:
            return node["count"]
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
    return next((found for child in children if (found := _code_count(child, code)) is not None), None)


def test_listed_job_counts_warnings_per_code_without_messages(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    codes = ["overlap"] * 3 + ["floating"] * 2
    details = [{"code": code, "message": f"secret-detail {n}"} for n, code in enumerate(codes)]
    job_id = _job(store, 1, warnings=[row["message"] for row in details], result={"warning_details": details})

    _, text, _ = _raw(server, "report_jobs", project_id="p1")
    row = _call(server, "report_jobs")["jobs"][0]

    assert "secret-detail" not in text
    assert (_code_count(row, "overlap"), _code_count(row, "floating")) == (3, 2), row
    _, detail, _ = _raw(server, "report_jobs", project_id="p1", job_id=job_id)
    assert "secret-detail 4" in detail


def test_job_list_stays_bounded_when_every_job_failed_with_a_long_error(
    server: mcp.McpServer, store: ProjectStore,
) -> None:
    message = "Blender worker failed: " + "Error: object not found in view layer. " * 100
    for index in range(100):
        _job(store, index, state="failed", error_kind="adapter_error", error_message=message)

    failed, text, _ = _raw(server, "report_jobs", project_id="p1", limit=100)

    assert not failed, text
    assert "Blender worker failed" in text
    assert len(text) < 75_000, len(text)


# -- 5. the material preview --------------------------------------------------


def _png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


_DIFFUSE = (200, 60, 30)  # red, so the lit swatch is told apart from the normal and grey panels
_FLAT = Image.new("RGB", (256, 256), (128, 128, 255))


def _bumpy() -> Image.Image:
    """Tangent-space ridges tilting strongly left and right every 32 pixels."""
    image = Image.new("RGB", (256, 256), (218, 128, 210))
    draw = ImageDraw.Draw(image)
    for left in range(32, 256, 64):
        draw.rectangle([left, 0, left + 31, 255], fill=(38, 128, 210))
    return image


def _domes() -> Image.Image:
    """A grid of rounded studs, so every surface tilt (and so any highlight angle) occurs."""
    image = Image.new("RGB", (256, 256), (128, 128, 255))
    pixels = image.load()
    for x in range(256):
        for y in range(256):
            u, v = (x % 64 - 31.5) / 30, (y % 64 - 31.5) / 30
            if u * u + v * v < 0.95:
                normal = (u, v, (1 - u * u - v * v) ** 0.5)
                pixels[x, y] = tuple(round(127.5 * (axis + 1)) for axis in normal)
    return image


def _sheet(
    server: mcp.McpServer, store: ProjectStore, monkeypatch: pytest.MonkeyPatch, material_id: str,
    normal: Image.Image, roughness: int, *, metallic: int | None = None,
) -> tuple[Image.Image, str]:
    maps = {
        "diffuse": Image.new("RGB", (256, 256), _DIFFUSE), "normal": normal,
        "roughness": Image.new("RGB", (256, 256), (roughness,) * 3),
        "specular": Image.new("RGB", (256, 256), (90, 90, 90)),
    }
    if metallic is not None:
        maps["metallic"] = Image.new("RGB", (256, 256), (metallic,) * 3)
    queued = iter(maps.values())
    with monkeypatch.context() as patch:
        patch.setattr(material_fixtures, "_MAP_ROLES", tuple(maps))
        patch.setattr(material_fixtures, "_png", lambda _color: _png(next(queued)))
        material_fixtures._material_asset(store._root, store, material_id)
    failed, text, content = _raw(
        server, "get_surface_map_preview", project_id="p1", material_asset_id=material_id,
    )
    assert not failed, text
    images = [block for block in content if block.get("type") == "image"]
    assert len(images) == 1, [block.get("type") for block in content]
    picture = Image.open(io.BytesIO(base64.b64decode(images[0]["data"]))).convert("RGB")
    return picture, text


def _count(image: Image.Image, colour: tuple[int, int, int]) -> int:
    return dict((found, count) for count, found in image.getcolors(image.width * image.height)).get(colour, 0)


def _values(image: Image.Image) -> list[Any]:
    width, height = image.size
    pixels = image.load()
    return [pixels[x, y] for y in range(height) for x in range(width)]


def _swatch_change(first: Image.Image, second: Image.Image) -> int:
    """Visibly changed reddish pixels: only the lit swatch can differ and be diffuse-coloured."""
    assert first.size == second.size
    difference = ImageChops.difference(first, second).convert("L")
    return sum(
        1 for delta, *pixels in zip(_values(difference), _values(first), _values(second))
        if delta > 12 and any(r > 40 and r > 1.5 * g and r > 1.5 * b for r, g, b in pixels)
    )


def test_preview_sheet_shows_every_map_present(
    server: mcp.McpServer, store: ProjectStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sheet, text = _sheet(server, store, monkeypatch, "mat-all", _bumpy(), 200, metallic=40)

    for label, colour in {
        "diffuse": _DIFFUSE, "normal right": (218, 128, 210), "normal left": (38, 128, 210),
        "roughness": (200, 200, 200), "metallic": (40, 40, 40),
    }.items():
        assert _count(sheet, colour) > 2_000, f"{label} map is not shown on the sheet"
    for word in ("approximat", "diffuse", "normal", "roughness", "metallic"):
        assert word in text.lower(), word

    without, _ = _sheet(server, store, monkeypatch, "mat-nometal", _bumpy(), 200)
    assert _count(without, (40, 40, 40)) < 2_000


@pytest.mark.parametrize("varied", ["normal", "roughness", "both"])
def test_lit_swatch_responds_to_normal_and_roughness(
    server: mcp.McpServer, store: ProjectStore, monkeypatch: pytest.MonkeyPatch, varied: str,
) -> None:
    # Roughness alone is compared on rounded studs, where a highlight can exist.
    base = _domes() if varied == "roughness" else _FLAT
    matte, _ = _sheet(server, store, monkeypatch, "mat-matte", base, 240)
    other, _ = _sheet(
        server, store, monkeypatch, "mat-other", _domes() if varied == "roughness" else _bumpy(),
        25 if varied in ("roughness", "both") else 240,
    )

    changed = _swatch_change(matte, other)

    assert changed > 500, f"swatch barely responds to {varied}: {changed} pixels changed"


# -- 6. the manifest the AI sees ----------------------------------------------


def _tools(server: mcp.McpServer) -> dict[str, dict[str, Any]]:
    response = server.handle(_rpc("tools/list", request_id=1))
    return {tool["name"]: tool for tool in response["result"]["tools"]}


def test_new_tools_are_read_only_and_report_jobs_takes_job_type(
    server: mcp.McpServer, client: TestClient, auth: dict[str, str],
) -> None:
    listed = {tool["name"]: tool for tool in
              client.get("/tool-manifest", headers=auth).json()["tools"]}
    exposed = _tools(server)
    for name in ("get_episode", "get_script", "get_shot", "get_camera_profile"):
        assert listed[name]["http"]["method"] == "GET", name
        assert listed[name]["asynchronous"] is False
        assert not listed[name].get("requires_stages")
        assert f"pipeline_{name}" in exposed
        assert exposed[f"pipeline_{name}"].get("annotations", {}).get("readOnlyHint", True) is True
    assert "job_type" in exposed["pipeline_report_jobs"]["inputSchema"]["properties"]


def test_reference_subject_and_map_prompts_state_the_300_character_limit(
    server: mcp.McpServer,
) -> None:
    tools = _tools(server)
    reference = json.dumps(tools["pipeline_generate_prop_reference"]).lower()
    assert "300" in reference and "diagram" in reference
    assert "300" in json.dumps(tools["pipeline_generate_surface_maps"])
