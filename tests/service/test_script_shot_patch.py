"""Contract tests for partial Script/Shot revision patching and slim entry validation."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.domain.anomaly import (
    AnomalyTiming,
    DoorOrObjectMovement,
    LightFlicker,
    StaticSilhouette,
)
from orchestrator.domain.base import FramingStatus, ShotStatus
from orchestrator.domain.entities import (
    Beat,
    BeatSceneDirection,
    CameraOverlayModel,
    CameraProfile,
    Episode,
    Location,
    Project,
    Review,
    Script,
    Shot,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.service.dependencies import (
    PatchRequestError,
    ScriptRevisionResult,
    create_camera_profile,
    create_project,
    propose_shots,
    revise_script,
    revise_script_fields,
    revise_shot_fields,
)
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict
from tests.location_support import make_location

_TOKEN = "patch-test-token"
_HEADERS = {"X-Loopback-Token": _TOKEN}
_LOOPBACK = "http://127.0.0.1:8765"

_SCRIPT_SERVER_OWNED = (
    "script_id",
    "episode_id",
    "version",
    "supersedes",
    "schema_version",
    "approval_review_id",
)
_SHOT_SERVER_OWNED = (
    "shot_id",
    "episode_id",
    "version",
    "supersedes",
    "schema_version",
    "status",
    "approval_review_id",
)


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _make_store(tmp_path: Path, name: str = "p1") -> tuple[ProjectRoot, ProjectStore]:
    project_dir = tmp_path / name
    project_dir.mkdir(parents=True, exist_ok=True)
    root = ProjectRoot(project_dir)
    store = ProjectStore(root)
    create_project(store, Project(project_id=name, title="Script/Shot Patch Test", output_profile="dvr-2005"))
    store.save(
        Episode(episode_id="ep1", project_id=name, number=1, duration_target_sec=30.0),
        expected_version=0,
    )
    return root, store


def _approve_shot(store: ProjectStore, shot_id: str, *, dependencies: list[str] | None = None) -> Shot:
    shot = Shot(
        shot_id=shot_id,
        episode_id="ep1",
        duration_sec=5.0,
        dependencies=dependencies or [], camera_profile="dvr-2005",
    )
    store.create(shot)
    for target_status in (
        ShotStatus.PLANNED,
        ShotStatus.BLOCKING,
        ShotStatus.BUILDING,
        ShotStatus.REVIEW,
    ):
        loaded, token = store.load_with_version(Shot, shot_id, episode_id="ep1")
        updates: dict[str, Any] = {"status": target_status}
        if target_status is ShotStatus.BUILDING:
            updates["framing_status"] = FramingStatus.APPROVED
        store.update(loaded.model_copy(update=updates), expected_version=token)

    review = Review(
        review_id=f"rev-{shot_id}",
        target_kind="shot",
        target_id=shot_id,
        target_version=1,
        episode_id="ep1",
        actor="creator",
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        approval_state=ShotStatus.APPROVED,
    )
    store.save(review, expected_version=0)
    loaded, token = store.load_with_version(Shot, shot_id, episode_id="ep1")
    approved = loaded.model_copy(
        update={"status": ShotStatus.APPROVED, "approval_review_id": review.review_id}
    )
    store.update(approved, expected_version=token)
    return approved


def _approve_episode_cut(store: ProjectStore) -> None:
    store.save(
        Review(
            review_id="cut-rev-1",
            target_kind="episode_cut",
            target_id="ep1",
            target_version=1,
            episode_id="ep1",
            actor="creator",
            created_at=datetime(2026, 12, 1, tzinfo=UTC),
            approval_state=ShotStatus.APPROVED,
        ),
        expected_version=0,
    )
    ep, token = store.load_with_version(Episode, "ep1")
    store.save(
        ep.model_copy(
            update={
                "approved_cut_version": 1,
                "approved_cut_output_id": "cut-1",
                "approval_review_id": "cut-rev-1",
            }
        ),
        expected_version=token,
    )


def _seed_script(
    store: ProjectStore, *, approval_review_id: str | None = None
) -> tuple[Script, int]:
    script = Script(
        script_id="sc1",
        episode_id="ep1",
        logline="Original logline",
        beats=[
            Beat(beat_id="b1", target_sec=2.0, subtlety=2, narration_text="Line 1"),
            Beat(beat_id="b2", target_sec=3.0, subtlety=3, narration_text="Line 2"),
        ],
        beat_to_shot={"b1": "s1", "b2": "s2"},
    )
    store.create(script)
    if approval_review_id is not None:
        loaded, tok = store.load_with_version(Script, "sc1", episode_id="ep1")
        store.update(
            loaded.model_copy(update={"approval_review_id": approval_review_id}),
            expected_version=tok,
        )
    return store.load_with_version(Script, "sc1", episode_id="ep1")


def _make_client(tmp_path: Path, project_id: str = "p1") -> tuple[ProjectStore, TestClient, Any]:
    from orchestrator.api.app import create_app

    root, store = _make_store(tmp_path, name=project_id)
    settings = Settings(project_root=tmp_path)
    settings.binaries.comfyui_root = tmp_path / "no-comfyui-in-tests"
    app = create_app(settings=settings, token=_TOKEN)
    return store, TestClient(app, base_url=_LOOPBACK, raise_server_exceptions=False), app


# ---------------------------------------------------------------------------
# Service: revise_script_fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "full_updates", "expected_stale"),
    [
        (
            {"logline": "Revised logline"},
            {"logline": "Revised logline"},
            (),
        ),
        (
            {"beat_to_shot": {"b1": "s1-alt", "b2": "s2"}},
            {"beat_to_shot": {"b1": "s1-alt", "b2": "s2"}},
            ("s1",),
        ),
        (
            {
                "beats": [
                    Beat(
                        beat_id="b1",
                        target_sec=5.0,
                        subtlety=2,
                        narration_text="Line 1",
                    ).model_dump(mode="json"),
                    Beat(
                        beat_id="b2",
                        target_sec=3.0,
                        subtlety=3,
                        narration_text="Line 2",
                    ).model_dump(mode="json"),
                ]
            },
            {
                "beats": [
                    Beat(beat_id="b1", target_sec=5.0, subtlety=2, narration_text="Line 1"),
                    Beat(beat_id="b2", target_sec=3.0, subtlety=3, narration_text="Line 2"),
                ]
            },
            ("s1",),
        ),
    ],
)
def test_revise_script_fields_matches_full_successor_and_invalidation(
    tmp_path: Path,
    changes: dict[str, Any],
    full_updates: dict[str, Any],
    expected_stale: tuple[str, ...],
) -> None:
    _r_full, store_full = _make_store(tmp_path / "full")
    _r_patch, store_patch = _make_store(tmp_path / "patch")

    for store in (store_full, store_patch):
        _approve_shot(store, "s1", dependencies=["b1"])
        _approve_shot(store, "s2", dependencies=["b2"])
        _approve_episode_cut(store)
        _seed_script(store, approval_review_id="rev-sc1")

    head_full, tok_full = store_full.load_with_version(Script, "sc1", episode_id="ep1")
    successor = head_full.model_copy(
        update={**head_full.next_version(), "approval_review_id": None, **full_updates}
    )
    full_res = revise_script(store_full, successor, expected_version=tok_full)

    _, tok_patch = store_patch.load_with_version(Script, "sc1", episode_id="ep1")
    patch_res = revise_script_fields(
        store_patch,
        "ep1",
        "sc1",
        changes=changes,
        expected_version=tok_patch,
        ffmpeg_exe="ffmpeg",
    )

    assert isinstance(patch_res, ScriptRevisionResult)
    assert isinstance(patch_res, tuple)
    assert tuple(patch_res) == tuple(full_res)
    assert set(patch_res) == set(expected_stale)

    saved_full = store_full.load(Script, "sc1", episode_id="ep1")
    saved_patch = store_patch.load(Script, "sc1", episode_id="ep1")
    assert patch_res.script == saved_patch
    assert saved_patch.model_dump() == saved_full.model_dump()
    assert saved_patch.version == 2
    assert saved_patch.supersedes == 1
    assert saved_patch.approval_review_id is None

    for sid in ("s1", "s2"):
        assert (
            store_patch.load(Shot, sid, episode_id="ep1").status
            is store_full.load(Shot, sid, episode_id="ep1").status
        )
    ep_patch = store_patch.load(Episode, "ep1")
    ep_full = store_full.load(Episode, "ep1")
    assert ep_patch.approved_cut_version == ep_full.approved_cut_version
    assert ep_patch.approved_cut_output_id == ep_full.approved_cut_output_id
    assert ep_patch.approval_review_id == ep_full.approval_review_id


def test_revise_script_fields_empty_object_replaces_dict_and_arrays_replace(
    tmp_path: Path,
) -> None:
    _, store = _make_store(tmp_path)
    _approve_shot(store, "s1", dependencies=["b1"])
    _approve_shot(store, "s2", dependencies=["b2"])
    _seed_script(store)

    # Removing one beat_to_shot entry in a single revision replaces the mapping whole.
    res_remove = revise_script_fields(
        store,
        "ep1",
        "sc1",
        changes={"beat_to_shot": {"b1": "s1"}},
        expected_version=1,
    )
    assert res_remove.script.beat_to_shot == {"b1": "s1"}
    assert list(res_remove) == ["s2"]
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.APPROVED
    assert store.load(Shot, "s2", episode_id="ep1").status is ShotStatus.STALE

    res1 = revise_script_fields(
        store,
        "ep1",
        "sc1",
        changes={"beat_to_shot": {}},
        expected_version=2,
    )
    assert res1.script.beat_to_shot == {}
    assert len(res1.script.beats) == 2

    res2 = revise_script_fields(
        store,
        "ep1",
        "sc1",
        changes={
            "beats": [
                Beat(beat_id="b1", target_sec=2.0, subtlety=2).model_dump(mode="json"),
            ]
        },
        expected_version=3,
    )
    assert [b.beat_id for b in res2.script.beats] == ["b1"]


@pytest.mark.parametrize("field_name", _SCRIPT_SERVER_OWNED)
def test_revise_script_fields_refuses_server_owned_fields(
    tmp_path: Path, field_name: str
) -> None:
    root, store = _make_store(tmp_path)
    _seed_script(store)
    before = _tree_snapshot(root.path)

    bad_value: Any = None if field_name == "approval_review_id" else (
        "other" if field_name in {"script_id", "episode_id"} else 2
    )
    with pytest.raises(PatchRequestError, match=field_name):
        revise_script_fields(
            store,
            "ep1",
            "sc1",
            changes={field_name: bad_value},
            expected_version=1,
        )

    assert _tree_snapshot(root.path) == before
    assert store.versions(Script, "sc1", episode_id="ep1") == [1]


def test_revise_script_fields_refuses_empty_changes_stale_version_and_missing(
    tmp_path: Path,
) -> None:
    root, store = _make_store(tmp_path)
    with pytest.raises(RecordNotFound):
        revise_script_fields(store, "ep1", "sc1", changes={"logline": "x"}, expected_version=1)

    _seed_script(store)
    before = _tree_snapshot(root.path)

    with pytest.raises(RecordNotFound):
        revise_script_fields(store, "ep1", "missing-script", changes={"logline": "x"}, expected_version=1)
    assert _tree_snapshot(root.path) == before

    with pytest.raises(PatchRequestError):
        revise_script_fields(store, "ep1", "sc1", changes={}, expected_version=1)
    assert _tree_snapshot(root.path) == before

    with pytest.raises(VersionConflict):
        revise_script_fields(store, "ep1", "sc1", changes={"logline": "x"}, expected_version=99)
    assert _tree_snapshot(root.path) == before


def test_revise_script_with_two_scripts_revises_only_named_script(tmp_path: Path) -> None:
    store, client, app = _make_client(tmp_path)
    try:
        _seed_script(store)
        store.create(Script(script_id="sc2", episode_id="ep1", logline="Second script"))

        res = revise_script_fields(
            store,
            "ep1",
            "sc2",
            changes={"logline": "Second revised"},
            expected_version=1,
        )
        assert res.script.script_id == "sc2"
        assert res.script.version == 2
        assert res.script.logline == "Second revised"
        sc1 = store.load(Script, "sc1", episode_id="ep1")
        assert sc1.version == 1
        assert sc1.logline == "Original logline"

        http_ok = client.post(
            "/projects/p1/episodes/ep1/scripts/sc1/revise",
            headers=_HEADERS,
            json={"changes": {"logline": "First HTTP revised"}, "expected_version": 1},
        )
        assert http_ok.status_code == 200, http_ok.text
        assert http_ok.json()["script"]["script_id"] == "sc1"
        assert store.load(Script, "sc1", episode_id="ep1").logline == "First HTTP revised"
        assert store.load(Script, "sc2", episode_id="ep1").logline == "Second revised"

        http_missing = client.post(
            "/projects/p1/episodes/ep1/scripts/no-such-script/revise",
            headers=_HEADERS,
            json={"changes": {"logline": "nope"}, "expected_version": 1},
        )
        assert http_missing.status_code == 404, http_missing.text
    finally:
        app.state.context.job_runner.close()


# ---------------------------------------------------------------------------
# Service: revise_shot_fields
# ---------------------------------------------------------------------------


def test_revise_shot_fields_merges_and_resets_version_status_and_approval(
    tmp_path: Path,
) -> None:
    _, store = _make_store(tmp_path)
    shot = Shot(
        shot_id="s1",
        episode_id="ep1",
        duration_sec=5.0,
        event_sec=1.0,
        narrative_beat="Before",
        dependencies=["b1", "b2"],
        anomaly=LightFlicker(
            kind="light_flicker",
            light_name="Panel0",
            flicker_fraction=0.5,
            frequency_hz=8.0,
            timing=AnomalyTiming(duration_sec=0.1),
        ), camera_profile="dvr-2005",
    )
    store.create(shot)
    for target_status in (
        ShotStatus.PLANNED,
        ShotStatus.BLOCKING,
        ShotStatus.BUILDING,
        ShotStatus.REVIEW,
    ):
        loaded, tok = store.load_with_version(Shot, "s1", episode_id="ep1")
        updates: dict[str, Any] = {"status": target_status}
        if target_status is ShotStatus.BUILDING:
            updates["framing_status"] = FramingStatus.APPROVED
        store.update(loaded.model_copy(update=updates), expected_version=tok)
    store.save(
        Review(
            review_id="rev-s1",
            target_kind="shot",
            target_id="s1",
            target_version=1,
            episode_id="ep1",
            actor="creator",
            created_at=datetime(2026, 12, 1, tzinfo=UTC),
            approval_state=ShotStatus.APPROVED,
        ),
        expected_version=0,
    )
    loaded, tok = store.load_with_version(Shot, "s1", episode_id="ep1")
    store.update(
        loaded.model_copy(update={"status": ShotStatus.APPROVED, "approval_review_id": "rev-s1"}),
        expected_version=tok,
    )
    _approve_episode_cut(store)
    _, tok = store.load_with_version(Shot, "s1", episode_id="ep1")

    revised = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={
            "narrative_beat": "After",
            "dependencies": ["b2"],
            "anomaly": {"flicker_fraction": 0.9, "timing": {"duration_sec": 0.2}},
        },
        expected_version=tok,
        ffmpeg_exe="ffmpeg",
    )

    assert revised.version == 2
    assert revised.supersedes == 1
    assert revised.status is ShotStatus.DRAFT
    assert revised.approval_review_id is None
    assert revised.narrative_beat == "After"
    assert revised.dependencies == ["b2"]
    assert isinstance(revised.anomaly, LightFlicker)
    assert revised.anomaly.light_name == "Panel0"
    assert revised.anomaly.frequency_hz == 8.0
    assert revised.anomaly.flicker_fraction == 0.9
    assert revised.anomaly.timing.duration_sec == 0.2

    ep = store.load(Episode, "ep1")
    assert ep.approved_cut_version is None
    assert ep.approved_cut_output_id is None
    assert ep.approval_review_id is None

    _, tok2 = store.load_with_version(Shot, "s1", episode_id="ep1")
    cleared = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={"anomaly": None, "figure_params": {}},
        expected_version=tok2,
    )
    assert cleared.version == 3
    assert cleared.supersedes == 2
    assert cleared.anomaly is None
    assert cleared.figure_params == {}

    _, tok3 = store.load_with_version(Shot, "s1", episode_id="ep1")
    with_params = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={"figure_params": {"scale": 1.2, "pose": "idle"}},
        expected_version=tok3,
    )
    assert with_params.figure_params == {"scale": 1.2, "pose": "idle"}

    # Mapping fields replace whole: sending {"pose": "standing"} drops "scale".
    _, tok4 = store.load_with_version(Shot, "s1", episode_id="ep1")
    replaced_params = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={"figure_params": {"pose": "standing"}},
        expected_version=tok4,
    )
    assert replaced_params.figure_params == {"pose": "standing"}

    _, tok5 = store.load_with_version(Shot, "s1", episode_id="ep1")
    cleared_params = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={"figure_params": {}},
        expected_version=tok5,
    )
    assert cleared_params.figure_params == {}


def test_revise_shot_fields_switches_anomaly_kind_in_one_revision_and_merges_same_kind(
    tmp_path: Path,
) -> None:
    from pydantic import ValidationError

    _, store = _make_store(tmp_path)
    store.create(
        Shot(
            shot_id="s1",
            episode_id="ep1",
            duration_sec=5.0,
            event_sec=1.0,
            anomaly=LightFlicker(
                kind="light_flicker",
                light_name="Panel0",
                flicker_fraction=0.5,
                frequency_hz=8.0,
                timing=AnomalyTiming(duration_sec=0.1),
            ), camera_profile="dvr-2005",
        )
    )

    # Same-kind explicit discriminator merges recursively (preserving light_name & frequency_hz).
    same_kind = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={
            "anomaly": {
                "kind": "light_flicker",
                "flicker_fraction": 0.75,
                "timing": {"duration_sec": 0.3},
            }
        },
        expected_version=1,
    )
    assert isinstance(same_kind.anomaly, LightFlicker)
    assert same_kind.anomaly.light_name == "Panel0"
    assert same_kind.anomaly.frequency_hz == 8.0
    assert same_kind.anomaly.flicker_fraction == 0.75
    assert same_kind.anomaly.timing.duration_sec == 0.3

    # Switching kind in one revision replaces the head anomaly whole without leftover keys.
    switched = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={
            "anomaly": {
                "kind": "static_silhouette",
                "height_m": 1.8,
                "width_m": 0.5,
                "depth_m": 0.3,
                "minimum_distance_m": 2.0,
                "maximum_on_frame_height_px": 180,
                "position": [0.0, 3.0, 0.0],
            }
        },
        expected_version=2,
    )
    assert isinstance(switched.anomaly, StaticSilhouette)
    assert switched.anomaly.position == (0.0, 3.0, 0.0)
    assert switched.anomaly.timing.duration_sec == 1.0

    # Switching again to another variant replaces cleanly.
    switched2 = revise_shot_fields(
        store,
        "ep1",
        "s1",
        changes={
            "anomaly": {
                "kind": "door_or_object_movement",
                "target_object": "DoorA",
                "path": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            }
        },
        expected_version=3,
    )
    assert isinstance(switched2.anomaly, DoorOrObjectMovement)
    assert switched2.anomaly.target_object == "DoorA"

    # Unknown discriminator replaces and fails validation cleanly.
    with pytest.raises(ValidationError):
        revise_shot_fields(
            store,
            "ep1",
            "s1",
            changes={"anomaly": {"kind": "nonexistent_kind"}},
            expected_version=4,
        )


@pytest.mark.parametrize("field_name", _SHOT_SERVER_OWNED)
def test_revise_shot_fields_refuses_server_owned_fields(
    tmp_path: Path, field_name: str
) -> None:
    root, store = _make_store(tmp_path)
    store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=5.0, camera_profile="dvr-2005"))
    before = _tree_snapshot(root.path)

    bad_value: Any = (
        None
        if field_name == "approval_review_id"
        else ("draft" if field_name == "status" else ("other" if field_name in {"shot_id", "episode_id"} else 2))
    )
    with pytest.raises(PatchRequestError, match=field_name):
        revise_shot_fields(
            store,
            "ep1",
            "s1",
            changes={field_name: bad_value},
            expected_version=1,
        )

    assert _tree_snapshot(root.path) == before
    assert store.versions(Shot, "s1", episode_id="ep1") == [1]


def test_revise_shot_fields_refuses_empty_changes_stale_version_and_missing(
    tmp_path: Path,
) -> None:
    root, store = _make_store(tmp_path)
    with pytest.raises(RecordNotFound):
        revise_shot_fields(store, "ep1", "s1", changes={"narrative_beat": "x"}, expected_version=1)

    store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=5.0, camera_profile="dvr-2005"))
    before = _tree_snapshot(root.path)

    with pytest.raises(PatchRequestError):
        revise_shot_fields(store, "ep1", "s1", changes={}, expected_version=1)
    assert _tree_snapshot(root.path) == before

    with pytest.raises(VersionConflict):
        revise_shot_fields(store, "ep1", "s1", changes={"narrative_beat": "x"}, expected_version=99)
    assert _tree_snapshot(root.path) == before


def test_revise_shot_repointing_camera_profile_requires_null_camera_profile_version(
    tmp_path: Path,
) -> None:
    store, client, app = _make_client(tmp_path)
    try:
        create_camera_profile(store, CameraProfile(camera_id="cam-a", profile_name="Cam A", camera_mode="cctv"))
        create_camera_profile(store, CameraProfile(camera_id="cam-b", profile_name="Cam B", camera_mode="cctv"))
        store.create(
            Shot(
                shot_id="s1",
                episode_id="ep1",
                duration_sec=5.0,
                camera_profile="cam-a",
                camera_profile_version=1,
            )
        )

        # Unrelated patch preserves camera_profile_version.
        kept = revise_shot_fields(
            store,
            "ep1",
            "s1",
            changes={"narrative_beat": "unchanged camera"},
            expected_version=1,
        )
        assert kept.camera_profile == "cam-a"
        assert kept.camera_profile_version == 1

        snapshot = _tree_snapshot(store._root.path)

        # Repointing camera_profile without camera_profile_version: null is refused (service & HTTP).
        with pytest.raises(JobError) as caught:
            revise_shot_fields(
                store,
                "ep1",
                "s1",
                changes={"camera_profile": "cam-b"},
                expected_version=2,
            )
        assert caught.value.kind is JobErrorKind.INVALID_MANIFEST
        assert "camera_profile_version" in str(caught.value)
        assert _tree_snapshot(store._root.path) == snapshot

        http_bad = client.post(
            "/projects/p1/episodes/ep1/shots/s1/revise",
            headers=_HEADERS,
            json={"changes": {"camera_profile": "cam-b"}, "expected_version": 2},
        )
        assert http_bad.status_code == 422, http_bad.text
        assert "camera_profile_version" in http_bad.text
        assert _tree_snapshot(store._root.path) == snapshot

        # Including "camera_profile_version": null succeeds.
        http_ok = client.post(
            "/projects/p1/episodes/ep1/shots/s1/revise",
            headers=_HEADERS,
            json={
                "changes": {"camera_profile": "cam-b", "camera_profile_version": None},
                "expected_version": 2,
            },
        )
        assert http_ok.status_code == 200, http_ok.text
        reloaded = store.load(Shot, "s1", episode_id="ep1")
        assert reloaded.version == 3
        assert reloaded.camera_profile == "cam-b"
        assert reloaded.camera_profile_version is None
    finally:
        app.state.context.job_runner.close()


def test_revise_shot_repointing_camera_profile_runs_cut_wide_overlay_preflight(
    tmp_path: Path,
) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("real ffmpeg is required for cut-wide overlay preflight")

    store, client, app = _make_client(tmp_path)
    try:
        create_camera_profile(
            store,
            CameraProfile(
                camera_id="cam-640",
                profile_name="cam-640",
                fps=12.0,
                storage_resolution=(640, 480),
                display_aspect_ratio="4:3", camera_mode="cctv",
            ),
        )
        create_camera_profile(
            store,
            CameraProfile(
                camera_id="cam-320",
                profile_name="cam-320",
                fps=12.0,
                storage_resolution=(320, 240),
                display_aspect_ratio="4:3", camera_mode="cctv",
            ),
        )
        create_camera_profile(
            store,
            CameraProfile(
                camera_id="cam-overlay",
                profile_name="cam-overlay",
                fps=12.0,
                storage_resolution=(640, 480),
                display_aspect_ratio="4:3",
                overlay_model=CameraOverlayModel(
                    camera_id_text="CAM B",
                    clock_epoch=1131984000,
                    clock_format="%H:%M:%S",
                    fontsize=10,
                    x=285,
                    y=8,
                    placement="on_playback",
                ), camera_mode="cctv",
            ),
        )
        propose_shots(
            store,
            [
                Shot(shot_id="shot1", episode_id="ep1", camera_profile="cam-640", duration_sec=4.0),
                Shot(shot_id="shot2", episode_id="ep1", camera_profile="cam-overlay", duration_sec=4.0),
            ],
        )
        store.create(
            Script(
                script_id="sc1",
                episode_id="ep1",
                logline="Cut order",
                beats=[
                    Beat(
                        beat_id="b1",
                        target_sec=4.0,
                        subtlety=1,
                        scene_direction=BeatSceneDirection(
                            location_id="room1", camera_profile="cam-640"
                        ),
                    ),
                    Beat(
                        beat_id="b2",
                        target_sec=4.0,
                        subtlety=2,
                        scene_direction=BeatSceneDirection(
                            location_id="room1", camera_profile="cam-overlay"
                        ),
                    ),
                ],
                beat_to_shot={"b1": "shot1", "b2": "shot2"},
                scenes=[make_location(location_id="room1")],
            )
        )

        snapshot = _tree_snapshot(store._root.path)

        with pytest.raises(JobError) as caught:
            revise_shot_fields(
                store,
                "ep1",
                "shot1",
                changes={"camera_profile": "cam-320"},
                expected_version=1,
            )
        assert caught.value.kind is JobErrorKind.INVALID_MANIFEST
        assert _tree_snapshot(store._root.path) == snapshot

        http_resp = client.post(
            "/projects/p1/episodes/ep1/shots/shot1/revise",
            headers=_HEADERS,
            json={"changes": {"camera_profile": "cam-320"}, "expected_version": 1},
        )
        assert http_resp.status_code == 422, http_resp.text
        assert _tree_snapshot(store._root.path) == snapshot
        assert store.versions(Shot, "shot1", episode_id="ep1") == [1]
        assert store.load(Shot, "shot1", episode_id="ep1").camera_profile == "cam-640"
    finally:
        app.state.context.job_runner.close()


# ---------------------------------------------------------------------------
# HTTP envelope / validation contracts
# ---------------------------------------------------------------------------


def test_http_revise_script_envelope_and_errors(tmp_path: Path) -> None:
    store, client, app = _make_client(tmp_path)
    try:
        _, tok = _seed_script(store, approval_review_id="rev-sc1")
        url = "/projects/p1/episodes/ep1/scripts/sc1/revise"
        snapshot = _tree_snapshot(store._root.path)

        for bad_body in (
            {"changes": {}, "expected_version": tok},
            {"changes": {"logline": "x"}, "expected_version": 0},
            {"changes": {"logline": "x"}, "expected_version": tok, "extra": 1},
            {"changes": {"logline": "x"}, "expected_version": tok, "script": {}},
            {"expected_version": tok},
            {"changes": {"logline": "x"}},
        ):
            resp = client.post(url, headers=_HEADERS, json=bad_body)
            assert resp.status_code == 422, (bad_body, resp.text)
            assert _tree_snapshot(store._root.path) == snapshot

        for field_name in _SCRIPT_SERVER_OWNED:
            bad_val: Any = None if field_name == "approval_review_id" else (
                "other" if field_name in {"script_id", "episode_id"} else 2
            )
            resp = client.post(
                url,
                headers=_HEADERS,
                json={"changes": {field_name: bad_val}, "expected_version": tok},
            )
            assert resp.status_code == 422, (field_name, resp.text)
            assert field_name in resp.text, (field_name, resp.text)
            assert _tree_snapshot(store._root.path) == snapshot

        stale = client.post(
            url,
            headers=_HEADERS,
            json={"changes": {"logline": "x"}, "expected_version": 9},
        )
        assert stale.status_code == 409, stale.text
        assert _tree_snapshot(store._root.path) == snapshot

        ok = client.post(
            url,
            headers=_HEADERS,
            json={"changes": {"logline": "HTTP revised"}, "expected_version": tok},
        )
        assert ok.status_code == 200, ok.text
        ok_body = ok.json()
        assert ok_body["invalidated"] == []
        saved = store.load(Script, "sc1", episode_id="ep1")
        assert ok_body["script"] == {**saved.model_dump(mode="json"), "expected_version": tok + 1}
        assert saved.version == 2
        assert saved.supersedes == 1
        assert saved.logline == "HTTP revised"
        assert saved.approval_review_id is None
    finally:
        app.state.context.job_runner.close()


def test_http_revise_shot_envelope_and_errors(tmp_path: Path) -> None:
    store, client, app = _make_client(tmp_path)
    try:
        _approve_shot(store, "s1")
        _, tok = store.load_with_version(Shot, "s1", episode_id="ep1")
        url = "/projects/p1/episodes/ep1/shots/s1/revise"
        snapshot = _tree_snapshot(store._root.path)

        for bad_body in (
            {"changes": {}, "expected_version": tok},
            {"changes": {"narrative_beat": "x"}, "expected_version": 0},
            {"changes": {"narrative_beat": "x"}, "expected_version": tok, "extra": 1},
            {"changes": {"narrative_beat": "x"}, "expected_version": tok, "shot": {}},
            {"expected_version": tok},
            {"changes": {"narrative_beat": "x"}},
        ):
            resp = client.post(url, headers=_HEADERS, json=bad_body)
            assert resp.status_code == 422, (bad_body, resp.text)
            assert _tree_snapshot(store._root.path) == snapshot

        for field_name in _SHOT_SERVER_OWNED:
            bad_val: Any = (
                None
                if field_name == "approval_review_id"
                else ("draft" if field_name == "status" else ("other" if field_name in {"shot_id", "episode_id"} else 2))
            )
            resp = client.post(
                url,
                headers=_HEADERS,
                json={"changes": {field_name: bad_val}, "expected_version": tok},
            )
            assert resp.status_code == 422, (field_name, resp.text)
            assert field_name in resp.text, (field_name, resp.text)
            assert _tree_snapshot(store._root.path) == snapshot

        stale = client.post(
            url,
            headers=_HEADERS,
            json={"changes": {"narrative_beat": "x"}, "expected_version": 99},
        )
        assert stale.status_code == 409, stale.text
        assert _tree_snapshot(store._root.path) == snapshot

        ok = client.post(
            url,
            headers=_HEADERS,
            json={"changes": {"narrative_beat": "HTTP revised"}, "expected_version": tok},
        )
        assert ok.status_code == 200, ok.text
        saved = store.load(Shot, "s1", episode_id="ep1")
        assert ok.json() == {**saved.model_dump(mode="json"), "expected_version": tok + 1}
        assert saved.version == 2
        assert saved.supersedes == 1
        assert saved.status is ShotStatus.DRAFT
        assert saved.approval_review_id is None
        assert saved.narrative_beat == "HTTP revised"
    finally:
        app.state.context.job_runner.close()


def test_http_draft_script_validation_and_extra_forbid(tmp_path: Path) -> None:
    store, client, app = _make_client(tmp_path)
    try:
        url = "/projects/p1/episodes/ep1/scripts/draft"
        valid_script = {
            "script_id": "sc1",
            "episode_id": "ep1",
            "logline": "A quiet room.",
            "beats": [{"beat_id": "b1", "target_sec": 3.0, "subtlety": 2}],
        }

        extra = client.post(
            url,
            headers=_HEADERS,
            json={"script": valid_script, "unexpected": True},
        )
        assert extra.status_code == 422, extra.text

        bad_target = client.post(
            url,
            headers=_HEADERS,
            json={
                "script": {
                    **valid_script,
                    "beats": [{"beat_id": "b1", "target_sec": 0, "subtlety": 2}],
                }
            },
        )
        assert bad_target.status_code == 422, bad_target.text
        assert "script.beats.0.target_sec" in bad_target.json().get("message", ""), bad_target.text

        dup_beats = client.post(
            url,
            headers=_HEADERS,
            json={
                "script": {
                    **valid_script,
                    "beats": [
                        {"beat_id": "b1", "target_sec": 2.0, "subtlety": 2},
                        {"beat_id": "b1", "target_sec": 3.0, "subtlety": 2},
                    ],
                }
            },
        )
        assert dup_beats.status_code == 422, dup_beats.text
        assert "beat_id must be unique within a Script" in dup_beats.json().get("message", ""), dup_beats.text
        assert store.ids(Script, episode_id="ep1") == []
    finally:
        app.state.context.job_runner.close()


def test_http_propose_shots_validation_and_extra_forbid(tmp_path: Path) -> None:
    store, client, app = _make_client(tmp_path)
    try:
        url = "/projects/p1/episodes/ep1/shots/propose"
        valid_shot = {"shot_id": "s1", "episode_id": "ep1", "duration_sec": 5.0, "camera_profile": "dvr-2005"}

        empty = client.post(url, headers=_HEADERS, json={"shots": []})
        assert empty.status_code == 422, empty.text

        extra = client.post(
            url,
            headers=_HEADERS,
            json={"shots": [valid_shot], "unexpected": True},
        )
        assert extra.status_code == 422, extra.text

        bad_duration = client.post(
            url,
            headers=_HEADERS,
            json={"shots": [{**valid_shot, "duration_sec": 0}]},
        )
        assert bad_duration.status_code == 422, bad_duration.text
        assert "shots.0.duration_sec" in bad_duration.json().get("message", ""), bad_duration.text

        bad_event = client.post(
            url,
            headers=_HEADERS,
            json={"shots": [{**valid_shot, "event_sec": 9.0}]},
        )
        assert bad_event.status_code == 422, bad_event.text
        msg = bad_event.json().get("message", "")
        assert "falls outside duration_sec" in msg or "shots.0.event_sec" in msg, bad_event.text
        assert store.ids(Shot, episode_id="ep1") == []

        bad_second = client.post(
            url,
            headers=_HEADERS,
            json={
                "shots": [
                    valid_shot,
                    {"shot_id": "s2", "episode_id": "ep1", "duration_sec": 5.0, "status": "approved"},
                ]
            },
        )
        assert bad_second.status_code == 422, bad_second.text
        assert store.ids(Shot, episode_id="ep1") == []
    finally:
        app.state.context.job_runner.close()
