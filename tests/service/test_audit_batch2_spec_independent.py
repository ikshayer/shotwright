"""Audit batch 2 service findings C2, C3 and C4, from the brief only."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from orchestrator.domain.base import FramingStatus
from orchestrator.domain.entities import (
    Episode,
    Project,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service import approval
from orchestrator.service.approval import approve_episode, approve_framing
from orchestrator.service.compose import degraded_matches_latest_master
from orchestrator.store.json_store import ProjectStore
from tests.service.test_approval_integrity_contract import _framing_fixture, token
from tests.service.test_approval_integrity_contract import store as store  # noqa: F401
from tests.service.test_cut_approval_binding_contract import EP, World, tmp_path, world  # noqa: F401


# --- C2: a DEGRADED output is bound to the MASTER it came from -------------------------


@pytest.fixture
def ledger(tmp_path: Path):
    root = ProjectRoot(tmp_path)
    store = ProjectStore(root)
    store.save(Project(project_id="project-1", title="T", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="episode-1", project_id="project-1", number=1,
                       duration_target_sec=10), expected_version=0)
    store.create(Shot(shot_id="shot-1", episode_id="episode-1", duration_sec=2, camera_profile="dvr-2005"))
    return root, store


def _out(root: ProjectRoot, store: ProjectStore, output_id: str, kind: ShotOutputKind,
         **extra: object) -> ShotOutput:
    payload = output_id.encode()
    relative = f"runs/{output_id}.mp4"
    root.write_bytes(relative, payload)
    fields: dict[str, object] = dict(
        output_id=output_id, episode_id="episode-1", shot_id="shot-1", record_version=1,
        kind=kind, relative_path=relative, content_sha256=hashlib.sha256(payload).hexdigest(),
    )
    if kind is ShotOutputKind.MASTER:
        fields |= {"engine_id": "BLENDER_EEVEE", "engine_build": "b"}
    else:
        fields |= {
            "profile_semver": "1.0.0", "filter_graph_hash": "a" * 64,
            "pinned_binaries": {"ffmpeg": "7"}, "postprofile_spec_sha256": "b" * 64,
        }
    output = ShotOutput(**(fields | extra))
    count = len(store.list_shot_outputs("shot-1", episode_id="episode-1"))
    store.append_shot_output(output, expected_version=count)
    return output


def test_c2_degraded_output_is_current_only_for_its_own_master(ledger) -> None:
    root, store = ledger
    shot = store.load(Shot, "shot-1", episode_id="episode-1")
    _out(root, store, "m1", ShotOutputKind.MASTER)
    d1 = _out(root, store, "d1", ShotOutputKind.DEGRADED, source_master_output_id="m1")
    assert degraded_matches_latest_master(store, shot, d1)[0] is True

    _out(root, store, "m2", ShotOutputKind.MASTER)
    assert degraded_matches_latest_master(store, shot, d1)[0] is False, (
        "a newer master must make the older degraded output non-current"
    )

    d2 = _out(root, store, "d2", ShotOutputKind.DEGRADED, source_master_output_id="m2")
    assert degraded_matches_latest_master(store, shot, d2)[0] is True


def test_c2_master_output_may_not_claim_a_master_binding() -> None:
    with pytest.raises(ValueError):
        ShotOutput(
            output_id="m", episode_id="e", shot_id="s", record_version=1,
            kind=ShotOutputKind.MASTER, relative_path="runs/m.mp4",
            content_sha256="0" * 64, engine_id="BLENDER_EEVEE", engine_build="b",
            source_master_output_id="other",
        )


# --- C3: cut approval and export honour dependency fences ------------------------------


def _fence_every_cut_shot(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = world.store.load(Episode, EP)
    fences = tuple(
        (EP, shot_id, world.store.load(Shot, shot_id, episode_id=EP).version)
        for shot_id in episode.shot_ids
    )
    assert fences
    monkeypatch.setattr(approval, "dependency_fences", lambda _store: fences)
    monkeypatch.setattr(approval, "_fences", lambda _store: fences, raising=False)


def test_c3_approve_episode_refuses_a_cut_with_a_fenced_shot(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.assemble("cut-a", b"cut-a")
    _fence_every_cut_shot(world, monkeypatch)
    with pytest.raises(JobError):
        world.approve("cut-a", "gate-a")
    assert world.episode.approved_cut_output_id is None


def test_c3_approve_episode_still_works_without_fences(world: World) -> None:
    world.assemble("cut-a", b"cut-a")
    assert world.approve("cut-a", "gate-a").approved_cut_output_id == "cut-a"


def test_c3_export_refuses_a_fenced_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from orchestrator.adapters.export import package
    from tests.adapters.export.test_portable_package import _EPISODE, _setup

    fixture = _setup(tmp_path, b"registered local cut fixture")
    episode = fixture.store.load(Episode, _EPISODE)
    fences = tuple(
        (_EPISODE, sid, fixture.store.load(Shot, sid, episode_id=_EPISODE).version)
        for sid in episode.shot_ids
    )
    assert fences
    monkeypatch.setattr(package, "dependency_fences", lambda _store: fences)
    response = fixture.export()
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "failed", response.text
    assert response.json()["error_kind"] == JobErrorKind.INVALID_MANIFEST.value, response.text
    assert not list(fixture.root.path.glob("exports/*/export.json"))
    assert "invalidation" in response.text, response.text


# --- C4: pending adjudication ----------------------------------------------------------


@pytest.mark.xfail(
    reason="pending adjudication: brief C4 wants review validation on the idempotent path; "
           "existing test_r5_idempotent_return_for_already_approved_framing_needs_no_review "
           "specifies the opposite",
    strict=True,
)
def test_c4_already_approved_framing_still_validates_the_review(store: ProjectStore) -> None:  # noqa: F811
    _framing_fixture(store)
    from tests.service.test_approval_integrity_contract import _approve_framing, scoped

    store.save(scoped("f1", kind="framing"), expected_version=0)
    _approve_framing(store, "f1")
    assert store.load(Shot, "s1", episode_id="ep1").framing_status is FramingStatus.APPROVED
    with pytest.raises(JobError):
        approve_framing(store, "s1", episode_id="ep1", review_id="not-a-review",
                        expected_version=token(store, "s1"))


_ = (approve_episode,)
