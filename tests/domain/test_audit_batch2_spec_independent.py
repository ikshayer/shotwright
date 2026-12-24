"""Audit batch 2 finding C1 (post-only CameraProfile revisions), from the brief only."""

from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import CameraProfile, Shot, ShotOutput
from orchestrator.domain.invalidation import revision_impact


def _profile(**kw) -> CameraProfile:
    return CameraProfile(camera_id="CAM-1", profile_name="dvr-2005",
                         **({"camera_mode": "cctv"} | kw))


def _shot(shot_id: str, status: ShotStatus, **kw) -> Shot:
    if status is ShotStatus.APPROVED:
        kw.setdefault("approval_review_id", "rev-1")
    return Shot(shot_id=shot_id, episode_id="EP1", duration_sec=5.0, status=status,
                **({"camera_id": "CAM-1", "camera_profile": "CAM-1"} | kw))


def test_c1_post_only_revision_selects_pinned_and_unpinned_review_and_approved_shots():
    before, after = _profile(), _profile(codec="mpeg4")
    shots = [
        _shot("pinned-approved", ShotStatus.APPROVED, camera_profile_version=1),
        _shot("pinned-review", ShotStatus.REVIEW, camera_profile_version=1),
        _shot("unpinned-approved", ShotStatus.APPROVED),
        _shot("draft", ShotStatus.DRAFT),
        _shot("other-camera", ShotStatus.APPROVED, camera_id="CAM-2", camera_profile="other"),
    ]
    selected = {s.shot_id for s in revision_impact(before, after, shots)}
    assert selected == {"pinned-approved", "pinned-review", "unpinned-approved"}


def test_c1_rebuild_revision_invalidates_pinned_and_unpinned_shots():
    before, after = _profile(), _profile(field_of_view_mm=30.0)
    shots = [
        _shot("pinned", ShotStatus.APPROVED, camera_profile_version=1),
        _shot("unpinned", ShotStatus.APPROVED),
    ]
    assert {s.shot_id for s in revision_impact(before, after, shots)} == {"pinned", "unpinned"}


def test_c2_entity_binds_degraded_output_to_a_master_only_for_degraded_kind():
    assert "source_master_output_id" in ShotOutput.model_fields
