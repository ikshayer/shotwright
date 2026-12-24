"""10.1 entity invariants."""

from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from orchestrator.domain.base import (
    InputKind,
    Invalidation,
    ReferenceRole,
    ShotStatus,
)
from orchestrator.domain.entities import (
    Attestation,
    Beat,
    CameraProfile,
    Episode,
    PostProfile,
    PostProfileEncode,
    Reference,
    Review,
    Script,
    Shot,
    ShotOutput,
    ShotOutputKind,
    Timeline,
    TimelineEntry,
)
from orchestrator.domain.invalidation import field_invalidation

NOW = datetime(2026, 11, 4, 12, 0, 0, tzinfo=UTC)


def make_shot(**kw) -> Shot:
    return Shot(shot_id="S1", episode_id="EP1", duration_sec=10.0,
                **({"camera_profile": "dvr-2005"} | kw))


def make_ref(**kw) -> Reference:
    return Reference(
        reference_id="R1", input_kind=InputKind.IMAGE_UPLOAD,
        role=ReferenceRole.MOOD, path_or_url="refs/a.png", **kw,
    )


# ---- Shot ---------------------------------------------------------------


def test_approved_shot_without_review_id_is_rejected():
    with pytest.raises(ValidationError, match="approval_review_id"):
        make_shot(status=ShotStatus.APPROVED)


def test_approved_shot_with_empty_review_id_is_rejected():
    with pytest.raises(ValidationError):
        make_shot(status=ShotStatus.APPROVED, approval_review_id="")


def test_approved_shot_with_review_id_is_accepted():
    assert make_shot(status=ShotStatus.APPROVED, approval_review_id="rev-1").status \
        is ShotStatus.APPROVED


def test_assigning_approved_without_review_is_rejected():
    s = make_shot(status=ShotStatus.REVIEW)
    with pytest.raises(ValidationError):
        s.status = ShotStatus.APPROVED


@pytest.mark.parametrize("status", [s for s in ShotStatus if s is not ShotStatus.APPROVED])
def test_non_approved_shot_needs_no_review_id(status):
    assert make_shot(status=status).approval_review_id is None


def test_event_must_fall_within_duration():
    with pytest.raises(ValidationError, match="event_sec"):
        make_shot(event_sec=11.0)
    assert make_shot(event_sec=10.0).event_sec == 10.0


def test_successor_version_links_to_predecessor():
    s = make_shot()
    nxt = Shot(**{**s.model_dump(), **s.next_version()})
    assert (nxt.version, nxt.supersedes) == (2, 1)


def test_creator_authored_is_read_directly():
    s = make_shot(creator_authored={"framing", "duration_sec"})
    assert s.creator_authored == {"framing", "duration_sec"}
    assert make_shot().creator_authored == set()
    assert not hasattr(s, "protected_fields")


def test_unknown_fields_are_refused():
    with pytest.raises(ValidationError):
        make_shot(bogus=1)


def make_degraded_output(**overrides) -> ShotOutput:
    values = {
        "output_id": "degraded-1",
        "episode_id": "EP1",
        "shot_id": "S1",
        "record_version": 1,
        "kind": ShotOutputKind.DEGRADED,
        "relative_path": "post/S1/degraded.mp4",
        "content_sha256": "a" * 64,
        "profile_semver": "1.0.0",
        "filter_graph_hash": "b" * 64,
        "pinned_binaries": {"ffmpeg": "fixture-build"},
    }
    return ShotOutput(**(values | overrides))


def test_legacy_degraded_receipt_without_frame_timing_remains_readable():
    receipt = make_degraded_output()
    assert receipt.frame_count is None
    assert receipt.output_fps is None


@pytest.mark.parametrize("timing", [{"frame_count": 54}, {"output_fps": 12}])
def test_degraded_receipt_rejects_partial_frame_timing(timing):
    with pytest.raises(ValidationError):
        make_degraded_output(**timing)


def test_non_degraded_output_rejects_delivered_frame_timing():
    with pytest.raises(ValidationError):
        ShotOutput(
            output_id="master-1",
            episode_id="EP1",
            shot_id="S1",
            record_version=1,
            kind=ShotOutputKind.MASTER,
            relative_path="renders/S1/master.mp4",
            content_sha256="c" * 64,
            engine_id="BLENDER_EEVEE",
            engine_build="fixture-build",
            frame_count=60,
            output_fps=12,
        )


# ---- Reference ----------------------------------------------------------


def test_tier_three_without_attestation_is_rejected():
    with pytest.raises(ValidationError, match="attestation"):
        make_ref(inspection_tier=3)


def test_tier_three_with_attestation_is_accepted():
    att = Attestation(authorised_by="creator", method="checkbox", recorded_at=date(2026, 11, 4))
    assert make_ref(inspection_tier=3, attestation=att).inspection_tier == 3


def test_tier_one_needs_no_attestation():
    assert make_ref(inspection_tier=1).attestation is None


def test_tier_two_is_refused_until_hosted_inspection_exists():
    with pytest.raises(ValidationError, match="inspection_tier 2 is disabled"):
        make_ref(inspection_tier=2)


@pytest.mark.parametrize("tier", [0, 4])
def test_tier_outside_1_to_3_is_rejected(tier):
    with pytest.raises(ValidationError):
        make_ref(inspection_tier=tier)


def test_reference_end_must_follow_start():
    with pytest.raises(ValidationError):
        make_ref(start_sec=5.0, end_sec=5.0)
    assert make_ref(start_sec=5.0, end_sec=6.0).end_sec == 6.0


# ---- Review -------------------------------------------------------------


def make_review(state) -> Review:
    return Review(
        review_id="rev-1", target_id="S1", target_version=1,
        target_kind="shot", episode_id="ep1", actor="creator",
        created_at=NOW, approval_state=state,
    )


@pytest.mark.parametrize("state", [ShotStatus.APPROVED, ShotStatus.REJECTED])
def test_review_can_record_approval_or_rejection(state):
    assert make_review(state).approval_state is state


@pytest.mark.parametrize(
    "state",
    [s for s in ShotStatus if s not in (ShotStatus.APPROVED, ShotStatus.REJECTED)],
)
def test_review_cannot_record_any_other_state(state):
    with pytest.raises(ValidationError, match="approval or rejection"):
        make_review(state)


def test_review_binds_to_a_version():
    with pytest.raises(ValidationError):
        Review(review_id="r", target_id="S1", target_version=0,
               target_kind="shot", episode_id="ep1", actor="creator",
               created_at=NOW, approval_state=ShotStatus.APPROVED)


@pytest.mark.parametrize(
    "naive_timestamp",
    [
        datetime(2026, 11, 4, 12, 0, 0),
        "2026-11-04T12:00:00",
    ],
)
def test_review_refuses_naive_created_at(naive_timestamp):
    with pytest.raises(ValidationError, match="timezone-aware"):
        Review(
            review_id="r",
            target_id="S1",
            target_version=1,
            target_kind="shot",
            episode_id="ep1",
            actor="creator",
            created_at=naive_timestamp,
            approval_state=ShotStatus.APPROVED,
        )


# ---- CameraProfile tags (4.4) ------------------------------------------


@pytest.mark.parametrize(
    "name",
    sorted(set(CameraProfile.model_fields)
           - {"camera_id", "profile_name", "version", "supersedes", "schema_version"}),
)
def test_every_camera_profile_field_carries_a_44_tag(name):
    assert field_invalidation(CameraProfile, name) in (
        Invalidation.POST_ONLY, Invalidation.REBUILD,
    )


# ---- Script -------------------------------------------------------------


def test_script_beat_ids_must_be_unique():
    beat = Beat(beat_id="B1", target_sec=3.0, subtlety=2)
    with pytest.raises(ValidationError, match="beat_id"):
        Script(script_id="sc", episode_id="EP1", logline="x", beats=[beat, beat])


# ---- Episode / Timeline --------------------------------------------------


def test_episode_approval_review_id_round_trips():
    ep = Episode(episode_id="EP1", project_id="P", number=1,
                 duration_target_sec=60.0, approval_review_id="rev-7")
    assert Episode(**ep.model_dump()).approval_review_id == "rev-7"
    assert Episode(episode_id="EP1", project_id="P", number=1,
                   duration_target_sec=60.0).approval_review_id is None


def test_timeline_total_duration_is_derived_from_entry_end_times():
    assert Timeline(episode_id="EP1").total_duration_sec == 0.0
    tl = Timeline(episode_id="EP1", entries=[
        TimelineEntry(type="shot", ref="S1", start_sec=0, duration_sec=10),
        TimelineEntry(type="pause", start_sec=10, duration_sec=2),
    ])
    assert tl.total_duration_sec == 12.0


def test_timeline_total_reflects_a_late_starting_entry():
    tl = Timeline(episode_id="EP1", entries=[
        TimelineEntry(type="shot", ref="S1", start_sec=0, duration_sec=10),
        TimelineEntry(type="card", start_sec=30, duration_sec=3),
    ])
    assert tl.total_duration_sec == 33.0


def test_timeline_content_sha256_matches_golden_digest():
    tl = Timeline(
        episode_id="ep01",
        entries=[
            TimelineEntry(type="card", ref="title", start_sec=0.0, duration_sec=2.5),
            TimelineEntry(type="shot", ref="s1", start_sec=2.5, duration_sec=6.0),
        ],
        audio_tracks=["audio/bed.wav"],
    )
    assert tl.content_sha256 == "9613610306efb129aa55e0c6d2a0453e31b96c302f726f910fe1cbc9a5dd368a"


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("output_fps", 12),
        ("storage_resolution", (640, 480)),
        ("sample_aspect_ratio", "1/1"),
        ("artifact_schedule", []),
    ],
)
def test_post_profile_refuses_removed_camera_look_fields(field_name: str, value: object) -> None:
    with pytest.raises(ValidationError, match=field_name):
        PostProfile(name="p", semver="1.0.0", **{field_name: value})


def test_post_profile_encode_refuses_removed_codec_field() -> None:
    with pytest.raises(ValidationError, match="codec"):
        PostProfileEncode(
            codec="libx264", preset="medium", crf=30, pix_fmt="yuv420p", threads=1,
        )
