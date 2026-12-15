"""Pure agy prompt, result, timebase, and cue-comparison contract tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from orchestrator.adapters.agy.core import (
    AgyResultError,
    build_prompt,
    compare_expected_events,
    extract_json_object,
    plan_frame_times,
    translate_times,
    validate_result,
)


def audio_result() -> dict:
    return {
        "sound_events": [{
            "start_s": 0.1, "end_s": 0.6, "description": "soft mechanical hum",
            "relative_loudness": "quiet",
        }],
        "artificial_sounds": [{"time_s": 0.4, "description": "none", "why": "not detected"}],
        "overall_summary": "A quiet room with a low mechanical bed.",
    }


def joint_result() -> dict:
    return {
        **audio_result(),
        "picture": [{"start_s": 0.0, "end_s": 1.0, "description": "An empty corridor."}],
        "on_screen_text": [{"time_s": 0.5, "text": "LEVEL 3"}],
        "sound_picture_links": ["The hum continues while the corridor remains empty."],
    }


def test_frame_samples_are_second_midpoints_and_center_a_partial_final_second() -> None:
    assert plan_frame_times(0.2) == pytest.approx([0.1])
    assert plan_frame_times(2.25) == pytest.approx([0.5, 1.5, 2.125])
    assert plan_frame_times(120.0) == pytest.approx([i + 0.5 for i in range(120)])


def test_long_frame_sampling_is_even_and_never_exceeds_120() -> None:
    values = plan_frame_times(1800.0)
    assert len(values) == 120
    assert values == pytest.approx([7.5 + 15.0 * i for i in range(120)])
    assert values[0] > 0 and values[-1] < 1800


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_frame_planner_rejects_invalid_duration(duration: float) -> None:
    with pytest.raises((ValueError, TypeError)):
        plan_frame_times(duration)


def test_audio_prompt_names_interval_preserves_brief_and_omits_picture_schema() -> None:
    brief = "Creator direction: use this exact text; hiss is intentional.\nKeep the room empty."
    prompt = build_prompt(mode="audio", duration_seconds=30.0, brief=brief, frame_times=[])
    lowered = prompt.lower()
    assert brief in prompt
    assert "0" in prompt and "30" in prompt
    assert "do not modify or create files" in lowered
    assert "json" in lowered and "sound_events" in prompt and "overall_summary" in prompt
    for picture_key in ("picture", "on_screen_text", "sound_picture_links"):
        assert f'"{picture_key}":' not in prompt


def test_joint_prompt_describes_each_still_and_requests_visual_fields() -> None:
    prompt = build_prompt(
        mode="joint", duration_seconds=2.0, brief="A short test brief.", frame_times=[0.5, 1.5],
    )
    assert "A short test brief." in prompt
    assert "frame_t" in prompt and "0.5" in prompt and "1.5" in prompt
    for picture_key in ("picture", "on_screen_text", "sound_picture_links"):
        assert picture_key in prompt


def test_stdout_parser_extracts_outer_json_with_surrounding_prose() -> None:
    value = {"overall_summary": "A brace } is text", "nested": {"count": 2}}
    stdout = "Model notes before JSON." + chr(10) + json.dumps(value) + chr(10) + "Trailing commentary."
    assert extract_json_object(stdout) == value
    assert extract_json_object("There is no structured result.") is None


def test_audio_result_validation_keeps_only_the_audio_shape() -> None:
    result = validate_result(audio_result(), mode="audio")
    assert result["sound_events"][0]["description"] == "soft mechanical hum"
    assert "artificial_sounds" in result and "overall_summary" in result
    assert not ({"picture", "on_screen_text", "sound_picture_links"} & set(result))


def test_joint_result_validation_preserves_all_picture_claims() -> None:
    result = validate_result(joint_result(), mode="joint")
    assert result["picture"][0]["description"] == "An empty corridor."
    assert result["on_screen_text"][0]["text"] == "LEVEL 3"
    assert result["sound_picture_links"]


@pytest.mark.parametrize("bad", [
    {**audio_result(), "sound_events": [{"start_s": True, "end_s": 1, "description": "x",
                                            "relative_loudness": 0.4}]},
    {**audio_result(), "sound_events": [{"start_s": 1, "end_s": 0, "description": "x",
                                            "relative_loudness": 0.4}]},
    {**audio_result(), "extra": "not in the schema"},
    {**audio_result(), "picture": []},
])
def test_result_validator_rejects_malformed_or_wrong_mode_data(bad: dict) -> None:
    with pytest.raises(AgyResultError):
        validate_result(bad, mode="audio")


def test_translator_offsets_every_timed_category_and_flags_without_clamping() -> None:
    source = {
        "sound_events": [
            {"start_s": 0.25, "end_s": 0.75, "description": "inside", "relative_loudness": 0.5},
            {"start_s": 2.2, "end_s": 2.4, "description": "outside", "relative_loudness": "loud"},
        ],
        "picture": [{"start_s": -0.1, "end_s": 1.0, "description": "starts before clip"}],
        "on_screen_text": [{"time_s": 2.1, "text": "late text"}],
        "sound_picture_links": ["Exact untouched prose."],
        "artificial_sounds": [{"time_s": 0.25, "description": "hum", "why": "steady"}],
        "overall_summary": "The summary has no times.",
    }
    result = translate_times(source, start_sec=10.0, duration_sec=2.0)
    assert result["sound_events"][0]["start_s"] == pytest.approx(10.25)
    assert result["sound_events"][0].get("outside_interval") is not True
    assert result["sound_events"][1]["start_s"] == pytest.approx(12.2)
    assert result["sound_events"][1]["outside_interval"] is True
    assert result["picture"][0]["start_s"] == pytest.approx(9.9)
    assert result["picture"][0]["outside_interval"] is True
    assert result["on_screen_text"][0]["time_s"] == pytest.approx(12.1)
    assert result["on_screen_text"][0]["outside_interval"] is True
    assert result["artificial_sounds"][0]["time_s"] == pytest.approx(10.25)
    assert result["sound_picture_links"] == source["sound_picture_links"]
    assert source["sound_events"][0]["start_s"] == 0.25


def test_expected_event_comparison_is_time_only_and_flags_unplanned_voice_claims() -> None:
    heard = [
        {"start_s": 0.55, "end_s": 0.55, "description": "low whir", "relative_loudness": "low"},
        {"start_s": 20.0, "end_s": 21.0, "description": "panicked human screaming", "relative_loudness": "loud"},
    ]
    expected = [
        {"label": "mechanical whine", "start_sec": 0.0},
        {"label": "door slam", "start_sec": 80.0, "end_sec": 80.0},
    ]
    comparison = compare_expected_events(heard, expected)
    assert comparison is not None
    assert len(comparison["matched"]) == 1
    assert comparison["matched"][0] == {
        "expected_label": "mechanical whine",
        "agy_description": "low whir",
        "expected_start_sec": 0.0,
        "agy_start_sec": 0.55,
    }
    assert comparison["heard_not_expected"][0]["description"] == "panicked human screaming"
    assert comparison["expected_not_heard"][0]["label_stem"] == "door slam"
    assert comparison["expected_not_heard"][0]["times_sec"] == [80.0]
    assert comparison["heard_not_expected"][0]["relative_loudness"] == "loud"
    assert any(item["description"] == "panicked human screaming"
               for item in comparison["possible_invented_voice"])


def test_expected_point_matching_uses_035_seconds_and_025_seconds_edge_tolerance() -> None:
    expected = [{"label": "key turn", "start_sec": 5.0, "end_sec": 5.0}]
    matched = compare_expected_events(
        [{"start_s": 5.59, "end_s": 5.59, "description": "a click", "relative_loudness": "quiet"}],
        expected,
    )
    missed = compare_expected_events(
        [{"start_s": 5.61, "end_s": 5.61, "description": "a click", "relative_loudness": "quiet"}],
        expected,
    )
    assert matched is not None and len(matched["matched"]) == 1
    assert missed is not None and missed["matched"] == []
    assert len(missed["expected_not_heard"]) == 1
    assert len(missed["heard_not_expected"]) == 1




def test_one_heard_event_can_match_multiple_expected_events_without_identity_scoring() -> None:
    comparison = compare_expected_events(
        [{"start_s": 10.0, "end_s": 10.5, "description": "a sound", "relative_loudness": 0.5}],
        [
            {"label": "planned cue A", "start_sec": 10.1},
            {"label": "planned cue B", "start_sec": 10.3},
        ],
    )
    assert comparison is not None
    assert [row["expected_label"] for row in comparison["matched"]] == ["planned cue A", "planned cue B"]

def test_no_expected_events_produce_no_comparison() -> None:
    assert compare_expected_events([], None) is None
    assert compare_expected_events([], []) is None


def test_executable_resolution_accepts_a_path_or_searches_path_without_launching() -> None:
    from orchestrator.adapters.agy.core import resolve_agy_executable

    assert resolve_agy_executable(sys.executable) == Path(sys.executable).resolve()
    assert resolve_agy_executable("missing-agy-command-should-not-exist") is None