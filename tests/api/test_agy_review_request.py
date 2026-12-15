"""Request validation for backend choice and caller-authored expected events."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from orchestrator.api.routes import AudioReviewRequest


def base_request(**updates: object) -> dict:
    value: dict = {
        "target": {"kind": "asset", "asset_id": "audio-1"},
        "brief": "A restrained room tone with intentional hiss.",
    }
    value.update(updates)
    return value


def test_backend_defaults_to_auto_and_expected_events_are_optional() -> None:
    request = AudioReviewRequest.model_validate(base_request())
    assert request.backend == "auto"
    assert request.expected_events is None


def test_expected_events_preserve_target_time_and_optional_point_end() -> None:
    request = AudioReviewRequest.model_validate(base_request(expected_events=[
        {"label": "key turn", "start_sec": 12.25},
        {"label": "metal scrape", "start_sec": 14.0, "end_sec": 14.75},
    ]))
    assert request.expected_events is not None
    assert request.expected_events[0].label == "key turn"
    assert request.expected_events[0].start_sec == 12.25
    assert request.expected_events[0].end_sec is None
    assert request.expected_events[1].end_sec == 14.75


def test_expected_event_limit_allows_2000_and_rejects_2001() -> None:
    events = [{"label": f"cue {index}", "start_sec": float(index)} for index in range(2000)]
    request = AudioReviewRequest.model_validate(base_request(expected_events=events))
    assert len(request.expected_events or []) == 2000
    with pytest.raises(ValidationError):
        AudioReviewRequest.model_validate(base_request(expected_events=[*events, events[0]]))


@pytest.mark.parametrize("event", [
    {"label": "", "start_sec": 1.0},
    {"label": "x" * 201, "start_sec": 1.0},
    {"label": "key", "start_sec": -0.01},
    {"label": "key", "start_sec": 2.0, "end_sec": 1.0},
    {"label": "key", "start_sec": True},
    {"label": "key", "start_sec": 1.0, "end_sec": math.nan},
    {"label": "key", "start_sec": 1.0, "unexpected": "extra"},
])
def test_malformed_expected_event_is_refused(event: dict) -> None:
    with pytest.raises(ValidationError):
        AudioReviewRequest.model_validate(base_request(expected_events=[event]))


@pytest.mark.parametrize("backend", ["automatic", "Qwen", "", None])
def test_unknown_backend_choice_is_refused(backend: object) -> None:
    with pytest.raises(ValidationError):
        AudioReviewRequest.model_validate(base_request(backend=backend))


def test_explicit_backend_choices_are_accepted() -> None:
    for backend in ("agy", "qwen"):
        request = AudioReviewRequest.model_validate(base_request(backend=backend))
        assert request.backend == backend