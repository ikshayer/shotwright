"""Pure prompt, parsing, time translation, and expected-event comparison helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

PROMPT_TEMPLATE_VERSION = "agy-review-v2"
_PROMPT_TEMPLATE = """Shotwright audiovisual review prompt template v2.

Review the supplied excerpt for audible events and, only in joint mode, visible picture
and on-screen text. The file audio.wav covers clip time 0.000s through {duration:.3f}s.
{padding_guide}Timestamps you return must be relative to this clip, starting at 0. The
audio is one continuous file; do not assume it has been split into windows.
{frame_guide}
Do not modify or create files. Return JSON only, with no Markdown fences and no text
outside the JSON object, using exactly this shape:
{schema}
Describe observations rather than inventing a narrative. Report uncertainty honestly.
For sound_events, provide onset and end in seconds and relative loudness (a concise
word/phrase or a finite number). For artificial_sounds, explain why a sound seems
artificial. Do not claim to have seen an MP4; the WAV and PNG stills are separate inputs.

Creator brief (verbatim):
<creator_brief>
{brief}
</creator_brief>
"""
PROMPT_TEMPLATE_SHA256 = hashlib.sha256(_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


class AgyResultError(ValueError):
    """The agy stdout JSON object did not match the requested schema."""


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        converted = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{label} must be a finite number")
    return converted


def _nonempty(value: str, label: str) -> str:
    if "\x00" in value or not value.strip():
        raise ValueError(f"{label} must be a nonempty string without NUL")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SoundEvent(_StrictModel):
    start_s: float
    end_s: float
    description: str
    relative_loudness: str | float | None

    @field_validator("start_s", "end_s", mode="before")
    @classmethod
    def _time(cls, value: object) -> float:
        return _finite_number(value, "event time")

    @field_validator("description")
    @classmethod
    def _description(cls, value: str) -> str:
        return _nonempty(value, "description")

    @field_validator("relative_loudness", mode="before")
    @classmethod
    def _loudness(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, bool):
            raise ValueError("relative_loudness must be text, a finite number, or null")
        if isinstance(value, (int, float)):
            return _finite_number(value, "relative_loudness")
        if isinstance(value, str):
            if "\x00" in value:
                raise ValueError("relative_loudness must not contain NUL")
            return value
        raise ValueError("relative_loudness must be text, a finite number, or null")

    @model_validator(mode="after")
    def _ordered(self) -> SoundEvent:
        if self.end_s < self.start_s:
            raise ValueError("sound event end_s must be at or after start_s")
        return self


class TimedDescription(_StrictModel):
    start_s: float
    end_s: float
    description: str

    @field_validator("start_s", "end_s", mode="before")
    @classmethod
    def _time(cls, value: object) -> float:
        return _finite_number(value, "picture time")

    @field_validator("description")
    @classmethod
    def _description(cls, value: str) -> str:
        return _nonempty(value, "description")

    @model_validator(mode="after")
    def _ordered(self) -> TimedDescription:
        if self.end_s < self.start_s:
            raise ValueError("picture end_s must be at or after start_s")
        return self


class TimedText(_StrictModel):
    time_s: float
    text: str

    @field_validator("time_s", mode="before")
    @classmethod
    def _time(cls, value: object) -> float:
        return _finite_number(value, "text time")

    @field_validator("text")
    @classmethod
    def _text(cls, value: str) -> str:
        return _nonempty(value, "on-screen text")


class ArtificialSound(_StrictModel):
    time_s: float
    description: str
    why: str

    @field_validator("time_s", mode="before")
    @classmethod
    def _time(cls, value: object) -> float:
        return _finite_number(value, "artificial sound time")

    @field_validator("description", "why")
    @classmethod
    def _text(cls, value: str) -> str:
        return _nonempty(value, "artificial sound field")


class AudioReviewResult(_StrictModel):
    sound_events: list[SoundEvent]
    artificial_sounds: list[ArtificialSound]
    overall_summary: str


class JointReviewResult(AudioReviewResult):
    picture: list[TimedDescription]
    on_screen_text: list[TimedText]
    sound_picture_links: list[str]

    @field_validator("sound_picture_links")
    @classmethod
    def _links(cls, value: list[str]) -> list[str]:
        if any(not isinstance(item, str) or "\x00" in item for item in value):
            raise ValueError("sound_picture_links must contain strings without NUL")
        return value


def plan_frame_times(duration_seconds: float) -> list[float]:
    """Plan clip-relative bucket midpoints, thinning long clips to 120 frames."""
    duration = _finite_number(duration_seconds, "duration_seconds")
    if duration <= 0:
        raise ValueError("duration_seconds must be positive")
    if duration > 120.0:
        count = 120
        return [duration * (index + 0.5) / count for index in range(count)]
    count = math.ceil(duration)
    result = []
    for index in range(count):
        bucket_start = float(index)
        bucket_end = min(float(index + 1), duration)
        result.append(bucket_start + (bucket_end - bucket_start) / 2.0)
    return result


def _frame_filename(time_s: float) -> str:
    return f"frame_t{time_s:06.1f}s.png"


def build_prompt(*, mode: str, duration_seconds: float, brief: str,
                 frame_times: Sequence[float],
                 padding_spans: Sequence[tuple[float, float]] = ()) -> str:
    """Render the versioned prompt without changing the creator brief."""
    if mode not in {"audio", "joint"}:
        raise ValueError("mode must be 'audio' or 'joint'")
    duration = _finite_number(duration_seconds, "duration_seconds")
    if duration <= 0:
        raise ValueError("duration_seconds must be positive")
    if not isinstance(brief, str) or "\x00" in brief:
        raise ValueError("brief must be a string without NUL")
    normalized_padding = []
    for start, end in padding_spans:
        span_start = _finite_number(start, "padding span start")
        span_end = _finite_number(end, "padding span end")
        if span_start < 0 or span_end <= span_start or span_end > duration:
            raise ValueError("padding spans must be ordered inside the clip")
        normalized_padding.append((span_start, span_end))
    if normalized_padding:
        spans = ", ".join(f"[{start:.3f}s, {end:.3f}s]" for start, end in normalized_padding)
        padding_guide = (
            f"The following clip-relative spans ({spans}) are digital silence inserted "
            "to align the WAV to the requested interval. Do not report the inserted "
            "padding itself as \"digital silence\" in the artificial-sound critique. "
            "Judge source audio only outside those spans.\n"
        )
    else:
        padding_guide = "No padding silence was inserted; the WAV covers source audio throughout.\n"
    if mode == "joint":
        times = [_finite_number(item, "frame time") for item in frame_times]
        frame_lines = [f"- {_frame_filename(value)} is a PNG still sampled at clip time {value:.3f}s."
                       for value in times]
        frame_guide = (
            "The separate PNG files below are frames from this same clip; their names and "
            "times are clip-relative. They do not replace the WAV.\n"
            + ("\n".join(frame_lines) if frame_lines else "No PNG frames were staged.")
            + "\n"
        )
        schema = json.dumps({
            "sound_events": [{"start_s": 0.0, "end_s": 0.5, "description": "...",
                              "relative_loudness": "..."}],
            "picture": [{"start_s": 0.0, "end_s": 0.5, "description": "..."}],
            "on_screen_text": [{"time_s": 0.5, "text": "..."}],
            "sound_picture_links": ["..."],
            "artificial_sounds": [{"time_s": 0.5, "description": "...", "why": "..."}],
            "overall_summary": "...",
        }, ensure_ascii=False, indent=2)
    else:
        frame_guide = "Audio-only mode: no picture or on-screen-text files are supplied.\n"
        schema = json.dumps({
            "sound_events": [{"start_s": 0.0, "end_s": 0.5, "description": "...",
                              "relative_loudness": "..."}],
            "artificial_sounds": [{"time_s": 0.5, "description": "...", "why": "..."}],
            "overall_summary": "...",
        }, ensure_ascii=False, indent=2)
    return _PROMPT_TEMPLATE.format(
        duration=duration, padding_guide=padding_guide, frame_guide=frame_guide,
        schema=schema, brief=brief,
    )


def extract_json_object(stdout: str) -> dict[str, object] | None:
    """Return the first decodable outer JSON object embedded in stdout."""
    if not isinstance(stdout, str):
        return None
    decoder = json.JSONDecoder()
    for index, char in enumerate(stdout):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(stdout[index:])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


def validate_result(value: object, *, mode: str) -> dict[str, object]:
    """Validate an agy JSON object and return a JSON-ready copy."""
    if mode not in {"audio", "joint"}:
        raise ValueError("mode must be 'audio' or 'joint'")
    try:
        model = (AudioReviewResult if mode == "audio" else JointReviewResult).model_validate(value)
    except Exception as exc:
        raise AgyResultError(f"agy result did not match {mode} schema: {exc}") from exc
    return model.model_dump(mode="json")


def translate_times(result: dict[str, object], *, start_sec: float,
                    duration_sec: float) -> dict[str, object]:
    """Copy parsed output, translate times, and flag out-of-interval observations."""
    offset = _finite_number(start_sec, "start_sec")
    duration = _finite_number(duration_sec, "duration_sec")
    if offset < 0 or duration <= 0:
        raise ValueError("start_sec must be nonnegative and duration_sec positive")
    translated = copy.deepcopy(result)
    interval_end = offset + duration
    if not math.isfinite(interval_end):
        raise ValueError("target interval end must be finite")
    interval_fields = (("sound_events", ("start_s", "end_s")),
                       ("picture", ("start_s", "end_s")))
    for collection, fields in interval_fields:
        rows = translated.get(collection)
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                for field in fields:
                    if field in row:
                        row[field] = _finite_number(row[field], field) + offset
                if (row.get(fields[0], offset) < offset or row.get(fields[1], interval_end) > interval_end):
                    row["outside_interval"] = True
    for collection in ("on_screen_text", "artificial_sounds"):
        rows = translated.get(collection)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and "time_s" in row:
                    row["time_s"] = _finite_number(row["time_s"], "time_s") + offset
                    if row["time_s"] < offset or row["time_s"] > interval_end:
                        row["outside_interval"] = True
    return translated


_POINT_SEC = 0.35
_TOL_SEC = 0.25
_ONSET_SEC = 0.35
_BED_SEC = 2.0
_MATCH_EPSILON_SEC = 1e-6
_COMPARISON_CANCEL_CHUNK = 64


def _effective_span(start: float, end: float | None) -> tuple[float, float]:
    """Give missing or sub-point events the minimum comparison span."""
    if end is None or end - start < _POINT_SEC - _MATCH_EPSILON_SEC:
        return start, start + _POINT_SEC
    return start, end


def _interval_matches(heard_start: float, heard_end: float,
                      expected_start: float, expected_end: float) -> bool:
    """Apply onset matching for short cues and containment matching for beds."""
    heard_sustained = heard_end - heard_start > _BED_SEC + _MATCH_EPSILON_SEC
    expected_sustained = expected_end - expected_start > _BED_SEC + _MATCH_EPSILON_SEC
    onset_delta = abs(heard_start - expected_start)

    if expected_sustained:
        return onset_delta <= 1.0 + _MATCH_EPSILON_SEC or (
            heard_sustained
            and heard_start >= expected_start - _TOL_SEC - _MATCH_EPSILON_SEC
            and heard_end <= expected_end + _TOL_SEC + _MATCH_EPSILON_SEC
        )
    if heard_sustained:
        return onset_delta <= _ONSET_SEC + _MATCH_EPSILON_SEC
    return onset_delta <= _ONSET_SEC + _MATCH_EPSILON_SEC or (
        heard_end >= expected_start - _TOL_SEC - _MATCH_EPSILON_SEC
        and heard_start <= expected_end + _TOL_SEC + _MATCH_EPSILON_SEC
    )


_VOICE_WORD_PATTERN = re.compile(
    r"\b(?:"
    r"scream(?:s|ed|ing)?|shout(?:s|ed|ing)?|"
    r"voice(?:s|d)?|voicing|speech(?:es)?|"
    r"speak(?:s|ing|er|ers|able)?|spoke|spoken|"
    r"whisper(?:s|ed|ing)?|cry|cries|crying|cried|"
    r"moan(?:s|ed|ing)?|laugh(?:s|ed|ing|ter)?|"
    r"breath(?:s|ed|ing|less)?|breathe(?:s|d|ing)?|"
    r"grunt(?:s|ed|ing)?|gasp(?:s|ed|ing)?|sob|sobs|sobbed|sobbing"
    r")\b",
    re.IGNORECASE,
)


def _has_voice_word(text: str) -> bool:
    """Recognize voice words in descriptions and underscore-delimited cue labels."""
    return any(
        _VOICE_WORD_PATTERN.search(token)
        for token in re.split(r"[_\-\s]+", text)
        if token
    )


class AgyComparisonCancelled(Exception):
    """Expected-event comparison was stopped by its cancellation callback."""


@dataclass(frozen=True)
class _ComparisonEvent:
    row: dict[str, object]
    label: str | None
    start: float
    end: float
    sustained: bool
    voice_like: bool
    order: int


class _TimedEventIndex:
    """Onset and interval queries over events sorted by start time."""

    def __init__(self, events: Sequence[_ComparisonEvent]) -> None:
        self.events = tuple(sorted(events, key=lambda event: (event.start, event.order)))
        self.starts = tuple(event.start for event in self.events)
        self._prefix_max_end: list[float] = []
        prefix_max = -math.inf
        for event in self.events:
            prefix_max = max(prefix_max, event.end)
            self._prefix_max_end.append(prefix_max)

        size = 1
        while size < len(self.events):
            size *= 2
        self._tree_size = size
        self._min_end = [math.inf] * (size * 2)
        self._max_end = [-math.inf] * (size * 2)
        for index, event in enumerate(self.events):
            self._min_end[size + index] = event.end
            self._max_end[size + index] = event.end
        for index in range(size - 1, 0, -1):
            self._min_end[index] = min(self._min_end[index * 2], self._min_end[index * 2 + 1])
            self._max_end[index] = max(self._max_end[index * 2], self._max_end[index * 2 + 1])

    def has_onset(self, start: float, tolerance: float) -> bool:
        lower = bisect_left(self.starts, start - tolerance - _MATCH_EPSILON_SEC)
        upper = bisect_right(self.starts, start + tolerance + _MATCH_EPSILON_SEC)
        return lower < upper

    def nearest_onset(self, start: float, tolerance: float) -> _ComparisonEvent | None:
        lower = bisect_left(self.starts, start - tolerance - _MATCH_EPSILON_SEC)
        upper = bisect_right(self.starts, start + tolerance + _MATCH_EPSILON_SEC)
        if lower >= upper:
            return None
        position = bisect_left(self.starts, start, lower, upper)
        candidates = []
        if position < upper:
            candidates.append(self.events[position])
        if position > lower:
            candidates.append(self.events[position - 1])
        return min(candidates, key=lambda event: (abs(event.start - start), event.order))

    def has_prefix_end_at_least(self, *, start_at_most: float,
                                end_at_least: float) -> bool:
        prefix_end = bisect_right(
            self.starts, start_at_most + _MATCH_EPSILON_SEC,
        )
        return bool(prefix_end and self._prefix_max_end[prefix_end - 1]
                    >= end_at_least - _MATCH_EPSILON_SEC)

    def first_end_at_most(self, *, start_at_least: float, start_at_most: float,
                          end_at_most: float) -> _ComparisonEvent | None:
        lower = bisect_left(self.starts, start_at_least - _MATCH_EPSILON_SEC)
        upper = bisect_right(self.starts, start_at_most + _MATCH_EPSILON_SEC)
        index = self._find_first_end_at_most(
            1, 0, self._tree_size, lower, upper,
            end_at_most + _MATCH_EPSILON_SEC,
        )
        return self.events[index] if index is not None else None

    def last_end_at_least(self, *, start_at_least: float, start_at_most: float,
                          end_at_least: float) -> _ComparisonEvent | None:
        lower = bisect_left(self.starts, start_at_least - _MATCH_EPSILON_SEC)
        upper = bisect_right(self.starts, start_at_most + _MATCH_EPSILON_SEC)
        index = self._find_last_end_at_least(
            1, 0, self._tree_size, lower, upper,
            end_at_least - _MATCH_EPSILON_SEC,
        )
        return self.events[index] if index is not None else None

    def _find_first_end_at_most(self, node: int, left: int, right: int,
                                query_left: int, query_right: int,
                                threshold: float) -> int | None:
        if (right <= query_left or query_right <= left
                or self._min_end[node] > threshold):
            return None
        if right - left == 1:
            return left if left < len(self.events) else None
        middle = (left + right) // 2
        found = self._find_first_end_at_most(
            node * 2, left, middle, query_left, query_right, threshold,
        )
        if found is not None:
            return found
        return self._find_first_end_at_most(
            node * 2 + 1, middle, right, query_left, query_right, threshold,
        )

    def _find_last_end_at_least(self, node: int, left: int, right: int,
                                query_left: int, query_right: int,
                                threshold: float) -> int | None:
        if (right <= query_left or query_right <= left
                or self._max_end[node] < threshold):
            return None
        if right - left == 1:
            return left if left < len(self.events) else None
        middle = (left + right) // 2
        found = self._find_last_end_at_least(
            node * 2 + 1, middle, right, query_left, query_right, threshold,
        )
        if found is not None:
            return found
        return self._find_last_end_at_least(
            node * 2, left, middle, query_left, query_right, threshold,
        )


def _event_matches_indexes(event: _ComparisonEvent, *,
                           sustained: _TimedEventIndex,
                           point_like: _TimedEventIndex) -> bool:
    if (sustained.has_onset(event.start, 1.0)
            or point_like.has_onset(event.start, _ONSET_SEC)):
        return True
    if event.sustained:
        return sustained.has_prefix_end_at_least(
            start_at_most=event.start + _TOL_SEC,
            end_at_least=event.end - _TOL_SEC,
        )
    return point_like.has_prefix_end_at_least(
        start_at_most=event.end + _TOL_SEC,
        end_at_least=event.start - _TOL_SEC,
    )


def _best_match_for_expected(expected: _ComparisonEvent, *,
                             heard_by_onset: _TimedEventIndex,
                             heard_sustained: _TimedEventIndex,
                             heard_point_like: _TimedEventIndex) -> _ComparisonEvent | None:
    best = heard_by_onset.nearest_onset(
        expected.start, 1.0 if expected.sustained else _ONSET_SEC,
    )
    if best is not None:
        return best
    if expected.sustained:
        return heard_sustained.first_end_at_most(
            start_at_least=expected.start + 1.0,
            start_at_most=expected.end + _TOL_SEC,
            end_at_most=expected.end + _TOL_SEC,
        )

    left = heard_point_like.last_end_at_least(
        start_at_least=expected.start - _BED_SEC - _TOL_SEC,
        start_at_most=expected.start - _ONSET_SEC,
        end_at_least=expected.start - _TOL_SEC,
    )
    right = heard_point_like.first_end_at_most(
        start_at_least=expected.start + _ONSET_SEC,
        start_at_most=expected.end + _TOL_SEC,
        end_at_most=math.inf,
    )
    candidates = [event for event in (left, right) if event is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda event: (
        abs(event.start - expected.start), event.order,
    ))


def _check_comparison_cancel(cancel: Callable[[], bool] | None) -> None:
    if cancel is not None and cancel():
        raise AgyComparisonCancelled("agy expected-event comparison was cancelled")


def compare_expected_events(sound_events: Sequence[dict[str, object]],
                            expected_events: Sequence[dict[str, object]] | None,
                            *, cancel: Callable[[], bool] | None = None) -> dict[str, object] | None:
    """Compare indexed event intervals and flag unexplained voice-like claims."""
    if expected_events is None or len(expected_events) == 0:
        return None
    _check_comparison_cancel(cancel)
    expected_intervals: list[_ComparisonEvent] = []
    for index, expected in enumerate(expected_events):
        if index % _COMPARISON_CANCEL_CHUNK == 0:
            _check_comparison_cancel(cancel)
        start = _finite_number(expected.get("start_sec"), "expected start_sec")
        end_value = expected.get("end_sec")
        end = None if end_value is None else _finite_number(end_value, "expected end_sec")
        if start < 0 or (end is not None and end < start):
            raise ValueError("expected event times must be nonnegative and ordered")
        label = expected.get("label")
        if not isinstance(label, str):
            raise ValueError("expected event label must be text")
        span_start, span_end = _effective_span(start, end)
        expected_intervals.append(_ComparisonEvent(
            row=dict(expected), label=label, start=span_start, end=span_end,
            sustained=span_end - span_start > _BED_SEC + _MATCH_EPSILON_SEC,
            voice_like=_has_voice_word(label), order=index,
        ))

    heard_intervals: list[_ComparisonEvent] = []
    for index, heard in enumerate(sound_events):
        if index % _COMPARISON_CANCEL_CHUNK == 0:
            _check_comparison_cancel(cancel)
        start = _finite_number(heard.get("start_s"), "heard start_s")
        end_value = heard.get("end_s")
        end = None if end_value is None else _finite_number(end_value, "heard end_s")
        if end is not None and end < start:
            raise ValueError("heard event times must be ordered")
        description = heard.get("description")
        if not isinstance(description, str):
            raise ValueError("heard description must be text")
        span_start, span_end = _effective_span(start, end)
        heard_intervals.append(_ComparisonEvent(
            row=dict(heard), label=None, start=span_start, end=span_end,
            sustained=span_end - span_start > _BED_SEC + _MATCH_EPSILON_SEC,
            voice_like=_has_voice_word(description), order=index,
        ))

    _check_comparison_cancel(cancel)
    expected_sustained = _TimedEventIndex(
        [event for event in expected_intervals if event.sustained]
    )
    expected_point_like = _TimedEventIndex(
        [event for event in expected_intervals if not event.sustained]
    )
    voice_expected_sustained = _TimedEventIndex(
        [event for event in expected_intervals if event.sustained and event.voice_like]
    )
    voice_expected_point_like = _TimedEventIndex(
        [event for event in expected_intervals if not event.sustained and event.voice_like]
    )
    heard_by_onset = _TimedEventIndex(heard_intervals)
    heard_sustained = _TimedEventIndex(
        [event for event in heard_intervals if event.sustained]
    )
    heard_point_like = _TimedEventIndex(
        [event for event in heard_intervals if not event.sustained]
    )

    matches: list[dict[str, object]] = []
    matched_flags: list[bool] = []
    for expected_index, expected in enumerate(expected_intervals):
        if expected_index % _COMPARISON_CANCEL_CHUNK == 0:
            _check_comparison_cancel(cancel)
        best = _best_match_for_expected(
            expected, heard_by_onset=heard_by_onset,
            heard_sustained=heard_sustained, heard_point_like=heard_point_like,
        )
        matched_flags.append(best is not None)
        if best is not None:
            label = expected.label
            assert label is not None
            matches.append({
                "expected_label": label,
                "expected_start_sec": expected.start,
                "agy_start_sec": best.start,
                "agy_description": best.row["description"],
            })

    heard_matched = [False] * len(heard_intervals)
    for heard_index, heard in enumerate(heard_intervals):
        if heard_index % _COMPARISON_CANCEL_CHUNK == 0:
            _check_comparison_cancel(cancel)
        heard_matched[heard_index] = _event_matches_indexes(
            heard, sustained=expected_sustained, point_like=expected_point_like,
        )

    heard_not_expected = [heard.row for index, heard in enumerate(heard_intervals)
                          if not heard_matched[index]]
    unmatched_groups: dict[str, list[float]] = {}
    for expected_index, (expected, is_matched) in enumerate(
            zip(expected_intervals, matched_flags)):
        if expected_index % _COMPARISON_CANCEL_CHUNK == 0:
            _check_comparison_cancel(cancel)
        if not is_matched:
            label = expected.label
            assert label is not None
            stem = label.rstrip("0123456789_")
            unmatched_groups.setdefault(stem, []).append(expected.start)
    expected_not_heard = [
        {"label_stem": stem, "count": len(times), "times_sec": times}
        for stem, times in unmatched_groups.items()
    ]

    possible_voice: list[dict[str, object]] = []
    for heard_index, heard in enumerate(heard_intervals):
        if heard_index % _COMPARISON_CANCEL_CHUNK == 0:
            _check_comparison_cancel(cancel)
        if not heard.voice_like:
            continue
        if not _event_matches_indexes(
                heard, sustained=voice_expected_sustained,
                point_like=voice_expected_point_like):
            possible_voice.append(heard.row)
    _check_comparison_cancel(cancel)
    return {
        "matched": matches,
        "matched_count": len(matches),
        "heard_not_expected": heard_not_expected,
        "expected_not_heard": expected_not_heard,
        "possible_invented_voice": possible_voice,
    }

def resolve_agy_executable(executable: str) -> Path | None:
    """Resolve a configured agy command/path without running it."""

    if not isinstance(executable, str) or not executable.strip() or "\x00" in executable:
        return None
    resolved = shutil.which(executable)
    if resolved:
        try:
            candidate = Path(resolved).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return None
        return candidate if candidate.is_file() else None
    try:
        candidate = Path(executable).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    return candidate if candidate.is_file() else None