"""Spec-derived tests for the agy review adapter (written from the brief, not the code).

Only synthetic ffmpeg media is used and the agy process is a fake seam
(``AgyRunner(..., backend=FakeBackend)``). The real ``agy`` is never launched.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters.agy.core import compare_expected_events
from orchestrator.adapters.agy.runner import AgyRunFailure, AgyRunner, CommandOutcome
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import Settings

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

MP4_DEMUXER = "mov,mp4,m4a,3gp,3g2,mj2"
BRIEF = "CREATOR-BRIEF-MARKER: a quiet lift with a faint hum."
FRAME_RE = re.compile(r"^frame_t(\d+(?:\.\d+)?)s\.png$")
QUOTA_STDERR = (
    'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED ... Resets in 39m58s.",'
    '"status":"RESOURCE_EXHAUSTED","error_code":429,"retryable":true}\n'
)


# ---------------------------------------------------------------------------
# media and fakes
# ---------------------------------------------------------------------------


def _ffmpeg(out: Path, *args: str) -> Path:
    subprocess.run([FFMPEG, "-v", "error", "-y", *args, str(out)], check=True,
                   capture_output=True, timeout=300)
    return out


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("agy-spec-media")
    return {
        "long_wav": _ffmpeg(d / "long.wav", "-f", "lavfi", "-i",
                            "sine=frequency=330:sample_rate=8000:duration=220",
                            "-ac", "2", "-c:a", "pcm_s16le"),
        "hires_wav": _ffmpeg(d / "hires.wav", "-f", "lavfi", "-i",
                             "sine=frequency=330:sample_rate=96000:duration=3",
                             "-ac", "2", "-c:a", "pcm_s16le"),
        "hd_mp4": _ffmpeg(d / "hd.mp4", "-f", "lavfi", "-i",
                          "testsrc=size=1280x720:rate=5:duration=10",
                          "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=10",
                          "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-shortest"),
        "small_mp4": _ffmpeg(d / "small.mp4", "-f", "lavfi", "-i",
                             "testsrc=size=160x120:rate=5:duration=20",
                             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=20",
                             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                             "-c:a", "aac", "-shortest"),
        "long_mp4": _ffmpeg(d / "long.mp4", "-f", "lavfi", "-i",
                            "testsrc=size=160x120:rate=2:duration=150",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=150",
                            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                            "-g", "4", "-c:a", "aac", "-shortest"),
    }


class FakeAgy:
    """The process seam. Records what agy would have been shown, then answers."""

    def __init__(self, stdout: str = "", stderr: str = "", exit_code: int = 0) -> None:
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code
        self.calls: list[dict[str, Any]] = []

    def run(self, command: Any, *, cwd: Path, stdin_text: str, timeout_sec: int,
            cancel: Any = None) -> CommandOutcome:
        staged = {p.name: p.read_bytes() for p in Path(cwd).iterdir() if p.is_file()}
        self.calls.append({"command": list(command), "cwd": Path(cwd), "stdin": stdin_text,
                           "files": staged, "timeout": timeout_sec})
        return CommandOutcome(exit_code=self.exit_code, stdout=self.stdout,
                              stderr=self.stderr, duration_seconds=1.5)


def _runner(tmp_path: Path, fake: FakeAgy, *, consent: bool = True) -> AgyRunner:
    projects = tmp_path / "projects"
    repo = tmp_path / "repo"
    projects.mkdir(exist_ok=True)
    repo.mkdir(exist_ok=True)
    settings = Settings(project_root=projects, agy_review={
        "executable": sys.executable, "model": "gemini-4-hydrogen-high",
        "timeout_sec": 600, "upload_consent": consent})
    return AgyRunner(ProjectRoot(projects), settings, backend=fake,
                     repository_root=ProjectRoot(repo))


def _snapshot(source: Path, *, mode: str, start: float, duration: float,
              demuxer: str, expected: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "mode": mode, "start_sec": start, "duration_sec": duration, "brief": BRIEF,
        "backend": "agy", "expected_events": expected,
        "target": {"demuxer": demuxer, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
    }


def _run(tmp_path: Path, fake: FakeAgy, source: Path, *, mode: str = "audio", start: float = 0.0,
         duration: float, demuxer: str = "wav",
         expected: list[dict[str, Any]] | None = None, review_id: str = "rev1") -> dict[str, Any]:
    runner = _runner(tmp_path, fake)
    return runner.run(_snapshot(source, mode=mode, start=start, duration=duration,
                                demuxer=demuxer, expected=expected),
                      audio_review_id=review_id, source_path=source)


def _audio_json(**over: Any) -> str:
    body: dict[str, Any] = {
        "sound_events": [{"start_s": 1.0, "end_s": 2.0, "description": "a low hum",
                          "relative_loudness": "quiet"}],
        "artificial_sounds": [{"time_s": 1.5, "description": "hum", "why": "too steady"}],
        "overall_summary": "A hum.",
    }
    body.update(over)
    return json.dumps(body)


def _joint_json(**over: Any) -> str:
    body: dict[str, Any] = json.loads(_audio_json())
    body.update({"picture": [{"start_s": 0.0, "end_s": 1.0, "description": "a test pattern"}],
                 "on_screen_text": [{"time_s": 0.5, "text": "3"}],
                 "sound_picture_links": ["hum matches the lamp"]})
    body.update(over)
    return json.dumps(body)


def _frames(files: dict[str, bytes]) -> dict[str, float]:
    return {n: float(m.group(1)) for n in files if (m := FRAME_RE.match(n))}


def _leaf_strings(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _leaf_strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in _leaf_strings(v)]
    return []


def _png_width(data: bytes) -> int:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(data[16:20], "big")


# ---------------------------------------------------------------------------
# 1. whole-interval audio
# ---------------------------------------------------------------------------


def test_long_clip_is_staged_as_one_wav_covering_the_whole_interval(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["long_wav"], duration=220.0)
    assert len(fake.calls) == 1
    files = fake.calls[0]["files"]
    wavs = [n for n in files if n.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg"))]
    assert len(wavs) == 1, f"expected exactly one audio file, got {sorted(files)}"
    staged = tmp_path / "staged.wav"
    staged.write_bytes(files[wavs[0]])
    with wave.open(str(staged), "rb") as w:
        seconds = w.getnframes() / w.getframerate()
    assert seconds == pytest.approx(220.0, abs=0.1)


def test_audio_subinterval_is_one_wav_of_requested_length(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["long_wav"], start=10.0, duration=200.0)
    files = fake.calls[0]["files"]
    wavs = [n for n in files if n.endswith(".wav")]
    assert len(wavs) == 1
    staged = tmp_path / "s.wav"
    staged.write_bytes(files[wavs[0]])
    with wave.open(str(staged), "rb") as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(200.0, abs=0.1)


def test_wav_keeps_channels_and_caps_sample_rate_at_48k(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["hires_wav"], duration=3.0)
    files = fake.calls[0]["files"]
    name = next(n for n in files if n.endswith(".wav"))
    (tmp_path / "h.wav").write_bytes(files[name])
    with wave.open(str(tmp_path / "h.wav"), "rb") as w:
        assert w.getframerate() == 48000
        assert w.getnchannels() == 2
        assert w.getsampwidth() == 2  # PCM


def test_audio_below_cap_keeps_source_sample_rate(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["long_wav"], duration=5.0)
    files = fake.calls[0]["files"]
    name = next(n for n in files if n.endswith(".wav"))
    (tmp_path / "l.wav").write_bytes(files[name])
    with wave.open(str(tmp_path / "l.wav"), "rb") as w:
        assert w.getframerate() == 8000


# ---------------------------------------------------------------------------
# 2. frames
# ---------------------------------------------------------------------------


def test_joint_short_clip_has_one_frame_per_second_at_mid_second_and_max_640_wide(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_joint_json())
    _run(tmp_path, fake, media["hd_mp4"], mode="joint", duration=10.0, demuxer=MP4_DEMUXER)
    files = fake.calls[0]["files"]
    frames = _frames(files)
    assert sorted(frames.values()) == pytest.approx([i + 0.5 for i in range(10)], abs=0.06)
    for name in frames:
        assert _png_width(files[name]) <= 640
    assert max(_png_width(files[n]) for n in frames) == 640  # scaled down from 1280
    assert "prompt.md" in files


def test_joint_frames_never_upscale_small_sources(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_joint_json())
    _run(tmp_path, fake, media["small_mp4"], mode="joint", duration=3.0, demuxer=MP4_DEMUXER)
    files = fake.calls[0]["files"]
    assert {_png_width(files[n]) for n in _frames(files)} == {160}


def test_joint_frame_times_are_in_clip_time_not_target_time(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_joint_json())
    _run(tmp_path, fake, media["small_mp4"], mode="joint", start=5.0, duration=4.0,
         demuxer=MP4_DEMUXER)
    frames = _frames(fake.calls[0]["files"])
    assert sorted(frames.values()) == pytest.approx([0.5, 1.5, 2.5, 3.5], abs=0.06)


def test_joint_long_clip_is_capped_at_120_evenly_spread_frames(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_joint_json())
    _run(tmp_path, fake, media["long_mp4"], mode="joint", duration=150.0, demuxer=MP4_DEMUXER)
    files = fake.calls[0]["files"]
    times = sorted(_frames(files).values())
    assert 2 <= len(times) <= 120
    assert len(times) == 120  # "at most 120": the natural plan for 150 s fills the cap
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert max(gaps) - min(gaps) <= 0.25  # even spread (names carry 0.1 s resolution)
    assert times[0] < 1.5 and times[-1] > 148.0  # spans the whole clip
    assert all(_png_width(files[n]) <= 640 for n in _frames(files))


def test_audio_mode_stages_no_frames(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["hd_mp4"], mode="audio", duration=10.0, demuxer=MP4_DEMUXER)
    files = fake.calls[0]["files"]
    assert not [n for n in files if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    assert "prompt.md" in files


# ---------------------------------------------------------------------------
# invocation, prompt, containment
# ---------------------------------------------------------------------------


def test_invocation_is_an_argument_list_with_sandbox_and_prompt_on_stdin(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["long_wav"], duration=5.0)
    call = fake.calls[0]
    command = call["command"]
    assert isinstance(command, list) and all(isinstance(c, str) for c in command)
    assert Path(command[0]) == Path(sys.executable).resolve() or Path(command[0]).name
    assert "--sandbox" in command and "--disable-slash-commands" in command
    assert "gemini-4-hydrogen-high" in command
    assert "--log-file" in command
    log = Path(command[command.index("--log-file") + 1])
    assert call["cwd"] in log.parents or log.parent == call["cwd"]  # log inside staging dir
    assert call["timeout"] == 600
    assert call["stdin"] == call["files"]["prompt.md"].decode("utf-8")


def test_prompt_carries_the_brief_verbatim_and_forbids_file_changes(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_joint_json())
    _run(tmp_path, fake, media["small_mp4"], mode="joint", duration=3.0, demuxer=MP4_DEMUXER)
    prompt = fake.calls[0]["stdin"]
    assert BRIEF in prompt
    assert "do not modify or create files" in prompt.lower()
    for name in _frames(fake.calls[0]["files"]):
        assert name in prompt  # says which file covers which time


def test_audio_prompt_omits_the_picture_keys(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    _run(tmp_path, fake, media["long_wav"], duration=5.0)
    prompt = fake.calls[0]["stdin"]
    assert "sound_events" in prompt
    assert "on_screen_text" not in prompt and "sound_picture_links" not in prompt


def test_joint_prompt_asks_for_all_six_keys(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_joint_json())
    _run(tmp_path, fake, media["small_mp4"], mode="joint", duration=3.0, demuxer=MP4_DEMUXER)
    prompt = fake.calls[0]["stdin"]
    for key in ("sound_events", "picture", "on_screen_text", "sound_picture_links",
                "artificial_sounds", "overall_summary"):
        assert key in prompt


def test_no_consent_means_agy_is_never_run(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    runner = _runner(tmp_path, fake, consent=False)
    snapshot = _snapshot(media["long_wav"], mode="audio", start=0.0, duration=5.0, demuxer="wav")
    with pytest.raises((JobError, AgyRunFailure)):
        runner.run(snapshot, audio_review_id="rev1", source_path=media["long_wav"])
    assert fake.calls == []


def test_interval_over_30_minutes_is_refused_with_a_typed_error(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout=_audio_json())
    runner = _runner(tmp_path, fake)
    snapshot = _snapshot(media["long_wav"], mode="audio", start=0.0, duration=1801.0,
                         demuxer="wav")
    with pytest.raises((JobError, AgyRunFailure)) as info:
        runner.run(snapshot, audio_review_id="rev1", source_path=media["long_wav"])
    error = info.value.error if isinstance(info.value, AgyRunFailure) else info.value
    assert isinstance(error, JobError)
    assert fake.calls == []


# ---------------------------------------------------------------------------
# 3. times
# ---------------------------------------------------------------------------


def test_clip_times_are_converted_to_target_time_by_adding_start(
        tmp_path: Path, media: dict[str, Path]) -> None:
    stdout = _joint_json(
        sound_events=[{"start_s": 1.0, "end_s": 2.0, "description": "hum", "relative_loudness": 0.4}],
        picture=[{"start_s": 2.0, "end_s": 3.0, "description": "door"}],
        on_screen_text=[{"time_s": 3.5, "text": "3"}],
        artificial_sounds=[{"time_s": 4.0, "description": "beep", "why": "synthetic"}])
    record = _run(tmp_path, FakeAgy(stdout=stdout), media["small_mp4"], mode="joint",
                  start=5.0, duration=10.0, demuxer=MP4_DEMUXER)
    assert record["status"] == "completed"
    event = record["sound_events"][0]
    assert (event["start_s"], event["end_s"]) == (6.0, 7.0)
    assert (record["picture"][0]["start_s"], record["picture"][0]["end_s"]) == (7.0, 8.0)
    assert record["on_screen_text"][0]["time_s"] == 8.5
    assert record["artificial_sounds"][0]["time_s"] == 9.0
    assert not any("outside" in k for k in event)


def _flag(row: dict[str, Any]) -> bool:
    return any("outside" in key and value is True for key, value in row.items())


def test_out_of_interval_times_are_kept_and_flagged(
        tmp_path: Path, media: dict[str, Path]) -> None:
    stdout = _audio_json(
        sound_events=[
            {"start_s": 1.0, "end_s": 2.0, "description": "inside", "relative_loudness": "q"},
            {"start_s": 9.0, "end_s": 14.0, "description": "runs past the end",
             "relative_loudness": "q"},
            {"start_s": 20.0, "end_s": 21.0, "description": "wholly outside",
             "relative_loudness": "q"},
        ])
    record = _run(tmp_path, FakeAgy(stdout=stdout), media["long_wav"], start=5.0, duration=10.0)
    assert record["status"] == "completed"
    events = record["sound_events"]
    assert len(events) == 3  # kept, never dropped
    assert not _flag(events[0])
    assert _flag(events[1]) and _flag(events[2])
    assert (events[2]["start_s"], events[2]["end_s"]) == (25.0, 26.0)


# ---------------------------------------------------------------------------
# 4. parsing
# ---------------------------------------------------------------------------


def test_json_wrapped_in_extra_text_still_parses(tmp_path: Path, media: dict[str, Path]) -> None:
    stdout = "Sure! Here is the review {not json}:\n```json\n" + _audio_json() + "\n```\nHope it helps."
    record = _run(tmp_path, FakeAgy(stdout=stdout), media["long_wav"], duration=10.0)
    assert record["status"] == "completed"
    assert record["sound_events"][0]["description"] == "a low hum"


@pytest.mark.parametrize("stdout", [
    "I could not hear anything useful.",
    '{"sound_events": "nope"}',
    '{"sound_events": [',
    "",
])
def test_invalid_output_yields_unparsed_record_not_an_exception(
        tmp_path: Path, media: dict[str, Path], stdout: str) -> None:
    record = _run(tmp_path, FakeAgy(stdout=stdout), media["long_wav"], duration=10.0)
    assert record["status"] == "unparsed"
    if stdout:
        assert stdout in _leaf_strings(record)


def test_unparsed_raw_text_is_bounded(tmp_path: Path, media: dict[str, Path]) -> None:
    huge = "x" * (6 * 1024 * 1024)
    record = _run(tmp_path, FakeAgy(stdout=huge), media["long_wav"], duration=10.0)
    assert record["status"] == "unparsed"
    assert len(json.dumps(record)) < len(huge)


# ---------------------------------------------------------------------------
# 5. quota
# ---------------------------------------------------------------------------


def test_quota_exit_is_typed_retryable_carries_reset_and_never_reruns(
        tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout="", stderr=QUOTA_STDERR, exit_code=3)
    with pytest.raises(AgyRunFailure) as info:
        _run(tmp_path, fake, media["long_wav"], duration=10.0)
    error = info.value.error
    assert error.retryable is True
    assert "39m58s" in error.message
    errors = info.value.report["errors"]
    assert errors and errors[0].get("code") == "review_backend_quota_exhausted"
    assert errors[0]["retryable"] is True
    assert "39m58s" in json.dumps(errors[0])
    assert len(fake.calls) == 1  # no silent second attempt, on any backend


def test_non_quota_failure_is_not_labelled_quota(tmp_path: Path, media: dict[str, Path]) -> None:
    fake = FakeAgy(stdout="", stderr="boom", exit_code=1)
    with pytest.raises(AgyRunFailure) as info:
        _run(tmp_path, fake, media["long_wav"], duration=10.0)
    assert "quota" not in json.dumps(info.value.report["errors"]).lower()
    assert len(fake.calls) == 1


# ---------------------------------------------------------------------------
# 9. trust labels on the record
# ---------------------------------------------------------------------------


def test_record_carries_trust_labels_and_policy(tmp_path: Path, media: dict[str, Path]) -> None:
    record = _run(tmp_path, FakeAgy(stdout=_joint_json()), media["small_mp4"], mode="joint",
                  duration=5.0, demuxer=MP4_DEMUXER)
    # spec ambiguous: the brief says "reliability: {...}" per field; the natural reading is a
    # top-level `reliability` mapping keyed by result field.
    rel = record["reliability"]
    assert rel["sound_events"] == {"timing": "high", "identity": "verify"}
    assert rel["artificial_sounds"] == "high"
    assert rel["picture"] == "verify"
    assert rel["on_screen_text"] == "verify"
    assert rel["sound_picture_links"] == "verify"
    assert isinstance(record["policy"], str) and record["policy"].strip()
    assert "numbers" in json.dumps(record).lower()  # text/number-first note present


# ---------------------------------------------------------------------------
# 10. expected-events comparison (record + pure function)
# ---------------------------------------------------------------------------


def _heard(start: float, end: float, text: str = "a sound") -> dict[str, Any]:
    return {"start_s": start, "end_s": end, "description": text, "relative_loudness": "q"}


def _exp(label: str, start: float, end: float | None = None) -> dict[str, Any]:
    return {"label": label, "start_sec": start, "end_sec": end}


def _groups(c: dict[str, Any]) -> list[dict[str, Any]]:
    """expected_not_heard is grouped by label stem with a count and times.

    spec ambiguous: the group's key names are not fixed by the rule text; stem / count /
    times are read from the natural key names.
    """
    return c["expected_not_heard"]


def _stem(g: dict[str, Any]) -> str:
    return next(g[k] for k in ("label_stem", "stem", "label") if k in g)


def _times(g: dict[str, Any]) -> list[float]:
    return next(g[k] for k in ("times_sec", "times", "start_secs") if k in g)


def test_comparison_classifies_matched_heard_not_expected_expected_not_heard() -> None:
    c = compare_expected_events(
        [_heard(10.0, 11.0, "knock"), _heard(40.0, 41.0, "rumble")],
        [_exp("door knock", 10.0, 11.0), _exp("phone ring", 70.0, 71.0)])
    assert c is not None
    assert [m["expected_label"] for m in c["matched"]] == ["door knock"]
    assert c["matched"][0]["agy_description"] == "knock"  # pairs label with agy's description
    assert [e["description"] for e in c["heard_not_expected"]] == ["rumble"]
    assert c["matched_count"] == 1
    groups = _groups(c)
    assert [_stem(g) for g in groups] == ["phone ring"]
    assert groups[0]["count"] == 1 and _times(groups[0]) == [70.0]


@pytest.mark.parametrize("exp_start,exp_end,matches", [
    (11.25, 12.0, True),    # exactly 0.25 s after the heard end
    (11.5, 12.0, False),
    (8.0, 9.75, True),      # exactly 0.25 s before the heard start
    (8.0, 9.5, False),
])
def test_tolerance_is_025s_at_each_edge(exp_start: float, exp_end: float, matches: bool) -> None:
    c = compare_expected_events([_heard(10.0, 11.0)], [_exp("x", exp_start, exp_end)])
    assert c is not None
    assert bool(c["matched"]) is matches
    assert bool(c["expected_not_heard"]) is (not matches)
    assert bool(c["heard_not_expected"]) is (not matches)


def test_heard_point_is_treated_as_a_035s_span() -> None:
    # span 10.0..10.35 overlaps an expected 10.5.. once 0.25 s tolerance applies;
    # a zero-width point (10.0 + 0.25 < 10.5) would not.
    c = compare_expected_events([_heard(10.0, 10.0)], [_exp("x", 10.5, 12.0)])
    assert c is not None and len(c["matched"]) == 1
    c = compare_expected_events([_heard(10.0, 10.0)], [_exp("x", 10.75, 12.0)])
    assert c is not None and c["matched"] == []


def test_expected_point_is_treated_as_a_035s_span() -> None:
    c = compare_expected_events([_heard(10.5, 11.0)], [_exp("x", 10.0)])  # no end_sec
    assert c is not None and len(c["matched"]) == 1
    c = compare_expected_events([_heard(10.7, 11.0)], [_exp("x", 10.0)])
    assert c is not None and c["matched"] == []


def test_unmatched_screaming_event_is_flagged_possible_invented_voice() -> None:
    c = compare_expected_events(
        [_heard(50.0, 53.0, "panicked human screaming"), _heard(10.0, 11.0, "knock")],
        [_exp("door knock", 10.0, 11.0)])
    assert c is not None
    assert [e["description"] for e in c["possible_invented_voice"]] == ["panicked human screaming"]


def test_screaming_matching_a_non_voice_expected_label_is_still_flagged() -> None:
    c = compare_expected_events(
        [_heard(50.0, 53.0, "panicked human screaming")],
        [_exp("rising mechanical whine", 50.0, 53.0)])
    assert c is not None
    assert len(c["matched"]) == 1  # it does match in time ...
    assert [e["description"] for e in c["possible_invented_voice"]] == [
        "panicked human screaming"]  # ... but a planned whine does not explain a scream


def test_voice_event_matching_a_voice_like_expected_label_is_not_flagged() -> None:
    c = compare_expected_events(
        [_heard(50.0, 53.0, "panicked human screaming")],
        [_exp("close_breath_x", 50.0, 53.0)])
    assert c is not None
    assert len(c["matched"]) == 1
    assert c["possible_invented_voice"] == []


def test_voice_event_in_a_non_voice_planned_bed_is_still_flagged() -> None:
    c = compare_expected_events(
        [_heard(5.0, 5.5, "a scream")],
        [_exp("shaft_bed", 0.0, 14.0), _exp("rattle_1", 5.1)])
    assert c is not None
    assert len(c["possible_invented_voice"]) == 1


def test_bed_does_not_swallow_short_heard_events_inside_it() -> None:
    c = compare_expected_events([_heard(5.0, 5.5, "a click")], [_exp("motor_bed", 0.0, 14.0)])
    assert c is not None
    assert c["matched"] == [] and c["matched_count"] == 0
    assert [e["description"] for e in c["heard_not_expected"]] == ["a click"]
    assert [_stem(g) for g in _groups(c)] == ["motor_bed"]


def test_short_heard_event_in_a_bed_is_matched_by_a_point_cue_instead() -> None:
    c = compare_expected_events(
        [_heard(5.0, 5.5, "a click")],
        [_exp("motor_bed", 0.0, 14.0), _exp("click_1", 5.2)])
    assert c is not None
    assert [m["expected_label"] for m in c["matched"]] == ["click_1"]
    assert c["heard_not_expected"] == []


def test_long_heard_span_does_not_hear_short_expected_events_inside_it() -> None:
    c = compare_expected_events(
        [_heard(20.0, 30.0, "continuous roar")],
        [_exp("rattle_1", 23.0), _exp("rattle_2", 25.0)])
    assert c is not None
    assert c["matched"] == [] and c["heard_not_expected"] == [
        _heard(20.0, 30.0, "continuous roar")] or len(c["heard_not_expected"]) == 1
    assert c["matched_count"] == 0
    assert sum(g["count"] for g in _groups(c)) == 2


def test_point_cue_near_a_long_heard_onset_is_matched() -> None:
    c = compare_expected_events(
        [_heard(20.0, 30.0, "continuous roar")],
        [_exp("rattle_1", 20.3), _exp("rattle_2", 23.0)])
    assert c is not None
    assert [m["expected_label"] for m in c["matched"]] == ["rattle_1"]
    groups = _groups(c)
    assert len(groups) == 1 and groups[0]["count"] == 1 and _times(groups[0]) == [23.0]
    assert c["heard_not_expected"] == []


def test_sustained_heard_event_inside_a_bed_is_matched_to_the_bed() -> None:
    c = compare_expected_events(
        [_heard(4.0, 9.0, "steady drone")], [_exp("motor_bed", 0.0, 14.0)])
    assert c is not None
    assert [m["expected_label"] for m in c["matched"]] == ["motor_bed"]
    assert c["heard_not_expected"] == [] and c["expected_not_heard"] == []


@pytest.mark.parametrize("heard_start,matches", [(1.0, True), (0.0, True), (-0.5, True),
                                                  (1.25, False)])
def test_bed_is_matched_by_a_heard_onset_within_one_second(
        heard_start: float, matches: bool) -> None:
    # a short (point-like) heard event, so only the onset rule can match the bed
    start = 10.0 + heard_start
    c = compare_expected_events([_heard(start, start + 0.5, "thud")],
                                [_exp("motor_bed", 10.0, 24.0)])
    assert c is not None
    assert bool(c["matched"]) is matches


def test_matched_lists_one_closest_onset_match_per_expected_event() -> None:
    c = compare_expected_events(
        [_heard(10.0, 10.5, "far"), _heard(10.2, 10.5, "near"), _heard(10.1, 10.5, "mid")],
        [_exp("cue_1", 10.25), _exp("cue_2", 40.0)])
    assert c is not None
    assert c["matched_count"] == 1 and len(c["matched"]) == 1
    m = c["matched"][0]
    assert m["expected_label"] == "cue_1" and m["agy_description"] == "near"
    assert m["expected_start_sec"] == 10.25 and m["agy_start_sec"] == 10.2
    # the other heard events matched an expected event, so they are not "unexpected"
    assert c["heard_not_expected"] == []


def test_matched_count_counts_expected_events_matched() -> None:
    c = compare_expected_events(
        [_heard(1.0, 1.2, "a"), _heard(5.0, 5.2, "b"), _heard(9.0, 9.2, "c")],
        [_exp("x_1", 1.0), _exp("x_2", 5.0), _exp("x_3", 30.0)])
    assert c is not None
    assert c["matched_count"] == 2 == len(c["matched"])


def test_unmatched_expected_events_are_grouped_by_label_stem() -> None:
    c = compare_expected_events(
        [_heard(50.0, 50.2, "thud")],
        [_exp(f"rattle_{i}", float(i)) for i in range(1, 6)] + [_exp("knock_1", 60.0)])
    assert c is not None
    groups = {_stem(g): g for g in _groups(c)}
    assert set(groups) == {"rattle", "knock"}
    assert groups["rattle"]["count"] == 5
    assert sorted(_times(groups["rattle"])) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert groups["knock"]["count"] == 1


@pytest.mark.parametrize("text", [
    "a scream", "shouting", "a voice", "speech", "someone speaking", "a whisper",
    "crying", "a moan", "laughing", "heavy breathing", "a grunt", "a gasp", "a sob"])
def test_each_voice_word_is_recognised(text: str) -> None:
    c = compare_expected_events([_heard(50.0, 51.0, text)], [_exp("far away", 5.0, 6.0)])
    assert c is not None and len(c["possible_invented_voice"]) == 1


def test_non_voice_unmatched_event_is_not_flagged() -> None:
    c = compare_expected_events([_heard(50.0, 51.0, "metal clank")], [_exp("far away", 5.0, 6.0)])
    assert c is not None and c["possible_invented_voice"] == []


def test_record_comparison_is_null_with_reason_without_expected_events(
        tmp_path: Path, media: dict[str, Path]) -> None:
    record = _run(tmp_path, FakeAgy(stdout=_audio_json()), media["long_wav"], duration=10.0)
    assert record["comparison"] is None
    # spec ambiguous: "says why" -- the key name is not fixed; `comparison_reason` is the natural one.
    assert isinstance(record["comparison_reason"], str) and record["comparison_reason"].strip()


def test_record_comparison_runs_in_target_time(tmp_path: Path, media: dict[str, Path]) -> None:
    # agy answers in clip time (1.0-2.0 s); with start_sec=100 that is 101-102 in target time,
    # which the caller's expected events (target time) must be compared against.
    stdout = _audio_json(sound_events=[
        {"start_s": 1.0, "end_s": 2.0, "description": "knock", "relative_loudness": "q"}])
    record = _run(tmp_path, FakeAgy(stdout=stdout), media["long_wav"], start=100.0, duration=10.0,
                  expected=[_exp("door knock", 101.0, 102.0), _exp("late bell", 105.0, 106.0)])
    comparison = record["comparison"]
    assert [m["expected_label"] for m in comparison["matched"]] == ["door knock"]
    assert [_stem(g) for g in comparison["expected_not_heard"]] == ["late bell"]
    assert comparison["heard_not_expected"] == []
    assert record["comparison_reason"] is None or not record["comparison_reason"]
