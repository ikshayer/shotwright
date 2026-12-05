"""Untrusted Freesound originals reach FFmpeg only through a demuxer named from magic bytes."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.freesound import _input_demuxer


@pytest.mark.parametrize(("head", "demuxer"), [
    (b"RIFF\x00\x00\x00\x00WAVE", "wav"),
    (b"RF64\x00\x00\x00\x00WAVE", "wav"),
    (b"FORM\x00\x00\x00\x00AIFF", "aiff"),
    (b"FORM\x00\x00\x00\x00AIFC", "aiff"),
    (b"fLaC\x00\x00\x00\x22", "flac"),
    (b"OggS\x00\x02", "ogg"),
    (b"ID3\x04\x00", "mp3"),
    (b"\xff\xfb\x90\x00", "mp3"),
    (b"\x00\x00\x00\x20ftypM4A ", "mov"),
])
def test_known_containers_name_their_demuxer(tmp_path: Path, head: bytes, demuxer: str) -> None:
    source = tmp_path / "original"
    source.write_bytes(head + b"\x00" * 32)
    assert _input_demuxer(source) == demuxer


@pytest.mark.parametrize("body", [
    b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n",
    b"ffconcat version 1.0\nfile '/etc/passwd'\n",
    b"",
    b"RIFF\x00\x00\x00\x00AVI ",
])
def test_playlists_and_unknown_containers_are_refused(tmp_path: Path, body: bytes) -> None:
    source = tmp_path / "original.wav"
    source.write_bytes(body)
    with pytest.raises(JobError) as caught:
        _input_demuxer(source)
    assert caught.value.kind is JobErrorKind.CORRUPT_ARTIFACT
