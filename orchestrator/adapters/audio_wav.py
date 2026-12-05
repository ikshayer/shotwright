"""Strict RIFF/WAVE integrity inspection shared by local audio services."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from orchestrator.platform.errors import JobError, JobErrorKind

_RIFF = b"RIFF"
_WAVE = b"WAVE"
_FMT = b"fmt "
_DATA = b"data"
_PCM = 1
_EXTENSIBLE = 0xFFFE
_PCM_SUBFORMAT = bytes.fromhex("0100000000001000800000aa00389b71")


@dataclass(frozen=True)
class WavInfo:
    samplerate: int
    channels: int
    bits: int
    frames: int
    duration_sec: float


def inspect_audio_wav(path: Path, *, max_bytes: int) -> WavInfo:
    """Validate RIFF chunk bounds, PCM format, frame alignment, and configured size."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    try:
        size = path.stat().st_size
        if size > max_bytes:
            raise _corrupt("WAV exceeds max_bytes")
        if size < 12:
            raise _corrupt("WAV header is truncated")
        with path.open("rb") as stream:
            header = stream.read(12)
            if len(header) != 12:
                raise _corrupt("WAV header is truncated")
            riff, declared_size, wave = struct.unpack("<4sI4s", header)
            if riff != _RIFF or wave != _WAVE:
                raise _corrupt("file is not RIFF/WAVE")
            if declared_size != size - 8:
                raise _corrupt("RIFF size does not match file length")
            fmt: tuple[int, int, int, int, int] | None = None
            data_size: int | None = None
            offset = 12
            while offset < size:
                stream.seek(offset)
                chunk_header = stream.read(8)
                if len(chunk_header) != 8:
                    raise _corrupt("WAV chunk header is truncated")
                chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
                payload_offset = offset + 8
                payload_end = payload_offset + chunk_size
                padded_end = payload_end + (chunk_size & 1)
                if payload_end > size or padded_end > size:
                    raise _corrupt("WAV chunk exceeds file length")
                if chunk_id == _FMT:
                    if fmt is not None or chunk_size < 16:
                        raise _corrupt("WAV format chunk is missing, duplicated, or truncated")
                    stream.seek(payload_offset)
                    raw_fmt = stream.read(min(chunk_size, 64))
                    fmt = _parse_fmt(raw_fmt, chunk_size)
                elif chunk_id == _DATA:
                    if data_size is not None:
                        raise _corrupt("WAV contains multiple data chunks")
                    data_size = chunk_size
                offset = padded_end
            if offset != size:
                raise _corrupt("WAV chunks do not match file length")
    except JobError:
        raise
    except OSError:
        raise _corrupt("WAV cannot be read") from None
    if fmt is None or data_size is None:
        raise _corrupt("WAV lacks a format or data chunk")
    encoding, channels, samplerate, byte_rate, block_align, bits = fmt
    if encoding != _PCM or channels not in (1, 2) or bits not in (16, 24):
        raise _corrupt("WAV must be mono or stereo 16-bit or 24-bit integer PCM")
    if samplerate <= 0 or block_align != channels * bits // 8 or byte_rate != samplerate * block_align:
        raise _corrupt("WAV sample layout is inconsistent")
    if data_size <= 0 or data_size % block_align:
        raise _corrupt("WAV data length is not a whole number of frames")
    frames = data_size // block_align
    return WavInfo(samplerate, channels, bits, frames, frames / samplerate)


def _parse_fmt(data: bytes, chunk_size: int) -> tuple[int, int, int, int, int, int]:
    if len(data) < 16:
        raise _corrupt("WAV format chunk is truncated")
    encoding, channels, samplerate, byte_rate, block_align, bits = struct.unpack("<HHIIHH", data[:16])
    if encoding == _EXTENSIBLE:
        if chunk_size < 40 or len(data) < 40:
            raise _corrupt("WAV extensible format chunk is truncated")
        extension_size = struct.unpack("<H", data[16:18])[0]
        valid_bits = struct.unpack("<H", data[18:20])[0]
        subformat = data[24:40]
        if extension_size < 22 or subformat != _PCM_SUBFORMAT or valid_bits != bits:
            raise _corrupt("WAV extensible format is not integer PCM")
        encoding = _PCM
    return encoding, channels, samplerate, byte_rate, block_align, bits


def _corrupt(message: str) -> JobError:
    return JobError(JobErrorKind.CORRUPT_ARTIFACT, message)
