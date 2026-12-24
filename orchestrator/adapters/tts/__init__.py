"""Text-to-speech adapter: IndexTTS-2 (GPU)."""

from .core import (
    IndexTts2Request,
    TtsRequestError,
    TtsResult,
    TtsSetupError,
)
from .indextts2 import IndexTTS2Adapter

__all__ = [
    "IndexTTS2Adapter", "IndexTts2Request",
    "TtsRequestError", "TtsResult", "TtsSetupError",
]
