"""A fake voice for tests and quick dry runs: a short tone per line, no model needed.

Each voice gets its own pitch and every line's length follows its text, so the mix,
caching and loudness code see realistic-looking input without a 300 MB download.
"""

import array
import math
import sys
import zlib
from collections.abc import Sequence

from cinemaudio.audio import AudioClip
from cinemaudio.providers.base import VOICES, ProviderContext, VoiceInfo
from cinemaudio.providers.kokoro import ENGLISH_VOICES

SAMPLE_RATE = 24_000
MS_PER_CHAR = 12
AMPLITUDE = 0.3


class FakeVoice:
    """Deterministic tones that stand in for speech."""

    name = "fake"

    def __init__(self, voices: Sequence[VoiceInfo] = ENGLISH_VOICES) -> None:
        self._voices = tuple(voices)
        self.calls: list[tuple[str, str]] = []

    def fingerprint(self) -> str:
        """Identity for cache keys."""
        return "fake-voice/1"

    def voices(self) -> Sequence[VoiceInfo]:
        """Mirror Kokoro's English voices, so one config works with either."""
        return self._voices

    def synthesize(self, text: str, voice: str, *, speed: float = 1.0) -> AudioClip:
        """Make a tone whose pitch identifies the voice and whose length follows the text."""
        self.calls.append((voice, text))
        pitch = 180 + zlib.crc32(voice.encode()) % 220
        frames = int(SAMPLE_RATE * (len(text) * MS_PER_CHAR + 120) / 1000 / speed)
        peak = AMPLITUDE * 32767
        samples = array.array(
            "h",
            (
                int(peak * math.sin(2 * math.pi * pitch * i / SAMPLE_RATE) * _envelope(i, frames))
                for i in range(frames)
            ),
        )
        if sys.byteorder == "big":  # pragma: no cover - WAV is little-endian
            samples.byteswap()
        return AudioClip(samples.tobytes(), SAMPLE_RATE)


def _envelope(i: int, frames: int, fade: int = 240) -> float:
    """Short fade in and out so lines don't click."""
    return min(1.0, i / fade, (frames - i) / fade)


@VOICES.register("fake")
def _create(context: ProviderContext) -> FakeVoice:
    return FakeVoice()
