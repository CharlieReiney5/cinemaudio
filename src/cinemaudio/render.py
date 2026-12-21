"""Render every script line to speech, cached by content hash (PIPE-3).

A line's cache key is its text, voice, speed and the provider's fingerprint. Edit
one line, or recast one character, and only those lines are re-rendered.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cinemaudio.audio import wav_duration_ms, write_wav
from cinemaudio.cache import ContentCache, content_key
from cinemaudio.casting import Casting
from cinemaudio.providers import VoiceProvider
from cinemaudio.schemas import Script
from cinemaudio.schemas._base import Id, StrictModel

RENDER_VERSION = "1"


class RenderedLine(StrictModel):
    """One line's audio file (relative to the project folder) and its length."""

    line_id: Id
    path: str
    duration_ms: int
    key: str


@dataclass(frozen=True, slots=True)
class RenderStats:
    """How many lines were synthesized vs. taken from the cache."""

    rendered: int
    reused: int


def render_key(voice: VoiceProvider, voice_id: str, text: str, speed: float) -> str:
    """Compute the cache key for one line of speech."""
    return content_key(RENDER_VERSION, voice.fingerprint(), voice_id, text, speed)


def render_script(
    script: Script,
    casting: Casting,
    voice: VoiceProvider,
    cache: ContentCache,
    root: Path,
    *,
    speed: float = 1.0,
    on_line: Callable[[int, int, bool], None] | None = None,
) -> tuple[list[RenderedLine], RenderStats]:
    """Render each line, reusing cached audio; returns the lines and the counts."""
    lines = list(script.lines())
    rendered: list[RenderedLine] = []
    fresh = 0
    for index, line in enumerate(lines, start=1):
        voice_id = casting.voices[line.speaker].voice
        key = render_key(voice, voice_id, line.text, speed)
        path = cache.path("render", key, ".wav")
        reused = path.exists()
        if reused:  # only the header: a cached book shouldn't be read twice to resume
            duration = wav_duration_ms(path)
        else:
            clip = voice.synthesize(line.text, voice_id, speed=speed)
            tmp = path.with_name(f".{path.name}.tmp")
            write_wav(tmp, clip)
            tmp.replace(path)  # atomic: a crash never leaves a half-written line
            duration, fresh = clip.duration_ms, fresh + 1
        rendered.append(
            RenderedLine(
                line_id=line.id,
                path=path.relative_to(root).as_posix(),
                duration_ms=duration,
                key=key,
            )
        )
        if on_line:
            on_line(index, len(lines), reused)
    return rendered, RenderStats(rendered=fresh, reused=len(lines) - fresh)
