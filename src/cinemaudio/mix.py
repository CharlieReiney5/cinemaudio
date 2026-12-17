"""Mix: join the rendered lines with natural pauses and master to MP3 (SND-4, OUT-1).

Pauses come from the source: a short gap between lines in the same paragraph, a
longer one at a paragraph break. The joined dialogue is also kept as a WAV stem for
the Phase 2 mixer, which will lay music and effects under it. The MP3 is normalized
to the target loudness and true-peak ceiling. Like rendering, the mix is skipped
when its inputs hash to the same key as last time.
"""

import itertools
from pathlib import Path

from cinemaudio.audio import AudioClip, AudioError, join, master_mp3, read_wav, silence, write_wav
from cinemaudio.cache import content_key
from cinemaudio.config import MixSection
from cinemaudio.ingest import SourceChapter
from cinemaudio.render import RenderedLine
from cinemaudio.schemas import Script
from cinemaudio.schemas._base import StrictModel

MIX_VERSION = "1"
LEAD_IN_MS = 300
TAIL_MS = 800


class MixResult(StrictModel):
    """The finished files, relative to the project folder."""

    key: str
    mp3: str
    dialogue_stem: str
    duration_ms: int


def pauses(script: Script, chapter: SourceChapter, settings: MixSection) -> list[int]:
    """Work out the silence after each line from the paragraph structure of the source."""
    paragraphs = [
        chapter.paragraph_at(line.source.start) if line.source else -1 for line in script.lines()
    ]
    gaps = [
        settings.line_gap_ms if here == following else settings.paragraph_gap_ms
        for here, following in itertools.pairwise(paragraphs)
    ]
    return [*gaps, TAIL_MS] if paragraphs else []


def mix(
    renders: list[RenderedLine],
    gaps: list[int],
    settings: MixSection,
    root: Path,
    out_dir: Path,
    name: str,
) -> tuple[MixResult, bool]:
    """Build the dialogue stem and the mastered MP3.

    Returns the result and whether an identical earlier mix was reused.
    """
    key = content_key(MIX_VERSION, [r.key for r in renders], gaps, settings, LEAD_IN_MS)
    manifest = out_dir / "mix.json"
    mp3 = out_dir / f"{name}.mp3"
    if manifest.exists() and mp3.exists():
        previous = MixResult.model_validate_json(manifest.read_text(encoding="utf-8"))
        if previous.key == key:
            return previous, True

    if not renders:
        raise AudioError("there are no rendered lines to mix")
    clips = [read_wav(root / r.path) for r in renders]
    rate = clips[0].sample_rate
    lead = AudioClip(silence(LEAD_IN_MS, rate), rate)
    dialogue = join([(lead, 0), *zip(clips, gaps, strict=True)])
    stem = out_dir / "dialogue.wav"
    write_wav(stem, dialogue)
    master_mp3(
        stem,
        mp3,
        target_lufs=settings.target_lufs,
        true_peak_db=settings.true_peak_db,
        bitrate=settings.bitrate,
    )
    result = MixResult(
        key=key,
        mp3=mp3.relative_to(root).as_posix(),
        dialogue_stem=stem.relative_to(root).as_posix(),
        duration_ms=dialogue.duration_ms,
    )
    manifest.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result, False
