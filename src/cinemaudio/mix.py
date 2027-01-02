"""Mix: join the rendered lines with natural pauses and master to MP3 (SND-4, OUT-1).

Pauses come from the source: a short gap between lines in the same paragraph, a
longer one at a paragraph break. The joined dialogue is kept as a WAV stem. When the
cue sheet has cues, the sound mixer (:mod:`cinemaudio.sound.mixer`) lays music and
effects under it and writes the stems; otherwise the dialogue alone is mastered.
The MP3 is normalized to the target loudness and true-peak ceiling. Like
rendering, the mix is skipped when its inputs hash to the same key as last time.
"""

import itertools
import shutil
from pathlib import Path

from pydantic import Field, ValidationError

from cinemaudio.audio import AudioClip, AudioError, join, master_mp3, read_wav, silence, write_wav
from cinemaudio.cache import content_key, write_atomic
from cinemaudio.config import MixSection
from cinemaudio.ingest import SourceChapter
from cinemaudio.render import RenderedLine
from cinemaudio.schemas import CueSheet, Script
from cinemaudio.schemas._base import StrictModel
from cinemaudio.sound.mixer import MIXER_VERSION, mix_to_files
from cinemaudio.sound.timeline import Timeline

MIX_VERSION = "2"
LEAD_IN_MS = 300
TAIL_MS = 800


class MixResult(StrictModel):
    """The finished files, relative to the project folder."""

    key: str
    mp3: str
    dialogue_stem: str
    duration_ms: int
    cues: int = 0
    stems: dict[str, str] = Field(default_factory=dict)
    background_under_speech_db: float | None = Field(
        default=None, description="How far beds and ambience sit under the speech, in dB."
    )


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
    *,
    script: Script | None = None,
    cue_sheet: CueSheet | None = None,
    sound_level_db: float = 0.0,
) -> tuple[MixResult, bool]:
    """Build the dialogue stem, mix in any cues, and master the MP3.

    ``script`` is needed when ``cue_sheet`` has cues, to place them. Returns the
    result and whether an identical earlier mix was reused.
    """
    scored = cue_sheet is not None and bool(cue_sheet.cues)
    key = content_key(
        MIX_VERSION,
        [r.key for r in renders],
        gaps,
        settings,
        LEAD_IN_MS,
        (MIXER_VERSION, cue_sheet, sound_level_db, _asset_stamps(cue_sheet, root))
        if scored and cue_sheet is not None
        else None,
    )
    manifest = out_dir / "mix.json"
    mp3 = out_dir / f"{name}.mp3"
    previous = _previous_mix(manifest) if mp3.exists() else None
    if previous is not None and previous.key == key:
        return previous, True

    if not renders:
        raise AudioError("there are no rendered lines to mix")
    clips = [read_wav(root / r.path) for r in renders]
    rate = clips[0].sample_rate
    lead = AudioClip(silence(LEAD_IN_MS, rate), rate)
    dialogue = join([(lead, 0), *zip(clips, gaps, strict=True)])
    stem = out_dir / "dialogue.wav"
    write_wav(stem, dialogue)
    source, duration, stems, under = stem, dialogue.duration_ms, {}, None
    if scored and cue_sheet is not None:
        if script is None:
            raise AudioError("mixing cues needs the script, to find where each cue goes")
        timeline = Timeline.build(
            script, [len(c.pcm) / 2 * 1000 / c.sample_rate for c in clips], gaps, LEAD_IN_MS
        )
        sound = mix_to_files(stem, cue_sheet, timeline, root, out_dir, sound_level_db)
        source, duration = sound.mix, sound.duration_ms
        stems = {k: p.relative_to(root).as_posix() for k, p in sound.stems.items()}
        under = sound.background_under_speech_db
    else:  # no sound this time: don't leave an older run's stems lying around
        shutil.rmtree(out_dir / "stems", ignore_errors=True)
        (out_dir / "mix.wav").unlink(missing_ok=True)
    master_mp3(
        source,
        mp3,
        target_lufs=settings.target_lufs,
        true_peak_db=settings.true_peak_db,
        bitrate=settings.bitrate,
    )
    result = MixResult(
        key=key,
        mp3=mp3.relative_to(root).as_posix(),
        dialogue_stem=stem.relative_to(root).as_posix(),
        duration_ms=duration,
        cues=len(cue_sheet.cues) if scored and cue_sheet else 0,
        stems=stems,
        background_under_speech_db=under,
    )
    write_atomic(manifest, result.model_dump_json(indent=2).encode("utf-8"))
    return result, False


def _asset_stamps(cue_sheet: CueSheet, root: Path) -> list[tuple[str, int, int] | None]:
    """Size and modification time of each cue's audio file, for the mix key.

    Library copies and generated sounds are named by their content, but a cue sheet
    may name a file of its own (``asset.path``), which a person can re-export in
    place. Stamped rather than hashed, like the library audio in the run key, so a
    changed recording is mixed again at the cost of one ``stat`` per file.
    """
    stamps: dict[str, tuple[str, int, int] | None] = {}
    for cue in cue_sheet.cues:
        if cue.asset is not None and cue.asset.path not in stamps:
            try:
                stat = (root / cue.asset.path).stat()
            except OSError:  # the mix reports the missing file
                stamps[cue.asset.path] = None
            else:
                stamps[cue.asset.path] = (cue.asset.path, stat.st_size, stat.st_mtime_ns)
    return list(stamps.values())


def _previous_mix(manifest: Path) -> MixResult | None:
    """Return the last mix's record, or ``None`` if there is none or it doesn't validate.

    A record written by an older cinemaudio (``MixResult`` forbids unknown fields) or
    damaged on disk just means the mix is redone, as with any cache entry (PIPE-3),
    instead of a traceback on every run until someone deletes ``build/mix.json``.
    """
    try:
        return MixResult.model_validate_json(manifest.read_bytes())
    except (OSError, ValidationError):
        return None
