"""Assemble a script from segments and attributions, and check it is verbatim.

The script keeps every word of the source in order (FIC-2): narration segments go to
the narrator, quotes to their attributed speaker, and each line records its exact
source span. :func:`verbatim_problems` then proves it mechanically, two ways: each
line's text equals its source slice, and the script's words equal the source's words.
"""

from collections.abc import Sequence

from cinemaudio.config import CastSection
from cinemaudio.fiction.attribution import REVIEW_BELOW, UNKNOWN, AttributionResult
from cinemaudio.fiction.segment import Segment, SegmentKind, words
from cinemaudio.ingest import SourceChapter
from cinemaudio.schemas import (
    Chapter,
    Character,
    LineKind,
    Mode,
    Scene,
    Script,
    ScriptLine,
    SourceSpan,
)

NARRATOR = Character(id="narrator", name="Narrator")
CERTAIN = 0.95


def build_script(
    title: str,
    chapter: SourceChapter,
    segments: Sequence[Segment],
    result: AttributionResult,
    cast: CastSection,
) -> Script:
    """Turn attributed segments into a one-scene script."""
    lines = []
    for number, seg in enumerate(segments, start=1):
        span = SourceSpan(chapter_id=chapter.id, start=seg.start, end=seg.end)
        if seg.kind is SegmentKind.NARRATION:
            speaker, kind, confidence = NARRATOR.id, LineKind.NARRATION, None
        else:
            attribution = result.attributions.get(seg.id)
            speaker = attribution.speaker if attribution else UNKNOWN
            score = attribution.confidence if attribution else 0.0
            kind, confidence = LineKind.DIALOGUE, (None if score >= CERTAIN else score)
        lines.append(
            ScriptLine(
                id=f"{chapter.id}-l{number:04d}",
                speaker=speaker,
                kind=kind,
                text=seg.text,
                attribution_confidence=confidence,
                source=span,
            )
        )

    speakers = {line.speaker for line in lines}
    characters = [NARRATOR]
    characters += [
        Character(id=cid, name=c.name, description=c.description, aliases=c.aliases)
        for cid, c in cast.characters.items()
    ]
    characters += result.new_characters
    if UNKNOWN in speakers:
        characters.append(Character(id=UNKNOWN, name="Unknown speaker"))

    scene = Scene(id=f"{chapter.id}-sc01", mood=result.mood, lines=lines)
    return Script(
        title=title,
        mode=Mode.FICTION,
        characters=characters,
        chapters=[Chapter(id=chapter.id, title=chapter.title, scenes=[scene])],
    )


def verbatim_problems(script: Script, chapter: SourceChapter) -> list[str]:
    """Every way the script differs from the source; empty means verbatim."""
    problems = []
    for line in script.lines():
        if line.source is None:
            problems.append(f"{line.id}: no source span")
        elif chapter.text[line.source.start : line.source.end] != line.text:
            problems.append(f"{line.id}: text differs from its source span")
    got = [w for line in script.lines() for w in words(line.text)]
    want = words(chapter.text)
    if got != want:
        at = next((i for i, (a, b) in enumerate(zip(got, want, strict=False)) if a != b), None)
        at = min(len(got), len(want)) if at is None else at
        problems.append(
            f"word {at}: script has {got[at : at + 3]!r}, source has {want[at : at + 3]!r} "
            f"({len(got)} vs {len(want)} words)"
        )
    return problems


def needs_review(script: Script) -> list[str]:
    """Lines whose speaker is uncertain (FIC-3), as ``id (speaker, confidence)``."""
    return [
        f"{line.id} ({line.speaker}, {line.attribution_confidence:.2f})"
        for line in script.lines()
        if line.attribution_confidence is not None and line.attribution_confidence < REVIEW_BELOW
    ]
