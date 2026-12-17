"""Split prose into narration and quoted speech, verbatim (FIC-2).

This is the "boring path": plain code, no judgment. Every speakable stretch of the
source becomes one segment with its exact character range, so the finished script
can be checked against the source mechanically. Deciding *who* speaks each quote is
left to an attributor.

Handles curly quotes (“ ”) and straight quotes ("), and the printing convention for
speech that runs over several paragraphs: the paragraph ends without a closing quote
and the next one opens with a fresh one.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

from cinemaudio.ingest import SourceChapter

OPEN, CLOSE, STRAIGHT = "\u201c", "\u201d", '"'
_SPEAKABLE = re.compile(r"\w")


class SegmentKind(StrEnum):
    """Narration is the narrator's; quotes belong to a character."""

    NARRATION = "narration"
    QUOTE = "quote"


@dataclass(frozen=True, slots=True)
class Segment:
    """A stretch of source text, without its quote marks.

    ``start`` and ``end`` index the chapter text; ``text`` is exactly that slice.
    ``continues`` marks a quote that carries on from the previous paragraph.
    """

    id: str
    kind: SegmentKind
    text: str
    start: int
    end: int
    paragraph: int
    continues: bool = False


def segment_chapter(chapter: SourceChapter) -> list[Segment]:
    """Split every paragraph of ``chapter`` into segments, in reading order."""
    segments: list[Segment] = []
    carried_quote = False
    for index, paragraph in enumerate(chapter.paragraphs):
        text = chapter.text[paragraph.start : paragraph.end]
        if paragraph.heading:
            pieces = [(SegmentKind.NARRATION, 0, len(text), False)]
            carried_quote = False
        else:
            continues = carried_quote and text[:1] in (OPEN, STRAIGHT)
            pieces, carried_quote = _split(text, continues)
        for kind, start, end, cont in pieces:
            start, end = _trim(text, start, end)
            if not _SPEAKABLE.search(text[start:end]):
                continue
            segments.append(
                Segment(
                    id=f"s{len(segments) + 1:04d}",
                    kind=kind,
                    text=text[start:end],
                    start=paragraph.start + start,
                    end=paragraph.start + end,
                    paragraph=index,
                    continues=cont,
                )
            )
    return segments


type _Piece = tuple[SegmentKind, int, int, bool]


def _split(text: str, continues: bool) -> tuple[list[_Piece], bool]:
    """Split one paragraph. Returns the pieces and whether a quote is still open."""
    pieces: list[_Piece] = []
    in_quote, mark, first_quote = False, 0, True
    for i, char in enumerate(text):
        opens = char == OPEN or (char == STRAIGHT and not in_quote)
        closes = char == CLOSE or (char == STRAIGHT and in_quote)
        if opens and not in_quote:
            pieces.append((SegmentKind.NARRATION, mark, i, False))
            in_quote, mark = True, i + 1
        elif closes and in_quote:
            pieces.append((SegmentKind.QUOTE, mark, i, continues and first_quote))
            in_quote, mark, first_quote = False, i + 1, False
    if in_quote:
        pieces.append((SegmentKind.QUOTE, mark, len(text), continues and first_quote))
    else:
        pieces.append((SegmentKind.NARRATION, mark, len(text), False))
    return pieces, in_quote


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


_APOSTROPHES = "'\u2019"  # straight and curly
_WORD = re.compile(rf"\w+(?:[{_APOSTROPHES}]\w+)*")


def words(text: str) -> list[str]:
    """Split ``text`` into lowercased word tokens, for comparing a script with its source."""
    return [w.lower() for w in _WORD.findall(text)]
