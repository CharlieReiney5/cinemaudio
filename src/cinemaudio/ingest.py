"""Ingest (PIPE-1): turn a plain-text file into clean, structured text.

Hard-wrapped lines are joined, paragraphs are split on blank lines, and short
all-caps or Roman-numeral lines are marked as headings. A paragraph that follows
two or more blank lines is marked ``break_before``: many books use that wide gap
as a scene break, and the scene splitter reads it. The result is one chapter
whose ``text`` is the paragraphs joined by blank lines; every later offset (script
source spans, the verbatim check) points into that text. ``source.json`` in the
build folder keeps it, so a reviewer can check any line against its source.
"""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, NonNegativeInt, model_validator

from cinemaudio.schemas._base import Id, StrictModel

_GUTENBERG_START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*$", re.M)
_GUTENBERG_END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*$", re.M)
_QUOTES = '\u201c\u201d"'
_GAP = re.compile(r"(\n[ \t]*\n\s*)")
_HEADING = re.compile(r"^(?:[IVXLC]+\.|[^a-z]{1,60}|(?i:chapter)\s+\w+\.?)$")


class IngestError(ValueError):
    """The source can't be read or the requested excerpt isn't in it."""


class Paragraph(StrictModel):
    """A paragraph's character range in its chapter's ``text``."""

    start: NonNegativeInt
    end: NonNegativeInt
    heading: bool = False
    break_before: bool = Field(
        default=False, description="Two or more blank lines came before it in the source."
    )


class SourceChapter(StrictModel):
    """One chapter of clean text."""

    id: Id
    title: str | None = None
    text: str
    paragraphs: list[Paragraph] = Field(min_length=1)

    @model_validator(mode="after")
    def _paragraphs_in_bounds(self) -> Self:
        if any(p.end > len(self.text) or p.end < p.start for p in self.paragraphs):
            raise ValueError("paragraph ranges fall outside the chapter text")
        return self

    def paragraph_at(self, offset: int) -> int:
        """Index of the paragraph containing ``offset`` (or the last one before it)."""
        index = 0
        for i, paragraph in enumerate(self.paragraphs):
            if paragraph.start > offset:
                break
            index = i
        return index


class SourceText(StrictModel):
    """An ingested source: where it came from and its chapters."""

    format: Literal["txt"] = "txt"
    path: str
    sha256: str
    chapters: list[SourceChapter] = Field(min_length=1)


def normalize(text: str) -> str:
    """Collapse runs of whitespace (including hard line breaks) to single spaces."""
    return " ".join(text.split())


def split_paragraphs(raw: str) -> list[str]:
    """Split on blank lines and unwrap each paragraph."""
    return [text for text, _ in split_blocks(raw)]


def split_blocks(raw: str) -> list[tuple[str, bool]]:
    """Like :func:`split_paragraphs`, with whether each paragraph follows a wide gap."""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    if start := _GUTENBERG_START.search(raw):
        raw = raw[start.end() :]
    if end := _GUTENBERG_END.search(raw):
        raw = raw[: end.start()]
    blocks: list[tuple[str, bool]] = []
    wide = False
    for piece in _GAP.split(raw):
        if _GAP.fullmatch(piece):
            wide = piece.count("\n") >= 3
        elif text := normalize(piece):
            blocks.append((text, wide and bool(blocks)))
            wide = False
    return blocks


def select(paragraphs: list[str], start: str | None, end: str | None) -> list[str]:
    """Keep the paragraphs from the one containing ``start`` to the one containing ``end``."""
    first, last = bounds(paragraphs, start, end)
    return paragraphs[first : last + 1]


def bounds(paragraphs: Sequence[str], start: str | None, end: str | None) -> tuple[int, int]:
    """Indexes of the first and last paragraph :func:`select` keeps."""
    first = _find(paragraphs, start, 0, "start") if start else 0
    last = _find(paragraphs, end, first, "end") if end else len(paragraphs) - 1
    return first, last


def _find(paragraphs: Sequence[str], marker: str, begin: int, label: str) -> int:
    needle = normalize(marker)
    for index in range(begin, len(paragraphs)):
        if needle in paragraphs[index]:
            return index
    where = "" if begin == 0 else " after the start"
    raise IngestError(f"{label} text {marker!r} not found{where}")


def build_chapter(
    chapter_id: str,
    paragraphs: list[str],
    title: str | None = None,
    *,
    wide_gaps: Sequence[bool] = (),
) -> SourceChapter:
    """Join paragraphs with blank lines and record each one's range.

    ``wide_gaps`` marks, per paragraph, whether a wide gap came before it.
    """
    if not paragraphs:
        raise IngestError("no text to adapt")
    spans, offset = [], 0
    for index, text in enumerate(paragraphs):
        heading = bool(_HEADING.match(text)) and not any(q in text for q in _QUOTES)
        wide = index > 0 and index < len(wide_gaps) and wide_gaps[index]
        spans.append(
            Paragraph(start=offset, end=offset + len(text), heading=heading, break_before=wide)
        )
        offset += len(text) + 2
    return SourceChapter(id=chapter_id, title=title, text="\n\n".join(paragraphs), paragraphs=spans)


def ingest_txt(path: Path, *, start: str | None = None, end: str | None = None) -> SourceText:
    """Read a UTF-8 text file and return it as one chapter, optionally an excerpt."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IngestError(f"can't read {path}: {exc.strerror}") from exc
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError(
            f"{path} isn't UTF-8 text (found byte 0x{exc.object[exc.start]:02x}); "
            "save it as UTF-8 and try again"
        ) from exc
    blocks = split_blocks(raw)
    first, last = bounds([text for text, _ in blocks], start, end)
    kept = blocks[first : last + 1]
    chapter = build_chapter(
        "ch01", [text for text, _ in kept], wide_gaps=[wide for _, wide in kept]
    )
    return SourceText(path=path.name, sha256=hashlib.sha256(data).hexdigest(), chapters=[chapter])
