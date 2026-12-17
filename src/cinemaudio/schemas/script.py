"""The script format (PIPE-2).

The script is the single contract between adaptation and everything downstream:
casting, sound design and rendering read only this. It is JSON on disk, validated by
these models, and versioned by ``schema_version`` so old project files fail loudly
instead of being misread.

Shape::

    Script
    ├── characters: Character[]        # the character bible (FIC-1) or Host/Expert
    └── chapters: Chapter[]
        └── scenes: Scene[]
            └── lines: ScriptLine[]    # id, speaker, kind, text, mood, source

Cues are not stored on lines. They live in the cue sheet (``cues.py``) and point at
line ids, so there is one source of truth for where a sound goes.
"""

from collections.abc import Iterator
from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, NonNegativeInt, model_validator

from cinemaudio.schemas._base import Id, StrictModel, Tag, duplicates

SCRIPT_SCHEMA_VERSION: Final = "0.1"


class Mode(StrEnum):
    """What kind of source the project adapts; picks the graph branch (PIPE-7)."""

    FICTION = "fiction"
    NONFICTION = "nonfiction"


class LineKind(StrEnum):
    """How a line is delivered."""

    NARRATION = "narration"
    DIALOGUE = "dialogue"


class SourceSpan(StrictModel):
    """Where a line came from in the ingested text, as character offsets.

    Fiction uses it for the verbatim alignment check (FIC-2); nonfiction uses it to
    prove every line is grounded in the source (NF-2, NF-3).
    """

    chapter_id: Id
    start: NonNegativeInt
    end: NonNegativeInt

    @model_validator(mode="after")
    def _end_after_start(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"source span ends ({self.end}) before it starts ({self.start})")
        return self


class Character(StrictModel):
    """A speaker: a fiction character, the narrator, or a nonfiction role like Host."""

    id: Id
    name: str = Field(min_length=1)
    description: str = ""
    aliases: list[str] = Field(default_factory=list)


class ScriptLine(StrictModel):
    """One unit of speech: the smallest thing that can be voiced or regenerated."""

    id: Id
    speaker: Id = Field(description="Id of a character in the script's character list.")
    kind: LineKind
    text: str = Field(min_length=1)
    mood: list[Tag] = Field(default_factory=list)
    attribution_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="How sure the scriptwriter is about the speaker (FIC-3). None = certain.",
    )
    source: SourceSpan | None = None


class Scene(StrictModel):
    """A run of lines with one setting and mood; the sound director's unit of work."""

    id: Id
    title: str | None = None
    mood: list[Tag] = Field(default_factory=list)
    lines: list[ScriptLine] = Field(min_length=1)


class Chapter(StrictModel):
    """A chapter of the source, split into scenes."""

    id: Id
    title: str | None = None
    scenes: list[Scene] = Field(min_length=1)


class Script(StrictModel):
    """A whole adapted script, validated as one document."""

    schema_version: Literal["0.1"] = SCRIPT_SCHEMA_VERSION
    title: str = Field(min_length=1)
    mode: Mode
    characters: list[Character] = Field(min_length=1)
    chapters: list[Chapter] = Field(min_length=1)

    def scenes(self) -> Iterator[Scene]:
        """Yield every scene in reading order."""
        for chapter in self.chapters:
            yield from chapter.scenes

    def lines(self) -> Iterator[ScriptLine]:
        """Yield every line in reading order."""
        for scene in self.scenes():
            yield from scene.lines

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        problems: list[str] = []
        for label, ids in (
            ("character", [c.id for c in self.characters]),
            ("chapter", [c.id for c in self.chapters]),
            ("scene", [s.id for s in self.scenes()]),
            ("line", [line.id for line in self.lines()]),
        ):
            if dupes := duplicates(ids):
                problems.append(f"duplicate {label} ids: {', '.join(dupes)}")

        known = {c.id for c in self.characters}
        if unknown := sorted({ln.speaker for ln in self.lines()} - known):
            problems.append(f"lines use speakers not in the character list: {', '.join(unknown)}")

        if problems:
            raise ValueError("; ".join(problems))
        return self
