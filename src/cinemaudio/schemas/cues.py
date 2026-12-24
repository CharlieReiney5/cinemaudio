"""The cue sheet format (SND-2).

A cue sheet sits next to the script (``cues.json`` beside ``script.json``) and holds
every music bed, stinger, ambience and spot effect, each anchored to a script line.
It is meant to be read and hand-edited, so fields are explicit and units are in the
names (``offset_ms``).

A cue says what it *wants* (``request``: a library query or a generation prompt).
Once an asset is chosen, ``asset`` records the file with its source and license, so
``cinemaudio credits`` (SND-6) can print attributions.
"""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import AnyUrl, Field, PositiveInt, field_serializer, model_validator

from cinemaudio.schemas._base import Id, StrictModel, Tag, duplicates
from cinemaudio.schemas.script import Script

CUE_SHEET_SCHEMA_VERSION: Final = "0.1"


class CueType(StrEnum):
    """What kind of sound a cue is."""

    MUSIC_BED = "music_bed"
    STINGER = "stinger"
    AMBIENCE = "ambience"
    SFX = "sfx"


class Anchor(StrictModel):
    """Where a cue starts: a line, plus an offset from the start of that line.

    A negative offset starts the cue before the line, for a lead-in.
    """

    line_id: Id
    offset_ms: int = 0


class LibraryRequest(StrictModel):
    """Find an asset in the royalty-free library."""

    kind: Literal["library"] = "library"
    query: str = Field(min_length=1)


class GenerateRequest(StrictModel):
    """Generate an asset with a music or SFX provider."""

    kind: Literal["generate"] = "generate"
    prompt: str = Field(min_length=1)


CueRequest = Annotated[LibraryRequest | GenerateRequest, Field(discriminator="kind")]


class Asset(StrictModel):
    """The audio file chosen for a cue, with where it came from and its terms."""

    path: str = Field(min_length=1, description="Path relative to the project folder.")
    source: str = Field(min_length=1, description="Library name or provider that made it.")
    license: str = Field(min_length=1, description="SPDX id or license name, e.g. CC0-1.0.")
    attribution: str | None = None
    url: AnyUrl | None = None

    @field_serializer("url")
    def _url_as_text(self, url: AnyUrl | None) -> str | None:
        # A plain string in every dump, so pipeline checkpoints can store it.
        return None if url is None else str(url)


class Cue(StrictModel):
    """One sound placed on the script."""

    id: Id
    type: CueType
    anchor: Anchor
    duration_ms: PositiveInt | Literal["scene_end"] = Field(
        description="Length in milliseconds, or 'scene_end' to run until the scene ends.",
    )
    intensity: float = Field(ge=0.0, le=1.0, description="0 = barely there, 1 = full.")
    mood: list[Tag] = Field(default_factory=list)
    request: CueRequest
    asset: Asset | None = None


class CueSheet(StrictModel):
    """Every cue for one script."""

    schema_version: Literal["0.1"] = CUE_SHEET_SCHEMA_VERSION
    cues: list[Cue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        if dupes := duplicates([cue.id for cue in self.cues]):
            raise ValueError(f"duplicate cue ids: {', '.join(dupes)}")
        return self

    def check_anchors(self, script: Script) -> None:
        """Raise ``ValueError`` if any cue points at a line the script doesn't have.

        Kept separate from model validation so a cue sheet can be loaded and edited
        on its own, then checked against the script it belongs to.
        """
        line_ids = {line.id for line in script.lines()}
        missing = [
            f"{cue.id} -> {cue.anchor.line_id}"
            for cue in self.cues
            if cue.anchor.line_id not in line_ids
        ]
        if missing:
            raise ValueError(f"cues anchored to unknown lines: {', '.join(missing)}")
