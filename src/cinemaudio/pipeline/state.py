"""The typed project state that flows through the graph (PIPE-7).

Each stage reads the state and returns a partial update: a dict with only the fields
it changed. LangGraph merges that update into the state and, with a checkpointer,
saves it after every stage, which is what lets a failed run resume. ``completed``
uses an append reducer so each stage adds itself without rewriting the list.

State holds small, typed values and paths, never audio or secrets: audio lives in
the content cache and keys stay in the key store.
"""

import operator
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from cinemaudio.casting import Casting
from cinemaudio.ingest import SourceText
from cinemaudio.mix import MixResult
from cinemaudio.render import RenderedLine
from cinemaudio.review import ReviewReport
from cinemaudio.schemas import CueSheet, Mode, MusicPlan, Script


class Stage(StrEnum):
    """Every node in the pipeline graph, in run order."""

    INGEST = "ingest"
    ADAPT_FICTION = "adapt_fiction"
    ADAPT_NONFICTION = "adapt_nonfiction"
    SEGMENT_SCENES = "segment_scenes"
    TONE = "tone"
    CAST = "cast"
    RENDER = "render"
    SCORE = "score"
    MIX = "mix"
    REVIEW = "review"


class ProjectState(BaseModel):
    """Everything one run knows. Fields start empty and stages fill them in."""

    model_config = ConfigDict(extra="forbid")

    mode: Mode
    source_path: Path = Field(description="The text being adapted.")
    project_dir: Path = Field(description="Where outputs, caches and traces go.")
    source: SourceText | None = None
    script: Script | None = None
    music_plan: MusicPlan | None = None
    casting: Casting | None = None
    cue_sheet: CueSheet | None = None
    renders: list[RenderedLine] = Field(default_factory=list)
    mix: MixResult | None = None
    review: ReviewReport | None = None
    retry_fallbacks: bool = Field(
        default=False,
        description="Set by `run --fresh`: ask the sound director again for scenes that fell "
        "back to the rules. Kept in the state so a resumed run still does it.",
    )
    completed: Annotated[list[Stage], operator.add] = Field(default_factory=list)
