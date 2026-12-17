"""The typed project state that flows through the graph (PIPE-7).

Each stage reads the state and returns a partial update: a dict with only the fields
it changed. LangGraph merges that update into the state. ``completed`` uses an
append reducer so each stage adds itself without rewriting the list.
"""

import operator
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from cinemaudio.schemas import CueSheet, Mode, Script


class Stage(StrEnum):
    """Every node in the pipeline graph, in run order."""

    INGEST = "ingest"
    ADAPT_FICTION = "adapt_fiction"
    ADAPT_NONFICTION = "adapt_nonfiction"
    CAST = "cast"
    SCORE = "score"
    RENDER = "render"
    MIX = "mix"
    REVIEW = "review"


class ProjectState(BaseModel):
    """Everything one run knows. Fields start empty and stages fill them in."""

    model_config = ConfigDict(extra="forbid")

    mode: Mode
    source_path: Path = Field(description="The text being adapted.")
    project_dir: Path = Field(description="Where outputs, caches and traces go.")
    script: Script | None = None
    cue_sheet: CueSheet | None = None
    completed: Annotated[list[Stage], operator.add] = Field(default_factory=list)
