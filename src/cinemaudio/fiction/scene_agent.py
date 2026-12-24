"""The scene agent: an LLM picks where each chapter's scenes start (opt-in).

It runs on the shared agent loop with no tools: it reads the chapter as numbered
paragraph openings (where a scene could start), with the rules' hard breaks and soft
suggestions marked, and submits the lines where new scenes begin. The decision model
is built per chapter, so a break on a line that can't start a scene, or one that
leaves a scene too short, is a validation error the agent gets one chance to fix.

Markers and section headings (``* * *``, ``II.``) are the author's own scene breaks,
so they are always kept, whatever the agent submits. The agent only adds or drops
soft breaks. Opt in with ``providers.scenes = "anthropic:..."`` (or any LLM spec).
"""

import itertools
from collections.abc import Callable
from typing import Self

from langchain_core.language_models import BaseChatModel
from pydantic import Field, model_validator

from cinemaudio.agents import AgentSpec, run_agent
from cinemaudio.fiction.scenes import (
    MIN_SOFT_SCENE_CHARS,
    Candidate,
    SceneBreak,
    SplitResult,
    analyse,
)
from cinemaudio.ingest import SourceChapter
from cinemaudio.schemas import Chapter
from cinemaudio.schemas._base import Id, StrictModel

INSTRUCTIONS = f"""\
You split one chapter of a book into scenes for an audio drama. The music and the
background sound change at each scene break, so a break should be where the story
really moves on: a jump in time, a new place, or a new set of people after the last
ones have gone. A conversation that carries on is one scene, however long.

You get the openings of the chapter's paragraphs, each with the id of the line where
a scene could start. HARD breaks are the author's own (a section number or a marker
like * * *) and are always kept. SOFT marks are a rule-based guess and are often
right, but check them. Submit the line ids where a new scene starts (do not repeat
the HARD ones). Keep every scene at least {MIN_SOFT_SCENE_CHARS:,} characters long; the
character counts tell you where you are. When in doubt, don't break.
"""

VERSION = "1"
OPENING_CHARS = 200
"""How much of each paragraph the agent reads: enough to spot a scene's first words."""


class ProposedBreak(StrictModel):
    """A new scene starts at this line."""

    line_id: Id
    reason: str = Field(min_length=1, max_length=200)
    title: str | None = Field(default=None, max_length=80)


class SceneSplitDecision(StrictModel):
    """Submit the lines where new scenes start, besides the HARD breaks."""

    breaks: list[ProposedBreak] = Field(default_factory=list)


class SceneAgent:
    """A :class:`~cinemaudio.fiction.scenes.SceneSplitter` backed by a chat model."""

    def __init__(
        self, model: Callable[[], BaseChatModel], model_id: str, *, max_steps: int = 4
    ) -> None:
        """``model`` builds the chat model, so a cached run never needs a key or a client."""
        self.model = model
        self.model_id = model_id
        self.max_steps = max_steps

    def fingerprint(self) -> str:
        """Agent version and model; part of the scene cache key."""
        return f"scene-agent/{VERSION}/{self.model_id}"

    def split(self, chapter: Chapter, source: SourceChapter) -> SplitResult:
        """Ask the model for the soft breaks; keep every hard one."""
        info = analyse(chapter, source)
        by_id = {c.line.id: c for c in info.candidates}
        hard = [c.hard for c in info.candidates if c.hard is not None]
        hard_ids = {b.line_id for b in hard}

        class CheckedDecision(SceneSplitDecision):
            @model_validator(mode="after")
            def _fits(self) -> Self:
                problems = []
                if bad := [b.line_id for b in self.breaks if b.line_id not in by_id]:
                    problems.append(f"not lines where a scene can start: {', '.join(bad)}")
                else:
                    hard_at = {by_id[i].chars_before for i in hard_ids}
                    soft = {by_id[b.line_id].chars_before for b in self.breaks} - hard_at
                    edges = [0, *sorted(soft | hard_at), info.total_chars]
                    for lo, hi in itertools.pairwise(edges):
                        if hi - lo < MIN_SOFT_SCENE_CHARS and (lo in soft or hi in soft):
                            problems.append(
                                f"a scene from character {lo:,} to {hi:,} is shorter than "
                                f"{MIN_SOFT_SCENE_CHARS:,}; drop one of its soft breaks"
                            )
                if problems:
                    raise ValueError("; ".join(problems))
                return self

        spec = AgentSpec(
            name="scene_splitter",
            instructions=INSTRUCTIONS,
            decision=CheckedDecision,
            max_steps=self.max_steps,
        )
        result = run_agent(spec, self.model(), describe_chapter(chapter, source, info.candidates))
        chosen = [
            SceneBreak(b.line_id, f"agent: {b.reason}", title=b.title)
            for b in result.decision.breaks
            if b.line_id not in hard_ids
        ]
        order = {line.id: i for i, line in enumerate(info.lines)}
        breaks = sorted([*hard, *chosen], key=lambda b: order[b.line_id])
        return SplitResult(breaks=info.keep_real_scenes(breaks), trace=result.trace)


def describe_chapter(chapter: Chapter, source: SourceChapter, cands: list[Candidate]) -> str:
    """Write the task: each place a scene could start, its opening, and the rules' view."""
    total = sum(len(line.text) for scene in chapter.scenes for line in scene.lines)
    parts = [f"Chapter {chapter.id} ({total:,} characters). Possible scene starts:", ""]
    for cand in cands:
        paragraph = source.paragraphs[cand.paragraph]
        opening = source.text[paragraph.start : paragraph.end][:OPENING_CHARS]
        mark = ""
        if cand.hard is not None:
            mark = f"  [HARD: {cand.hard.reason}]"
        elif cand.soft is not None:
            mark = f"  [SOFT: {cand.soft}]"
        parts.append(
            f"[{cand.line.id}] at {cand.chars_before:,}: {' '.join(opening.split())}{mark}"
        )
    return "\n".join(parts)
