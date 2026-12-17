"""The scriptwriter agent: LLM speaker attribution with tools (FIC-1, FIC-3).

It runs on the shared agent loop. It sees the passage as numbered segments, the
cast, and the rule-based attributor's guesses as hints, and it can look up or add
characters and flag uncertain lines. It must return a speaker for every quote; the
decision model is built per passage so a missing quote or an unknown speaker is a
validation error the agent gets one chance to fix (AGT-2).
"""

from collections.abc import Callable, Sequence
from typing import Self

from langchain_core.language_models import BaseChatModel
from pydantic import Field, model_validator

from cinemaudio.agents import AgentSpec, run_agent
from cinemaudio.config import CastSection
from cinemaudio.fiction.attribution import (
    REVIEW_BELOW,
    Attribution,
    AttributionResult,
    RulesAttributor,
)
from cinemaudio.fiction.segment import Segment, SegmentKind
from cinemaudio.schemas import Character
from cinemaudio.schemas._base import StrictModel, Tag

INSTRUCTIONS = """\
You are the scriptwriter for a full-cast audio drama. The passage is split into
numbered segments: NARRATION is read by the narrator; each QUOTE is spoken by one
character. Decide who speaks every QUOTE.

Use speech tags ("said he", "I answered"), who is being addressed, and the turn-taking
of the conversation. "I" in narration is the first-person narrator character, if the
cast names one. Use `lookup_character` before inventing anyone; call `add_character`
only for a speaker who is genuinely not in the cast. If you are unsure, still give
your best guess, with a confidence below 0.7.

Hints come from a rule-based pass and are often right, but check them. Also give
one to three mood tags for the scene (for example "playful", "tense").
"""


class ScriptwriterDecision(StrictModel):
    """Submit a speaker for every QUOTE segment, plus mood tags for the scene."""

    attributions: list[Attribution]
    mood: list[Tag] = Field(default_factory=list, max_length=3)


class ScriptwriterAgent:
    """An :class:`~cinemaudio.fiction.attribution.Attributor` backed by a chat model."""

    VERSION = "1"

    def __init__(
        self, model: Callable[[], BaseChatModel], model_id: str, *, max_steps: int = 12
    ) -> None:
        """``model`` builds the chat model, so a cached run never needs a key or a client."""
        self.model = model
        self.model_id = model_id
        self.max_steps = max_steps

    def fingerprint(self) -> str:
        """Agent version and model; part of the adaptation cache key."""
        return f"scriptwriter/{self.VERSION}/{self.model_id}"

    def attribute(self, segments: Sequence[Segment], cast: CastSection) -> AttributionResult:
        """Run the agent on the passage and return its validated attributions."""
        bible = {cid: c.name for cid, c in cast.characters.items()}
        aliases = {cid: c.aliases for cid, c in cast.characters.items()}
        added: dict[str, Character] = {}

        def lookup_character(name: str) -> str:
            """Find a cast member by name or alias. Returns their id, or 'not found'."""
            needle = name.strip().lower()
            for cid, full in bible.items():
                if needle in {cid, full.lower(), *(a.lower() for a in aliases.get(cid, []))}:
                    return f"{cid}: {full}"
            return "not found"

        def add_character(id: str, name: str, description: str = "") -> str:
            """Add a speaker who isn't in the cast. ``id`` is lowercase, like 'mrs_hudson'."""
            if id in bible or id in ("narrator", "unknown"):
                return f"{id!r} already exists"
            character = Character(id=id, name=name, description=description)
            added[id] = character
            bible[id] = name
            return f"added {id}"

        flags: dict[str, str] = {}

        def flag_attribution(segment_id: str, candidates: list[str], note: str) -> str:
            """Flag a quote whose speaker is uncertain, naming the likely candidates."""
            flags[segment_id] = f"{', '.join(candidates)}: {note}"
            return "flagged"

        quote_ids = [s.id for s in segments if s.kind is SegmentKind.QUOTE]

        class CheckedDecision(ScriptwriterDecision):
            @model_validator(mode="after")
            def _complete(self) -> Self:
                given = [a.segment_id for a in self.attributions]
                problems = []
                if missing := [q for q in quote_ids if q not in given]:
                    problems.append(f"no speaker for: {', '.join(missing)}")
                if extra := sorted(set(given) - set(quote_ids)):
                    problems.append(f"not QUOTE segments: {', '.join(extra)}")
                if unknown := sorted({a.speaker for a in self.attributions} - set(bible)):
                    problems.append(f"unknown speakers (add them first): {', '.join(unknown)}")
                if problems:
                    raise ValueError("; ".join(problems))
                return self

        spec = AgentSpec(
            name="scriptwriter",
            instructions=INSTRUCTIONS,
            decision=CheckedDecision,
            tools=(lookup_character, add_character, flag_attribution),
            max_steps=self.max_steps,
        )
        hints = RulesAttributor().attribute(segments, cast).attributions
        result = run_agent(spec, self.model(), describe(segments, cast, hints))
        attributions = {
            a.segment_id: a.model_copy(
                update={"confidence": min(a.confidence, REVIEW_BELOW - 0.01)}
            )
            if a.segment_id in flags
            else a
            for a in result.decision.attributions
        }
        return AttributionResult(
            attributions=attributions,
            new_characters=list(added.values()),
            mood=list(result.decision.mood),
            trace=result.trace,
        )


def describe(segments: Sequence[Segment], cast: CastSection, hints: dict[str, Attribution]) -> str:
    """Write the task message: the cast, then every segment with its id and any hint."""
    lines = ["Cast:"]
    for cid, char in cast.characters.items():
        extra = f" (aliases: {', '.join(char.aliases)})" if char.aliases else ""
        lines.append(f"- {cid}: {char.name}{extra}")
    if cast.first_person:
        lines.append(f'The narrator is first person: "I" is {cast.first_person}.')
    lines += ["", "Passage:"]
    for seg in segments:
        label = "QUOTE" if seg.kind is SegmentKind.QUOTE else "NARRATION"
        hint = hints.get(seg.id)
        suffix = f"  [hint: {hint.speaker}, {hint.confidence:.2f}]" if hint else ""
        lines.append(f"[{seg.id}] {label}: {seg.text}{suffix}")
    return "\n".join(lines)
