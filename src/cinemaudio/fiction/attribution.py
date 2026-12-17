"""Who says each quote: the attribution contract and the rule-based attributor.

An attributor gets the segments of a passage and the cast, and returns a speaker
and confidence for every quote. Two implementations share this contract:

* :class:`RulesAttributor` (here): deterministic, offline, free. It reads speech
  tags ("said he", "I answered", "Holmes remarked"), resolves pronouns against the
  cast, and falls back to turn-taking in two-person dialogue. The default.
* :class:`~cinemaudio.fiction.scriptwriter.ScriptwriterAgent`: an LLM agent with
  tools, for prose the rules can't follow. It is given the rules' guesses as hints.

Anything below :data:`REVIEW_BELOW` confidence is flagged for review (FIC-3).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING, Protocol

from pydantic import Field

from cinemaudio.config import CastSection
from cinemaudio.fiction.segment import Segment, SegmentKind
from cinemaudio.schemas import Character
from cinemaudio.schemas._base import Id, StrictModel, Tag

if TYPE_CHECKING:
    from cinemaudio.agents import DecisionTrace

UNKNOWN = "unknown"
REVIEW_BELOW = 0.7

SPEECH_VERBS = (
    "said", "says", "say", "remarked", "answered", "asked", "cried", "replied",
    "continued", "observed", "whispered", "shouted", "exclaimed", "returned",
    "added", "began", "murmured", "repeated", "interrupted", "explained",
    "suggested", "responded", "called", "muttered", "protested", "groaned",
    "laughed", "sighed", "went on", "broke in",
)  # fmt: skip


class Attribution(StrictModel):
    """The speaker of one quote segment."""

    segment_id: Id
    speaker: Id = Field(description="A character id from the cast or added by the agent.")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=200)


@dataclass
class AttributionResult:
    """Everything an attributor decided about a passage."""

    attributions: dict[str, Attribution]
    new_characters: list[Character] = field(default_factory=list)
    mood: list[Tag] = field(default_factory=list)
    trace: "DecisionTrace | None" = None


class Attributor(Protocol):
    """Assigns a speaker to every quote segment."""

    def fingerprint(self) -> str:
        """Identity and version; part of the adaptation cache key."""
        ...

    def attribute(self, segments: Sequence[Segment], cast: CastSection) -> AttributionResult:
        """Return an attribution for every quote in ``segments``."""
        ...


class RulesAttributor:
    """Speech tags, pronouns and turn-taking. No model, no keys."""

    VERSION = "1"

    def fingerprint(self) -> str:
        """Identity for cache keys."""
        return f"rules/{self.VERSION}"

    def attribute(self, segments: Sequence[Segment], cast: CastSection) -> AttributionResult:
        """Attribute paragraph by paragraph; one speaker per paragraph of dialogue."""
        resolver = _Resolver(cast)
        result: dict[str, Attribution] = {}
        for _, group in groupby(segments, key=lambda s: s.paragraph):
            paragraph = list(group)
            quotes = [s for s in paragraph if s.kind is SegmentKind.QUOTE]
            narration = [s.text for s in paragraph if s.kind is SegmentKind.NARRATION]
            if quotes:
                speaker, confidence, reason = resolver.speaker_for(paragraph)
                for quote in quotes:
                    result[quote.id] = Attribution(
                        segment_id=quote.id, speaker=speaker, confidence=confidence, reason=reason
                    )
            resolver.saw(narration)
        return AttributionResult(result)


class _Resolver:
    """The rules' running memory: who spoke and who was named, most recent last."""

    def __init__(self, cast: CastSection) -> None:
        self.cast = cast
        self.history: list[str] = []
        self.mentioned: list[str] = []
        self.names = {
            name.lower(): char_id
            for char_id, char in cast.characters.items()
            for name in char.names
        }
        who = "|".join(
            ["I", "he", "she", *(re.escape(n) for n in sorted(self.names, key=len, reverse=True))]
        )
        verbs = "|".join(v.replace(" ", r"\s+") for v in SPEECH_VERBS)
        self.tag = re.compile(
            rf"\b(?:{verbs})\s+(?P<after>{who})\b|\b(?P<before>{who})\s+(?:{verbs})\b",
            re.IGNORECASE,
        )
        self.mention = (
            re.compile(rf"\b(?:{'|'.join(map(re.escape, self.names))})\b", re.IGNORECASE)
            if self.names
            else None
        )
        self.last: tuple[float, str] = (0.0, "")
        self.lead: list[str] = []

    def speaker_for(self, paragraph: list[Segment]) -> tuple[str, float, str]:
        quotes = [s for s in paragraph if s.kind is SegmentKind.QUOTE]
        # Narration before the first quote often names the speaker: 'Beta frowned.
        # "No," she said.' Those names beat older history when resolving a pronoun.
        first = paragraph.index(quotes[0])
        self.lead = [
            self.names[m.group(0).lower()]
            for seg in paragraph[:first]
            if self.mention
            for m in self.mention.finditer(seg.text)
        ]
        if quotes[0].continues and self.history:
            speaker = self.history[-1]
            confidence, reason = self.last
            reason = "speech continued from the previous paragraph"
        else:
            speaker, confidence, reason = self._tagged(paragraph) or self._turn_taking(quotes)
        self.history.append(speaker)
        self.last = (confidence, reason)
        return speaker, confidence, reason

    def saw(self, narration: list[str]) -> None:
        """Remember characters named in narration, for resolving "he" and "she"."""
        if self.mention is None:
            return
        for text in narration:
            for match in self.mention.finditer(text):
                char_id = self.names[match.group(0).lower()]
                self.mentioned = [c for c in self.mentioned if c != char_id] + [char_id]

    def _tagged(self, paragraph: list[Segment]) -> tuple[str, float, str] | None:
        """Find a speech tag, preferring one right beside a quote.

        "“Seven!” I answered." and "Holmes said, “...”" are tags. A verb deeper in a
        sentence ("the ease with which he explained his process") is only a last
        resort, at lower confidence.
        """
        candidates: list[tuple[int, re.Match[str]]] = []
        for i, seg in enumerate(paragraph):
            if seg.kind is not SegmentKind.NARRATION:
                continue
            after_quote = i > 0 and paragraph[i - 1].kind is SegmentKind.QUOTE
            before_quote = i + 1 < len(paragraph) and paragraph[i + 1].kind is SegmentKind.QUOTE
            for match in self.tag.finditer(seg.text):
                leads = after_quote and len(seg.text[: match.start()].split()) <= 1
                trails = before_quote and not re.search(r"\w", seg.text[match.end() :])
                candidates.append((0 if leads or trails else 1, match))
        for rank, match in sorted(candidates, key=lambda c: c[0]):
            word = match.group("after") or match.group("before")
            if resolved := self._resolve(word):
                speaker, confidence = resolved
                confidence = confidence if rank == 0 else min(confidence, 0.6)
                return speaker, confidence, f"speech tag: {match.group(0)!r}"
        return None

    def _resolve(self, word: str) -> tuple[str, float] | None:
        if word == "I":
            return (self.cast.first_person, 1.0) if self.cast.first_person else None
        lowered = word.lower()
        if lowered in ("he", "she"):
            candidates = [
                char_id
                for char_id, char in self.cast.characters.items()
                if char_id != self.cast.first_person and char.pronoun in (lowered, None)
            ]
            if len(candidates) == 1:
                return candidates[0], 0.9
            recent = self._most_recent(candidates)
            return (recent, 0.7) if recent else None
        if lowered in self.names:
            return self.names[lowered], 1.0
        return None  # "i" in lowercase, or a name we don't know

    def _most_recent(self, candidates: list[str]) -> str | None:
        for pool in (self.lead, self.history, self.mentioned):
            for char_id in reversed(pool):
                if char_id in candidates:
                    return char_id
        return None

    def _turn_taking(self, quotes: list[Segment]) -> tuple[str, float, str]:
        """No tag: in a two-person exchange, it's the other person's turn."""
        addressed = {
            self.names[m.group(0).lower()]
            for q in quotes
            if self.mention
            for m in self.mention.finditer(q.text)
        }
        previous = self.history[-1] if self.history else None
        recent = list(dict.fromkeys(reversed(self.history)))
        others = [c for c in self.cast.characters if c not in recent]
        if self.cast.first_person in others:  # the narrator is usually in the scene
            others.remove(self.cast.first_person)
            others.insert(0, self.cast.first_person)
        for char_id in [*recent, *others]:
            if char_id != previous and char_id not in addressed:
                confidence = 0.65 if previous else 0.4
                return char_id, confidence, "no tag; alternating speakers"
        return UNKNOWN, 0.0, "no tag and no plausible speaker"
