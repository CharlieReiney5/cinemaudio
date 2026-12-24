"""Split each chapter into scenes (the segment_scenes stage).

Adaptation produces one scene per chapter. This stage cuts each chapter where the
story moves on, so the music, ambience and sound director can follow real scenes.
It only *regroups* lines: their ids, text, speakers and source spans never change,
so cached voice audio stays valid and the script stays verbatim (FIC-2).

Two splitters share the :class:`SceneSplitter` contract:

* :class:`RulesSceneSplitter` (here): free and deterministic. It always breaks at a
  scene-break marker (an ornament like ``* * *``) and at a section heading (``II.``,
  ``Chapter 3``). It also breaks where a paragraph opens on a jump in time or place
  ("The next morning", "An hour later", "When we reached the station") or follows a
  wide blank gap, but only when both scenes would be long enough to matter
  (:data:`MIN_SOFT_SCENE_CHARS`), so a passing "that evening" doesn't chop a scene.
* :class:`~cinemaudio.fiction.scene_agent.SceneAgent`: an LLM picks the soft breaks;
  the markers and headings above are always kept.
"""

import bisect
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from cinemaudio.fiction.segment import CLOSE, OPEN, STRAIGHT
from cinemaudio.ingest import SourceChapter
from cinemaudio.schemas import Chapter, Scene, Script, ScriptLine

if TYPE_CHECKING:
    from cinemaudio.agents import DecisionTrace

RULES_VERSION = "1"
MIN_SOFT_SCENE_CHARS = 1_500
"""A soft break needs at least this much text on each side (about 100 s of speech)."""

_SPEAKABLE = re.compile(r"\w")
_SECTION = re.compile(
    r"^(?:[IVXLC]+|\d+)\.?$|^(?:chapter|part|book|section)\s+[\w-]+\b", re.IGNORECASE
)
_NUM = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_CLOCK = rf"(?:(?:a quarter|half|twenty minutes|ten minutes)[ -](?:past|to) )?{_NUM}"
_OCLOCK = r" o['\u2019]clock"
_SPAN = r"(?:moments?|minutes?|hours?|days?|weeks?|months?|years?)"
_SEASON = (
    r"(?:spring|summer|autumn|fall|winter|january|february|march|april|may|june|july"
    r"|august|september|october|november|december)"
)
_TIME_OR_PLACE = re.compile(
    r"^(?:"
    r"(?:on )?the (?:next|following) (?:morning|day|evening|night|afternoon|week)"
    r"|(?:early|late) (?:the )?next (?:morning|day)"
    r"|(?:that|this) (?:same )?(?:evening|night|morning|afternoon)"
    r"|one (?:night|morning|evening|afternoon|day)"
    rf"|(?:some |about )?(?:{_NUM}|a few|several|some|many) {_SPAN}(?: or so)?"
    r" (?:later|afterwards?|passed)"
    rf"|{_SPAN} (?:later|passed)"
    r"|meanwhile|at (?:dawn|daybreak|sunrise|sunset|dusk|noon|midnight)"
    r"|(?:at|about|by|until|till|just before|shortly (?:before|after)|a little (?:before|after))"
    rf" {_CLOCK}{_OCLOCK}"
    rf"|it was (?:close upon|nearly|almost|just|already|after|past|about) {_CLOCK}"
    rf"|it was (?:a quarter|half)[ -](?:past|to) {_NUM}"
    rf"|it was {_CLOCK}{_OCLOCK}"
    r"|it was an? (?:\w+ )?(?:morning|night|evening|afternoon|day) "
    rf"|it was (?:in|early in|late in) (?:the )?{_SEASON}"
    r"|when (?:i|we|he|she|they) (?:reached|arrived|returned|got back|came back|awoke|woke)"
    r")\b",
    re.IGNORECASE,
)
_QUOTES = (OPEN, CLOSE, STRAIGHT)


@dataclass(frozen=True, slots=True)
class SceneBreak:
    """Start a new scene at ``line_id``, and why."""

    line_id: str
    reason: str
    hard: bool = False
    """A marker or heading: kept whatever any splitter decides."""
    title: str | None = None


@dataclass
class SplitResult:
    """Where one chapter breaks into scenes."""

    breaks: list[SceneBreak]
    trace: "DecisionTrace | None" = None


class SceneSplitter(Protocol):
    """Decides where each chapter's scenes start."""

    def fingerprint(self) -> str:
        """Identity and version; part of the scene cache key."""
        ...

    def split(self, chapter: Chapter, source: SourceChapter) -> SplitResult:
        """Return the scene breaks for ``chapter`` (whose lines come from ``source``)."""
        ...


@dataclass(frozen=True, slots=True)
class Candidate:
    """A line that opens a paragraph, so a scene could start there."""

    index: int
    line: ScriptLine
    paragraph: int
    """The source paragraph the line opens."""
    chars_before: int
    """Characters of the chapter's lines before this one."""
    heading: bool
    hard: SceneBreak | None
    soft: str | None
    """Why a rules split would break here if the scenes are long enough, else ``None``."""


@dataclass
class _Chapter:
    """A chapter's lines with what the splitters need to know about each."""

    lines: list[ScriptLine]
    candidates: list[Candidate] = field(default_factory=list)
    headings: set[str] = field(default_factory=set)
    """Ids of lines that are headings."""
    total_chars: int = 0

    def keep_real_scenes(self, breaks: Sequence[SceneBreak]) -> list[SceneBreak]:
        """Drop breaks that would leave a scene holding only headings.

        A chapter title above a section number ("I. A SCANDAL IN BOHEMIA", then
        "I.") is one scene opening, not two. The section's title is kept.
        """
        wanted = {b.line_id: b for b in breaks}
        kept: list[SceneBreak] = []
        only_headings = True
        for line in self.lines:
            cut = wanted.get(line.id)
            if cut is not None and not only_headings:
                kept.append(cut)
                only_headings = True
            if line.id not in self.headings:
                only_headings = False
        return kept


def analyse(chapter: Chapter, source: SourceChapter) -> _Chapter:
    """Find every line where a scene could start, with the rules' view of it."""
    lines = [line for scene in chapter.scenes for line in scene.lines]
    info = _Chapter(lines=lines, total_chars=sum(len(line.text) for line in lines))
    chars = 0
    previous_paragraph = None
    for index, line in enumerate(lines):
        paragraph = source.paragraph_at(line.source.start) if line.source else None
        opens = paragraph is not None and paragraph != previous_paragraph
        if opens and paragraph is not None:
            here = source.paragraphs[paragraph]
            if here.heading and _SPEAKABLE.search(source.text[here.start : here.end]):
                info.headings.add(line.id)
            if index > 0:
                between = range((previous_paragraph or 0) + 1, paragraph + 1)
                info.candidates.append(_candidate(index, line, chars, source, between))
        if paragraph is not None:
            previous_paragraph = paragraph
        chars += len(line.text)
    return info


def _candidate(
    index: int, line: ScriptLine, chars: int, source: SourceChapter, between: range
) -> Candidate:
    here = source.paragraphs[between[-1]]
    text = source.text[here.start : here.end]
    heading = here.heading and bool(_SPEAKABLE.search(text))
    skipped = [source.text[p.start : p.end] for p in source.paragraphs[between.start : between[-1]]]
    hard = None
    if ornament := next((t for t in skipped if not _SPEAKABLE.search(t)), None):
        hard = SceneBreak(line.id, f"scene-break marker {ornament!r}", hard=True)
    elif heading and _SECTION.match(text):
        hard = SceneBreak(line.id, f"section heading {text!r}", hard=True, title=text)
    soft = None
    if hard is None and not heading:
        if (match := _TIME_OR_PLACE.match(text)) and line.text.startswith(text[:20]):
            soft = f'time or place moves on: "{match.group(0)}"'
        elif here.break_before and not text.startswith(_QUOTES):
            soft = "wide gap in the text"
    return Candidate(index, line, between[-1], chars, heading, hard, soft)


class RulesSceneSplitter:
    """Markers, headings, and jumps in time or place. No model, no keys."""

    name = "rules"

    def fingerprint(self) -> str:
        """Identity for the scene cache key."""
        return f"scenes-rules/{RULES_VERSION}"

    def split(self, chapter: Chapter, source: SourceChapter) -> SplitResult:
        """Break at every marker and heading, and at soft breaks between long scenes."""
        info = analyse(chapter, source)
        hard_at = [c.chars_before for c in info.candidates if c.hard is not None]
        breaks: list[SceneBreak] = []
        scene_start = 0
        for cand in info.candidates:
            if cand.hard is not None:
                breaks.append(cand.hard)
                scene_start = cand.chars_before
            elif cand.soft is not None:
                at = cand.chars_before
                after = bisect.bisect_right(hard_at, at)
                scene_end = hard_at[after] if after < len(hard_at) else info.total_chars
                if long_enough(at - scene_start) and long_enough(scene_end - at):
                    breaks.append(SceneBreak(cand.line.id, cand.soft))
                    scene_start = at
        return SplitResult(breaks=info.keep_real_scenes(breaks))


def long_enough(chars: int) -> bool:
    """Whether a scene of ``chars`` characters is long enough for a soft break."""
    return chars >= MIN_SOFT_SCENE_CHARS


def regroup(chapter: Chapter, breaks: Sequence[SceneBreak]) -> Chapter:
    """Rebuild ``chapter`` with a scene starting at each break.

    Every line stays exactly as it was, in order, and line ids never change, so the
    voice cache and cue anchors still match. The chapter's mood tags (from the
    scriptwriter) go on every scene.
    """
    lines = [line for scene in chapter.scenes for line in scene.lines]
    mood = next((s.mood for s in chapter.scenes if s.mood), [])
    by_line = {b.line_id: b for b in breaks}
    groups: list[tuple[list[ScriptLine], SceneBreak | None]] = [([], None)]
    for line in lines:
        cut = by_line.get(line.id)
        if cut is not None and groups[-1][0]:
            groups.append(([], cut))
        groups[-1][0].append(line)
    scenes: list[Scene] = []
    for lines_in, cut in groups:
        number = len(scenes) + 1
        scenes.append(
            Scene(
                id=f"{chapter.id}-sc{number:02d}",
                title=cut.title if cut else None,
                mood=mood,
                lines=lines_in,
            )
        )
    return chapter.model_copy(update={"scenes": scenes})


def split_script(
    script: Script,
    sources: dict[str, SourceChapter],
    splitter: SceneSplitter,
) -> tuple[Script, list[SplitResult]]:
    """Split every chapter of ``script`` with ``splitter``; return it with each result."""
    chapters, results = [], []
    for chapter in script.chapters:
        result = splitter.split(chapter, sources[chapter.id])
        chapters.append(regroup(chapter, result.breaks))
        results.append(result)
    return script.model_copy(update={"chapters": chapters}), results


def same_lines(before: Script, after: Script) -> bool:
    """Check that ``after`` has exactly ``before``'s lines, in the same order."""
    return list(before.lines()) == list(after.lines())
