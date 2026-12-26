"""The tone agent: an LLM writes the music plan, chapter by chapter (opt-in).

It reads one chapter at a time, scene by scene, and says what the music should feel
like at the start of every scene and wherever the tone turns inside one: a short
tone line, a mood from :class:`~cinemaudio.schemas.Mood`, energy, tempo, and whether
the turn is a reveal, an attack or a gradual shift. The score stage then applies the
hard timing rules, so the agent describes and never has to count seconds.

**Earlier chapters as context, at the cached rate.** Every chapter is one call in a
single growing conversation: the same instructions (with the mood list, the book's
title and synopsis) come first, then each earlier chapter's task and the answer the
agent gave, then the new chapter. Each call's prompt therefore begins with the whole
previous prompt, which providers bill at their cheaper cached rate (OpenAI-compatible
hosts like DeepSeek and Kimi do this by themselves; Anthropic gets explicit cache
breakpoints). When that history passes :data:`MAX_HISTORY_CHARS`, the conversation
starts again with a short recap of the last :data:`RECAP_CHAPTERS` chapters, so a long
novel never outgrows the model's context window.

**Paid once.** Each chapter's answer is cached under its exact prompt (the
instructions, the history before it and its task). A run that fails partway, or a
rerun after a later chapter changes, reuses every chapter it already paid for, and
the history it rebuilds is the same, so the conversation still matches what the
host has cached.

**Always a plan.** A chapter whose decision is still invalid after its retry falls
back to the keyword rules, with a note in the stage report, so one bad answer can't
stop a book-length run. Opt in with ``providers.tone = "<llm spec>"``.
"""

from collections.abc import Callable
from typing import Literal, Self

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import Field, model_validator

from cinemaudio.agents import AgentError, AgentSpec, run_agent
from cinemaudio.agents.trace import DecisionTrace, TraceStep
from cinemaudio.cache import ContentCache, content_key
from cinemaudio.schemas import Change, Chapter, Mood, MusicPlan, MusicSegment, Script, Tempo
from cinemaudio.schemas._base import Id, StrictModel
from cinemaudio.sound.music import CONFIDENT_SHIFT, MIN_BED_MS, MIN_CHANGE_GAP_MS
from cinemaudio.sound.tone import ToneResult, scene_segments

VERSION = "1"
MAX_HISTORY_CHARS = 200_000
"""Earlier chapters kept in the conversation, in characters (about 50k tokens)."""
RECAP_CHAPTERS = 3
"""Chapters summarized when the conversation starts again."""

MOOD_GUIDE: dict[Mood, str] = {
    Mood.CALM: "still, peaceful, reflective; nothing is pressing",
    Mood.WARM: "friendly, homely, affectionate, hopeful",
    Mood.PLAYFUL: "light, comic, witty, mischievous",
    Mood.ROMANTIC: "tender, longing, intimate",
    Mood.INTRIGUE: "curious, mysterious, a puzzle being worked out",
    Mood.TENSE: "suspense, dread, danger that hasn't struck yet",
    Mood.ACTION: "a chase, a fight, things happening fast",
    Mood.SOMBER: "sad, grave, grieving, regretful",
}

INSTRUCTIONS = f"""\
You are the music supervisor for a full-cast audio drama. For each chapter you get
its scenes, line by line, and you write the music plan: what the score should feel
like at the start of every scene and wherever the tone clearly turns inside a scene.

For each entry give the line id where it starts, a short tone line (under 15 words,
like "quiet dread as the letter is opened"), a mood, an energy from 1 (barely moving)
to 5 (driving), a tempo (slow, medium or fast), and why. Every scene's first line gets
an entry with change "opening". Inside a scene, add an entry only for a real turn:
"reveal" (a secret or truth comes out), "attack" (sudden violence or alarm) or
"shift" (the mood moves more slowly), with your confidence from 0 to 1. Shifts below
{CONFIDENT_SHIFT} are ignored. The music can change at most once every
{MIN_CHANGE_GAP_MS // 1000} seconds of audio (about 400 words) and each piece plays at
least {MIN_BED_MS // 1000} seconds, so a turn every few lines will not be heard. Fewer,
clearer turns are better.

Moods:
{chr(10).join(f"- {mood.value}: {how}" for mood, how in MOOD_GUIDE.items())}

Earlier chapters and your plans for them come before the current one; keep the
music's story consistent with them. Also give a one or two sentence summary of what
happens in the chapter, for the chapters after it.
"""


class ToneTurn(StrictModel):
    """One entry of the music plan."""

    line_id: Id
    tone: str = Field(min_length=1, max_length=160)
    mood: Mood
    energy: int = Field(ge=1, le=5)
    tempo: Tempo
    change: Literal["opening", "reveal", "attack", "shift"]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    why: str = Field(default="", max_length=300)


class ChapterToneDecision(StrictModel):
    """Submit the chapter's music plan, in reading order, and a short chapter summary."""

    segments: list[ToneTurn] = Field(min_length=1)
    summary: str = Field(default="", max_length=400)


class ChapterTone(StrictModel):
    """A chapter's plan as cached: its segments, summary, trace and any fallback note."""

    segments: list[MusicSegment]
    summary: str = ""
    note: str = ""
    """Set when the chapter fell back to the keyword rules, and why."""
    trace: DecisionTrace | None = None


class ToneAgent:
    """A :class:`~cinemaudio.sound.tone.Toner` backed by a chat model."""

    def __init__(
        self,
        model: Callable[[], BaseChatModel],
        model_id: str,
        *,
        title: str,
        synopsis: str = "",
        cache_breakpoints: bool = False,
        cache: ContentCache | None = None,
        max_steps: int = 4,
    ) -> None:
        """Set up the agent.

        ``cache_breakpoints`` marks prompts for Anthropic's prompt cache; ``cache`` keeps
        each chapter's answer so a resumed run never pays for it twice.
        """
        self.model = model
        self.model_id = model_id
        self.title = title
        self.synopsis = synopsis
        self.cache_breakpoints = cache_breakpoints
        self.cache = cache
        self.max_steps = max_steps

    def fingerprint(self) -> str:
        """Agent version, model and the book's context; part of the tone cache key."""
        context = content_key(self.title, self.synopsis)[:12]
        return f"tone-agent/{VERSION}/{self.model_id}/{context}"

    def instructions(self) -> str:
        """Return the fixed opening of every call: the job, the moods and the book."""
        book = f"The book: {self.title}."
        if self.synopsis:
            book += f" {self.synopsis}"
        return f"{INSTRUCTIONS}\n{book}"

    def tone(self, script: Script) -> ToneResult:
        """Plan every chapter in one conversation, restarting it when it gets long."""
        model: BaseChatModel | None = None  # built on the first chapter that isn't cached
        trace = DecisionTrace(agent="tone")
        segments: list[MusicSegment] = []
        notes: list[str] = []
        history: list[BaseMessage] = []
        summaries: list[str] = []
        size = 0
        for number, chapter in enumerate(script.chapters):
            recap = None
            if size > MAX_HISTORY_CHARS:
                history, size = [], 0
                recap = summaries[-RECAP_CHAPTERS:]
            task = describe_chapter(chapter, recap)
            key = content_key(
                VERSION, self.model_id, self.instructions(), [m.content for m in history], task
            )
            done = self.cache.load_model("tone-chapter", key, ChapterTone) if self.cache else None
            if done is None:
                model = model or self.model()
                done = self._chapter_or_rules(chapter, number == 0, task, history, model)
                if self.cache is not None:  # a fallback is cached too: its calls were paid for
                    self.cache.save_model("tone-chapter", key, done)
            planned, summary = done.segments, done.summary
            if done.note:
                notes.append(done.note)
            if done.trace is not None:
                trace = DecisionTrace.merged("tone", [trace, done.trace])
            segments += planned
            answer = _answer_text(planned, summary)
            history += [HumanMessage(task), AIMessage(answer)]
            size += len(task) + len(answer)
            summaries.append(f"{chapter.id}: {summary or _mood_line(planned)}")
        return ToneResult(MusicPlan(segments=segments), trace, notes=notes)

    def _chapter_or_rules(
        self,
        chapter: Chapter,
        first_chapter: bool,
        task: str,
        history: list[BaseMessage],
        model: BaseChatModel,
    ) -> ChapterTone:
        """Ask the model for the chapter's plan; fall back to the rules if it can't give one."""
        try:
            planned, summary, steps = self._chapter(chapter, first_chapter, task, history, model)
        except AgentError as exc:
            note = f"{chapter.id}: used the keyword rules ({exc})"
            fallback = DecisionTrace(
                agent="tone",
                steps=[TraceStep(step=1, tool="rule:tone", args={}, result=note, error=True)],
            )
            return ChapterTone(
                segments=_rules_fallback(chapter, first_chapter), note=note, trace=fallback
            )
        return ChapterTone(segments=planned, summary=summary, trace=steps)

    def _chapter(
        self,
        chapter: Chapter,
        first_chapter: bool,
        task: str,
        history: list[BaseMessage],
        model: BaseChatModel,
    ) -> tuple[list[MusicSegment], str, DecisionTrace]:
        lines = [line.id for scene in chapter.scenes for line in scene.lines]
        order = {line_id: i for i, line_id in enumerate(lines)}
        openings = {scene.lines[0].id: scene.id for scene in chapter.scenes}
        scene_of = {line.id: scene.id for scene in chapter.scenes for line in scene.lines}

        class CheckedDecision(ChapterToneDecision):
            __doc__ = ChapterToneDecision.__doc__  # the model reads it as the tool's purpose

            @model_validator(mode="after")
            def _fits(self) -> Self:
                ids = [s.line_id for s in self.segments]
                problems = []
                if unknown := [i for i in ids if i not in order]:
                    problems.append(f"not lines of this chapter: {', '.join(unknown)}")
                elif [order[i] for i in ids] != sorted({order[i] for i in ids}):
                    problems.append("entries must be in reading order, one per line at most")
                if missing := [i for i in openings if i not in ids]:
                    problems.append(
                        f"no opening entry for the scenes starting at {', '.join(missing)}"
                    )
                if wrong := [
                    s.line_id
                    for s in self.segments
                    if (s.change == "opening") != (s.line_id in openings)
                ]:
                    problems.append(
                        "use change 'opening' exactly on each scene's first line: "
                        + ", ".join(wrong)
                    )
                if problems:
                    raise ValueError("; ".join(problems))
                return self

        spec = AgentSpec(
            name="tone",
            instructions=self.instructions(),
            decision=CheckedDecision,
            max_steps=self.max_steps,
        )
        result = run_agent(
            spec, model, task, history=history, cache_breakpoints=self.cache_breakpoints
        )
        planned = []
        count: dict[str, int] = {}
        for turn in result.decision.segments:
            scene_id = scene_of[turn.line_id]
            count[scene_id] = count.get(scene_id, 0) + 1
            opening = turn.change == "opening"
            change = (
                (Change.START if first_chapter and turn.line_id == lines[0] else Change.SCENE_BREAK)
                if opening
                else Change(turn.change)
            )
            planned.append(
                MusicSegment(
                    id=f"{scene_id}-m{count[scene_id]:02d}",
                    scene_id=scene_id,
                    line_id=turn.line_id,
                    tone=turn.tone,
                    mood=turn.mood,
                    energy=turn.energy,
                    tempo=turn.tempo,
                    change=change,
                    confidence=1.0 if opening else turn.confidence,
                    evidence=turn.why[:400],
                )
            )
        return planned, result.decision.summary, result.trace


def describe_chapter(chapter: Chapter, recap: list[str] | None = None) -> str:
    """Write one chapter's task: its scenes and lines, after a recap if the talk restarted."""
    parts = []
    if recap:
        parts += ["The story so far (earlier chapters):", *recap, ""]
    parts.append(f"Chapter {chapter.id}" + (f": {chapter.title}" if chapter.title else ""))
    for scene in chapter.scenes:
        parts += ["", f"Scene {scene.id}" + (f" ({scene.title})" if scene.title else "")]
        parts += [f"[{line.id}] {line.speaker}: {line.text}" for line in scene.lines]
    return "\n".join(parts)


def _rules_fallback(chapter: Chapter, first_chapter: bool) -> list[MusicSegment]:
    out = []
    for index, scene in enumerate(chapter.scenes):
        opening = Change.START if first_chapter and index == 0 else Change.SCENE_BREAK
        out += scene_segments(scene, opening)
    return out


def _answer_text(planned: list[MusicSegment], summary: str) -> str:
    """Write the answer as later calls see it in their history: compact and stable."""
    entries = "\n".join(
        f"{s.line_id}: {s.mood.value}, energy {s.energy}, {s.tempo.value}, {s.change.value} "
        f"({s.confidence:.2f}): {s.tone}"
        for s in planned
    )
    return f"Music plan:\n{entries}\nSummary: {summary or 'none'}"


def _mood_line(planned: list[MusicSegment]) -> str:
    return "moods " + ", ".join(dict.fromkeys(s.mood.value for s in planned))
