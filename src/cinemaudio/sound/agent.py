"""The sound director agent: an LLM edits the rules draft, scene by scene (SND-1, AGT-1).

It runs on the shared agent loop with a small toolset. For each scene it sees the
timed lines, the sounds in the library, and the cues the rules director drafted,
then keeps, moves, swaps or removes them and adds what the rules missed. Its tools
validate every placement (the line must be in the scene, the sound must exist and
be the right type, a prompt needs a configured generator), so a bad call comes back
as an error the model can fix instead of a broken cue sheet.

**One scene at a time.** Each scene is its own short agent run. It sees the beds
still playing in from earlier scenes (it can fade them out but not remove them),
and its decision is checked against everything decided before it: the same effect
never repeats within 90 seconds, and the music keeps its timing rules across the
scene break.

**Paid once.** Each scene's decision is cached under what the agent saw: its task,
the exact timing of its lines, and the earlier cues that can affect it (the beds
around its start and the effects of the last 90 seconds). Times are measured from
the scene's start and cues are anchored to lines, so a resumed run, or a rerun after
one line elsewhere was re-recorded, reuses every scene it already paid for. A cached
decision is checked again against the cues now before it, and decided afresh only
if it no longer fits.

**Always a score.** A scene the agent can't decide (no decision within its steps, or
one still invalid after its retry) gets the rules draft instead, fitted to what the
earlier scenes decided (:mod:`cinemaudio.sound.fallback`), with a note in the stage
report. Provider errors (a bad key, no credit, the host is down) still stop the run,
so they can be fixed; the scenes already decided are cached and cost nothing next time.

It is opt-in (``providers.director = "<llm spec>"``); the rules director is the free
default and also the agent's starting point, so the agent only has to judge.
"""

from collections.abc import Callable, Iterable, Mapping
from typing import Literal, Self

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import ToolException
from pydantic import Field, model_validator

from cinemaudio.agents import AgentError, AgentSpec, run_agent
from cinemaudio.agents.trace import DecisionTrace, TraceStep
from cinemaudio.cache import ContentCache, content_key
from cinemaudio.schemas import (
    Anchor,
    Cue,
    CueSheet,
    CueType,
    GenerateRequest,
    LibraryRequest,
    MusicPlan,
    Scene,
    Script,
)
from cinemaudio.schemas._base import StrictModel, Tag
from cinemaudio.sound.assets import generator_kind
from cinemaudio.sound.director import (
    SCENE_LEAD_MS,
    SFX_REPEAT_GAP_MS,
    RulesDirector,
    ScoreResult,
    fade_out_under,
    nearby_cues,
    problems_after,
    rule_steps,
)
from cinemaudio.sound.fallback import fit_rules_scene
from cinemaudio.sound.library import Library, LibraryError
from cinemaudio.sound.music import MAX_BED_OVERLAP_MS, MIN_BED_MS, MIN_CHANGE_GAP_MS
from cinemaudio.sound.style import Style
from cinemaudio.sound.timeline import (
    ONE_SHOTS,
    SCENE_END_RING_MS,
    SPOT_EFFECT_MAX_MS,
    SPOT_EFFECT_MS,
    Span,
    Timeline,
)

INSTRUCTIONS = f"""\
You are the sound director for a full-cast audio drama. For one scene, decide the
music beds, ambience, spot effects and stingers. Sound must serve the story and
never cover the words: fewer, well-placed cues beat many.

You get the scene's lines with their start times (in seconds from the start of the
scene) and a draft cue list from a rule-based pass; the library's sounds are listed
below. Keep what works, then fix what doesn't with your
tools: move a cue to the word that causes the sound (`at_text`), swap a sound for a
better one (`search_library`), remove cues that don't fit, and add any the rules
missed. Keep a music bed under the dialogue for most of the scene. A bed may carry
on from an earlier scene (marked `from_earlier_scene`); you can't remove it, but to
change the music, place a new bed and the one playing fades out under it. Every
bed plays at least {MIN_BED_MS // 1000} seconds, the music changes at most once every
{MIN_CHANGE_GAP_MS // 1000} seconds, and two beds never play at once; your decision is
checked against all three. Every cue starts within its scene. Ambience usually runs
to the end of the scene (`until_scene_end`) and never past it. The library is small,
so never use the same spot effect twice within 90 seconds. Spot effects and stingers
play once and last 10 seconds at most. A `prompt` generates a new sound and costs the
user money: prefer a library `sound`, and generate at most 3 per scene.
Then submit a one-sentence summary of your sound design for the scene.
"""

VERSION = "7"
MAX_GENERATED_PER_SCENE = 3
"""Generated sounds cost money, so the agent may ask for only a few per scene."""
SCENE_CACHE = "score-scene"
"""Cache folder for each scene's decision."""


class SceneScoreDecision(StrictModel):
    """Finish the scene: one or two sentences on the sound design and why."""

    summary: str = Field(min_length=1, max_length=400)
    mood: list[Tag] = Field(default_factory=list, max_length=3)


class SceneScore(StrictModel):
    """One scene's decision as cached: its cues, its trace and any fallback note.

    ``cues`` holds every cue the scene decided: its own, and any bed from an earlier
    scene that it faded out or carried on. They replace the cues with the same ids.
    """

    cues: list[Cue]
    note: str = ""
    """Set when the scene fell back to the rules draft, and why."""
    trace: DecisionTrace


class SoundDirectorAgent:
    """A :class:`~cinemaudio.sound.director.SoundDirector` backed by a chat model."""

    def __init__(
        self,
        model: Callable[[], BaseChatModel],
        model_id: str,
        *,
        generators: Mapping[str, bool] | None = None,
        cache: ContentCache | None = None,
        cache_breakpoints: bool = False,
        max_steps: int = 16,
    ) -> None:
        """Set up the agent.

        ``generators`` says if ``music`` and ``sfx`` can generate; ``cache`` keeps each
        scene's decision so a resumed run never pays for it twice; ``cache_breakpoints``
        marks prompts for Anthropic's prompt cache.
        """
        self.model = model
        self.model_id = model_id
        self.generators = dict(generators or {})
        self.cache = cache
        self.cache_breakpoints = cache_breakpoints
        self.max_steps = max_steps

    def fingerprint(self) -> str:
        """Agent version, model and generators; part of the score cache key."""
        can = ",".join(sorted(k for k, v in self.generators.items() if v))
        return f"sound-agent/{VERSION}/{self.model_id}/{can}"

    def instructions(self, library: Library) -> str:
        """Return the fixed opening of every scene's call: the job and the library.

        The library is the same for every scene, so it sits here rather than in each
        task: the repeated opening is what providers bill at their cheaper cached rate.
        """
        sounds = [
            f"- {e.id} ({e.type.value}): {e.title}; {', '.join(e.moods)}" for e in library.entries()
        ]
        return "\n".join([INSTRUCTIONS, "Library:", *sounds])

    def score(
        self,
        script: Script,
        timeline: Timeline,
        library: Library,
        style: Style,
        plan: MusicPlan | None = None,
        *,
        retry_fallbacks: bool = False,
    ) -> ScoreResult:
        """Start from the rules draft (which follows ``plan``), then decide each scene.

        With ``retry_fallbacks`` (``run --fresh``), a scene whose cached decision is a
        rules fallback is asked again. Its new cues can change what the scenes after
        it see, so some of those may be asked again too; the rest are reused.
        """
        draft = RulesDirector().score(script, timeline, library, style, plan)
        if not style.any_sound:
            return ScoreResult(draft.cue_sheet, DecisionTrace(agent="sound_director"))
        drafted: dict[str, list[Cue]] = {}
        for cue in draft.cue_sheet.cues:
            drafted.setdefault(timeline.line_scene[cue.anchor.line_id], []).append(cue)
        why = rule_steps(draft.trace)
        instructions = self.instructions(library)
        model: BaseChatModel | None = None  # built on the first scene that isn't cached
        decided: dict[str, Cue] = {}  # every cue so far; a later scene may replace one
        spans: dict[str, Span] = {}  # where each decided cue plays, worked out once
        traces: list[DecisionTrace] = []
        notes: list[str] = []
        for scene in script.scenes():
            begins = timeline.scenes[scene.id].start_ms
            playing = [c for c in decided.values() if _plays_into(c, spans[c.id], begins)]
            carried = frozenset(c.id for c in playing)
            mine = [*playing, *drafted.get(scene.id, [])]  # a stable order: it is in the key
            task = describe_scene(scene, timeline, mine, style, carried)
            key = self._scene_key(
                instructions, task, scene, decided.values(), spans, timeline, library, style
            )
            near = _checked_against(list(decided.values()), spans, begins, timeline)
            done = self.cache.load_model(SCENE_CACHE, key, SceneScore) if self.cache else None
            if done is not None and not _still_fits(done.cues, near, decided, timeline):
                done = None  # what came before it changed in a way the key can't see
            if done is not None and done.note and retry_fallbacks:
                done = None  # it fell back to the rules; the model gets another try
            if done is None:
                model = model or self.model()
                done = self._scene_or_rules(
                    scene, mine, near, carried, timeline, library, style, model, why
                )
                if self.cache is not None:  # a fallback is cached too: its calls were paid for
                    self.cache.save_model(SCENE_CACHE, key, done)
            decided |= {c.id: c for c in done.cues}
            spans |= {c.id: timeline.cue_span(c) for c in done.cues}
            traces.append(done.trace)
            if done.note:
                notes.append(done.note)
        trace = DecisionTrace.merged("sound_director", traces)
        return ScoreResult(CueSheet(cues=list(decided.values())), trace, notes=notes)

    def _scene_key(
        self,
        instructions: str,
        task: str,
        scene: Scene,
        decided: Iterable[Cue],
        spans: Mapping[str, Span],
        timeline: Timeline,
        library: Library,
        style: Style,
    ) -> str:
        """Key a scene's decision by what the agent saw and what it is checked against."""
        begins = timeline.scenes[scene.id].start_ms

        def since(start: float, end: float) -> tuple[float, float]:
            return round(start - begins, 3), round(end - begins, 3)

        lines = [
            since(timeline.lines[line.id].start_ms, timeline.lines[line.id].end_ms)
            for line in scene.lines
        ]
        earlier = list(decided)
        nearby = [
            (cue, since(spans[cue.id].start_ms, spans[cue.id].end_ms))
            for cue in _nearby(earlier, spans, begins)
        ]
        # The first change has its own rule (25 s after the first bed, not 30 s after
        # the last change), so it matters whether zero, one or more beds came before.
        beds_before = min(2, sum(1 for c in earlier if c.type is CueType.MUSIC_BED))
        return content_key(
            self.fingerprint(),
            self.max_steps,
            instructions,
            task,
            lines,
            round(timeline.scenes[scene.id].duration_ms, 3),
            nearby,
            beds_before,
            style,
            library.fingerprint(),
        )

    def _scene_or_rules(
        self,
        scene: Scene,
        mine: list[Cue],
        near: list[Cue],
        carried: frozenset[str],
        timeline: Timeline,
        library: Library,
        style: Style,
        model: BaseChatModel,
        why: Mapping[str, TraceStep],
    ) -> SceneScore:
        """Let the agent decide the scene; fall back to the fitted rules draft if it can't.

        ``near`` is what the scene is checked against (:func:`_checked_against`).
        """
        earlier = [c for c in near if c.id not in carried]
        try:
            cues, trace = self._scene(
                scene, mine, earlier, timeline, library, style, model, carried
            )
        except AgentError as exc:
            note = f"{scene.id}: used the rules draft ({_first_line(exc)})"
            own = [c for c in mine if c.id not in carried]
            fit = fit_rules_scene(own, near, timeline)
            steps = [
                TraceStep(step=1, tool="rule:fallback", args={}, result=note, error=True),
                *(why[c.id] for c in fit.cues if c.id in why),
                *(
                    TraceStep(step=1, tool="rule:fit", args={}, result=change)
                    for change in fit.changes
                ),
            ]
            trace = DecisionTrace(
                agent="sound_director",
                steps=[s.model_copy(update={"step": n}) for n, s in enumerate(steps, 1)],
            )
            return SceneScore(cues=fit.cues, note=note, trace=trace)
        return SceneScore(cues=cues, trace=trace)

    def _scene(
        self,
        scene: Scene,
        draft: list[Cue],
        earlier: list[Cue],
        timeline: Timeline,
        library: Library,
        style: Style,
        model: BaseChatModel,
        carried: frozenset[str] = frozenset(),
    ) -> tuple[list[Cue], DecisionTrace]:
        """Let the agent edit one scene's cues; ``carried`` beds play in from earlier."""
        cues: dict[str, Cue] = {c.id: c for c in draft}
        lines = {line.id: line for line in scene.lines}
        span = timeline.scenes[scene.id]
        minutes = max(span.duration_ms / 60_000, 0.5)
        allowed = {
            CueType.MUSIC_BED: style.beds,
            CueType.AMBIENCE: style.ambience,
            CueType.STINGER: style.stingers,
            CueType.SFX: style.sfx_per_minute > 0,
        }
        counter = iter(range(1, 1000))
        # Beds as they were before any fade, and the beds the agent placed, in order.
        # Fades are always worked out again from these, so removing a bed can never
        # bring back a length that another placed bed has since cut short.
        as_drafted: dict[str, Cue] = {c.id: c for c in draft if c.type is CueType.MUSIC_BED}
        placed_beds: list[str] = []

        def refade() -> list[str]:
            """Reset every bed, fade each under the placed beds; return the beds cut short."""
            before = {cid: c.duration_ms for cid, c in cues.items()}
            for cid, original in as_drafted.items():
                if cid in cues:
                    cues[cid] = original
            for cid in placed_beds:
                fade_out_under(cues[cid], cues, timeline)
            return [
                cid
                for cid in as_drafted
                if cid in cues
                and cues[cid].duration_ms != as_drafted[cid].duration_ms
                and cues[cid].duration_ms != before.get(cid)
            ]

        def search_library(
            type: CueType, mood: str = "", keywords: str = ""
        ) -> list[dict[str, object]]:
            """Find sounds of a type (music_bed, ambience, sfx, stinger) by mood or words."""
            hits = library.search(type, moods=mood.split(), keywords=[keywords], limit=6)
            return [
                {"sound": h.entry.id, "title": h.entry.title, "moods": h.entry.moods, "why": h.why}
                for h in hits
            ]

        def get_scene_timing() -> list[dict[str, object]]:
            """Every line in the scene with its start and end, in seconds from the scene's start."""
            return [
                {
                    "line_id": line.id,
                    "start_s": round((timeline.lines[line.id].start_ms - span.start_ms) / 1000, 2),
                    "end_s": round((timeline.lines[line.id].end_ms - span.start_ms) / 1000, 2),
                }
                for line in scene.lines
            ]

        def place_cue(
            type: CueType,
            line_id: str,
            sound: str | None = None,
            prompt: str | None = None,
            at_text: str | None = None,
            offset_ms: int = 0,
            duration_ms: int | None = None,
            until_scene_end: bool = False,
            intensity: float = 0.7,
            mood: list[str] | None = None,
        ) -> str:
            """Place a cue on a line: a library `sound` id, or a `prompt` to generate one.

            `at_text` starts it at that phrase in the line (else `offset_ms` from the line's
            start; negative starts earlier). Give `duration_ms`, or `until_scene_end`.
            """
            if line_id not in lines:
                raise ToolException(f"{line_id} isn't a line in this scene")
            if not allowed[type]:
                raise ToolException(f"the {style.name.value} style allows no {type.value} cues")
            if (sound is None) == (prompt is None):
                raise ToolException("give exactly one of `sound` or `prompt`")
            if sound is not None:
                try:
                    entry = library.get(sound)
                except LibraryError as exc:
                    raise ToolException(str(exc)) from None
                if entry.type is not type:
                    raise ToolException(f"{sound} is a {entry.type.value}, not a {type.value}")
                request: LibraryRequest | GenerateRequest = LibraryRequest(query=sound)
            else:
                if not self.generators.get(generator_kind(type)):
                    raise ToolException("no generator is configured; use a library `sound`")
                request = GenerateRequest(prompt=prompt or "")
            if at_text:
                at = lines[line_id].text.lower().find(at_text.lower())
                if at < 0:
                    raise ToolException(f"{at_text!r} isn't in {line_id}")
                line_span = timeline.lines[line_id]
                offset_ms = round(line_span.duration_ms * at / len(lines[line_id].text))
            length: int | Literal["scene_end"]
            if type in ONE_SHOTS and (until_scene_end or (duration_ms or 0) > SPOT_EFFECT_MAX_MS):
                raise ToolException(
                    f"a {type.value} plays once; keep it to {SPOT_EFFECT_MAX_MS // 1000} s or less"
                )
            if until_scene_end:
                length = "scene_end"
            elif duration_ms is not None:
                length = duration_ms
            elif type in ONE_SHOTS:
                length = SPOT_EFFECT_MS
            else:
                raise ToolException("give `duration_ms` or set `until_scene_end`")
            begins = timeline.lines[line_id].start_ms + offset_ms - span.start_ms
            if not -SCENE_LEAD_MS <= begins <= span.duration_ms:
                raise ToolException(
                    f"that starts {begins / 1000:.0f} s from the scene's start, outside the "
                    f"scene; start it within the scene (at most {SCENE_LEAD_MS // 1000} s early)"
                )
            if (
                type is CueType.AMBIENCE
                and isinstance(length, int)
                and begins + length > span.duration_ms + SCENE_END_RING_MS
            ):
                raise ToolException(
                    "ambience ends with its scene: set `until_scene_end` or a shorter `duration_ms`"
                )
            cue_id = f"{scene.id}-ai{next(counter):02d}"
            try:
                cue = Cue(
                    id=cue_id,
                    type=type,
                    anchor=Anchor(line_id=line_id, offset_ms=offset_ms),
                    duration_ms=length,
                    intensity=intensity,
                    mood=mood or [],
                    request=request,
                )
            except ValueError as exc:
                raise ToolException(str(exc)) from None
            cues[cue_id] = cue
            faded: list[str] = []
            if type is CueType.MUSIC_BED:
                as_drafted[cue_id] = cue
                placed_beds.append(cue_id)
                faded = refade()
            return f"placed {cue_id}" + (
                f"; {', '.join(faded)} now fade out under it" if faded else ""
            )

        def remove_cue(cue_id: str) -> str:
            """Remove a cue (a drafted one or one you placed) by its id."""
            if cue_id in carried:
                raise ToolException(
                    f"{cue_id} plays from an earlier scene; place a new bed to change the music"
                )
            if cues.pop(cue_id, None) is None:
                raise ToolException(f"no cue {cue_id}; current cues: {', '.join(cues) or 'none'}")
            as_drafted.pop(cue_id, None)
            if cue_id in placed_beds:
                placed_beds.remove(cue_id)
            refade()  # the beds it cut short play on, unless a later bed still cuts them
            return f"removed {cue_id}"

        def list_cues() -> list[dict[str, object]]:
            """List the scene's cues as they stand now."""
            return [_describe(c, c.id in carried) for c in cues.values()]

        sfx_limit = int(style.sfx_per_minute * minutes) + 1

        class CheckedDecision(SceneScoreDecision):
            @model_validator(mode="after")
            def _within_style(self) -> Self:
                sfx = sum(1 for c in cues.values() if c.type is CueType.SFX)
                if sfx > sfx_limit:
                    raise ValueError(
                        f"{sfx} spot effects is more than the {style.name.value} style allows "
                        f"for this scene ({sfx_limit}); remove some first"
                    )
                generated = sum(1 for c in cues.values() if isinstance(c.request, GenerateRequest))
                if generated > MAX_GENERATED_PER_SCENE:
                    raise ValueError(
                        f"{generated} generated sounds is more than {MAX_GENERATED_PER_SCENE} "
                        "per scene; use library sounds for the rest"
                    )
                if problems := problems_after(list(cues.values()), earlier, timeline):
                    raise ValueError("; ".join(problems))
                return self

        spec = AgentSpec(
            name="sound_director",
            instructions=self.instructions(library),
            decision=CheckedDecision,
            tools=(search_library, get_scene_timing, place_cue, remove_cue, list_cues),
            max_steps=self.max_steps,
        )
        task = describe_scene(scene, timeline, list(cues.values()), style, carried)
        result = run_agent(spec, model, task, cache_breakpoints=self.cache_breakpoints)
        return list(cues.values()), result.trace


def _plays_into(cue: Cue, span: Span, at_ms: float) -> bool:
    """Check whether ``cue`` is a bed that started before ``at_ms`` and plays on past it."""
    if cue.type is not CueType.MUSIC_BED:
        return False
    return span.start_ms < at_ms and span.end_ms > at_ms + MAX_BED_OVERLAP_MS


def _checked_against(
    decided: list[Cue], spans: Mapping[str, Span], begins: float, timeline: Timeline
) -> list[Cue]:
    """Pick the earlier cues a scene starting at ``begins`` is checked against.

    Its own cues start at most :data:`SCENE_LEAD_MS` early (the scene-bound rule), and
    the only earlier cues it can change are beds still playing then, so the window
    starts at whichever of those starts first. Every check of the scene (the agent's
    decision, the fallback, a cached decision) then looks at this list alone, which
    gives the same verdict as the whole book so far (:func:`problems_after`).
    """
    earliest = begins - SCENE_LEAD_MS
    reach = [
        spans[c.id].start_ms
        for c in decided
        if c.type is CueType.MUSIC_BED and spans[c.id].end_ms > earliest - MAX_BED_OVERLAP_MS
    ]
    return nearby_cues(decided, min([earliest, *reach]), timeline, spans)


def _still_fits(
    cues: list[Cue], near: list[Cue], decided: dict[str, Cue], timeline: Timeline
) -> bool:
    """Check that a cached scene still fits the cues now decided before it."""
    known = {c.id for c in near}
    if any(c.id in decided and c.id not in known for c in cues):
        return False  # it changes an earlier cue outside the window: decide it afresh
    return not problems_after(cues, near, timeline)


def _nearby(decided: list[Cue], spans: Mapping[str, Span], begins: float) -> list[Cue]:
    """Pick the earlier cues that go into a scene's cache key.

    Spot effects of the last :data:`SFX_REPEAT_GAP_MS`, the latest bed and any bed
    ending near the scene's start: what the agent's choices can depend on. It is
    narrower than :func:`_checked_against` on purpose, so an edit further back
    doesn't re-pay the scene; a cached decision is still checked against the full
    window before it is reused.
    """
    beds = sorted(
        (c for c in decided if c.type is CueType.MUSIC_BED), key=lambda c: spans[c.id].start_ms
    )
    latest = beds[-1].id if beds else None
    out = []
    for cue in decided:
        span = spans[cue.id]
        if (cue.type is CueType.SFX and span.start_ms > begins - SFX_REPEAT_GAP_MS) or (
            cue.type is CueType.MUSIC_BED
            and (cue.id == latest or span.end_ms > begins - MIN_CHANGE_GAP_MS)
        ):
            out.append(cue)
    return out


def _first_line(exc: Exception, limit: int = 200) -> str:
    """Return the start of an error message, short enough for a progress line."""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _describe(cue: Cue, carried: bool = False) -> dict[str, object]:
    request = cue.request
    what = request.query if isinstance(request, LibraryRequest) else f"generate: {request.prompt}"
    extra: dict[str, object] = {"from_earlier_scene": True} if carried else {}
    return {
        "id": cue.id,
        "type": cue.type.value,
        "line_id": cue.anchor.line_id,
        "offset_ms": cue.anchor.offset_ms,
        "duration_ms": cue.duration_ms,
        "intensity": cue.intensity,
        "sound": what,
        **extra,
    }


def describe_scene(
    scene: Scene,
    timeline: Timeline,
    draft: list[Cue],
    style: Style,
    carried: frozenset[str] = frozenset(),
) -> str:
    """Write the task: style limits, the timed lines and the draft cues.

    Times are seconds from the scene's start, so the task (and its cache key) stays
    the same when a line in an earlier scene is re-recorded and everything shifts.
    """
    parts = [
        f"Scene {scene.id} ({timeline.scenes[scene.id].duration_ms / 1000:.0f} s). "
        f"Style: {style.name.value} (beds {style.beds}, ambience {style.ambience}, "
        f"stingers {style.stingers}, at most {style.sfx_per_minute:g} spot effects a minute).",
        "",
        "Lines:",
    ]
    begins = timeline.scenes[scene.id].start_ms
    for line in scene.lines:
        start = (timeline.lines[line.id].start_ms - begins) / 1000
        parts.append(f"[{line.id}] {start:7.1f}s {line.speaker}: {line.text}")
    parts += ["", "Draft cues:"]
    parts += [str(_describe(c, c.id in carried)) for c in draft] or ["(none)"]
    return "\n".join(parts)
