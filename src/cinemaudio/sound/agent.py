"""The sound director agent: an LLM edits the rules draft, scene by scene (SND-1, AGT-1).

It runs on the shared agent loop with a small toolset. For each scene it sees the
timed lines, the sounds in the library, and the cues the rules director drafted,
then keeps, moves, swaps or removes them and adds what the rules missed. Its tools
validate every placement (the line must be in the scene, the sound must exist and
be the right type, a prompt needs a configured generator), so a bad call comes back
as an error the model can fix instead of a broken cue sheet.

It is opt-in (``providers.director = "anthropic:..."``); the rules director is the
free default and also the agent's starting point, so the agent only has to judge.
"""

from collections.abc import Callable, Mapping
from typing import Literal, Self

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import ToolException
from pydantic import Field, model_validator

from cinemaudio.agents import AgentSpec, run_agent
from cinemaudio.agents.trace import DecisionTrace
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
    BED_CROSSFADE_MS,
    RulesDirector,
    ScoreResult,
    repeated_effects,
)
from cinemaudio.sound.library import Library, LibraryError
from cinemaudio.sound.music import (
    MAX_BED_OVERLAP_MS,
    MIN_BED_MS,
    MIN_CHANGE_GAP_MS,
    bed_problems,
)
from cinemaudio.sound.style import Style
from cinemaudio.sound.timeline import ONE_SHOTS, SPOT_EFFECT_MAX_MS, SPOT_EFFECT_MS, Timeline

INSTRUCTIONS = f"""\
You are the sound director for a full-cast audio drama. For one scene, decide the
music beds, ambience, spot effects and stingers. Sound must serve the story and
never cover the words: fewer, well-placed cues beat many.

You get the scene's lines with their start times, the library's sounds, and a draft
cue list from a rule-based pass. Keep what works, then fix what doesn't with your
tools: move a cue to the word that causes the sound (`at_text`), swap a sound for a
better one (`search_library`), remove cues that don't fit, and add any the rules
missed. Keep a music bed under the dialogue for most of the scene. A bed may carry
on from an earlier scene (marked `from_earlier_scene`); you can't remove it, but to
change the music, place a new bed and the one playing fades out under it. Every
bed plays at least {MIN_BED_MS // 1000} seconds, the music changes at most once every
{MIN_CHANGE_GAP_MS // 1000} seconds, and two beds never play at once; your decision is
checked against all three. Ambience usually runs to the end of the scene
(`until_scene_end`). The library is small, so never use the same spot effect twice
within 90 seconds. Spot effects and stingers
play once and last 10 seconds at most. A `prompt` generates a new sound and costs the
user money: prefer a library `sound`, and generate at most 3 per scene.
Then submit a one-sentence summary of your sound design for the scene.
"""

VERSION = "5"
MAX_GENERATED_PER_SCENE = 3
"""Generated sounds cost money, so the agent may ask for only a few per scene."""


class SceneScoreDecision(StrictModel):
    """Finish the scene: one or two sentences on the sound design and why."""

    summary: str = Field(min_length=1, max_length=400)
    mood: list[Tag] = Field(default_factory=list, max_length=3)


class SoundDirectorAgent:
    """A :class:`~cinemaudio.sound.director.SoundDirector` backed by a chat model."""

    def __init__(
        self,
        model: Callable[[], BaseChatModel],
        model_id: str,
        *,
        generators: Mapping[str, bool] | None = None,
        max_steps: int = 16,
    ) -> None:
        """Set up the agent; ``generators`` says if ``music`` and ``sfx`` can generate."""
        self.model = model
        self.model_id = model_id
        self.generators = dict(generators or {})
        self.max_steps = max_steps

    def fingerprint(self) -> str:
        """Agent version, model and generators; part of the score cache key."""
        can = ",".join(sorted(k for k, v in self.generators.items() if v))
        return f"sound-agent/{VERSION}/{self.model_id}/{can}"

    def score(
        self,
        script: Script,
        timeline: Timeline,
        library: Library,
        style: Style,
        plan: MusicPlan | None = None,
    ) -> ScoreResult:
        """Start from the rules draft (which follows ``plan``), then edit each scene."""
        draft = RulesDirector().score(script, timeline, library, style, plan)
        trace = DecisionTrace(agent="sound_director")
        if not style.any_sound:
            return ScoreResult(draft.cue_sheet, trace)
        cues: list[Cue] = []
        model = self.model()
        for scene in script.scenes():
            begins = timeline.scenes[scene.id].start_ms
            carried = [c for c in cues if _plays_into(c, begins, timeline)]
            carried_ids = frozenset(c.id for c in carried)
            cues = [c for c in cues if c.id not in carried_ids]
            mine = carried + [
                c for c in draft.cue_sheet.cues if timeline.line_scene[c.anchor.line_id] == scene.id
            ]
            result = self._scene(scene, mine, cues, timeline, library, style, model, carried_ids)
            cues += result[0]
            offset = len(trace.steps)
            trace.steps += [s.model_copy(update={"step": s.step + offset}) for s in result[1].steps]
        return ScoreResult(CueSheet(cues=cues), trace)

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
                _fade_out_under(cues[cid], cues, timeline)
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
            """Every line in the scene with its start and end time in seconds."""
            return [
                {
                    "line_id": line.id,
                    "start_s": round(timeline.lines[line.id].start_ms / 1000, 2),
                    "end_s": round(timeline.lines[line.id].end_ms / 1000, 2),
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
                if repeats := repeated_effects([*earlier, *cues.values()], timeline):
                    raise ValueError("; ".join(repeats))
                beds = [
                    (c.id, span.start_ms, span.end_ms)
                    for c in [*earlier, *cues.values()]
                    if c.type is CueType.MUSIC_BED
                    for span in [timeline.cue_span(c)]
                ]
                if problems := bed_problems(beds, timeline.length_ms):
                    raise ValueError("; ".join(problems))
                return self

        spec = AgentSpec(
            name="sound_director",
            instructions=INSTRUCTIONS,
            decision=CheckedDecision,
            tools=(search_library, get_scene_timing, place_cue, remove_cue, list_cues),
            max_steps=self.max_steps,
        )
        task = describe_scene(scene, timeline, library, list(cues.values()), style, carried)
        result = run_agent(spec, model, task)
        return list(cues.values()), result.trace


def _plays_into(cue: Cue, at_ms: float, timeline: Timeline) -> bool:
    """Check whether ``cue`` is a bed that started before ``at_ms`` and plays on past it."""
    if cue.type is not CueType.MUSIC_BED:
        return False
    span = timeline.cue_span(cue)
    return span.start_ms < at_ms and span.end_ms > at_ms + MAX_BED_OVERLAP_MS


def _fade_out_under(new: Cue, cues: dict[str, Cue], timeline: Timeline) -> None:
    """Shorten every bed still playing when ``new`` starts, so it crossfades into ``new``."""
    begins = timeline.cue_span(new).start_ms
    for cue_id, cue in list(cues.items()):
        if cue.type is not CueType.MUSIC_BED:
            continue
        span = timeline.cue_span(cue)
        if span.start_ms < begins and span.end_ms > begins + BED_CROSSFADE_MS:
            length = round(begins + BED_CROSSFADE_MS - span.start_ms)
            cues[cue_id] = cue.model_copy(update={"duration_ms": length})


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
    library: Library,
    draft: list[Cue],
    style: Style,
    carried: frozenset[str] = frozenset(),
) -> str:
    """Write the task: style limits, the timed lines, the library, and the draft cues."""
    parts = [
        f"Scene {scene.id} ({timeline.scenes[scene.id].duration_ms / 1000:.0f} s). "
        f"Style: {style.name.value} (beds {style.beds}, ambience {style.ambience}, "
        f"stingers {style.stingers}, at most {style.sfx_per_minute:g} spot effects a minute).",
        "",
        "Lines:",
    ]
    for line in scene.lines:
        start = timeline.lines[line.id].start_ms / 1000
        parts.append(f"[{line.id}] {start:7.1f}s {line.speaker}: {line.text}")
    parts += ["", "Library:"]
    for entry in library.entries():
        parts.append(f"- {entry.id} ({entry.type.value}): {entry.title}; {', '.join(entry.moods)}")
    parts += ["", "Draft cues:"]
    parts += [str(_describe(c, c.id in carried)) for c in draft] or ["(none)"]
    return "\n".join(parts)
