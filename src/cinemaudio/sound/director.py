"""The rules-based sound director: the free, deterministic default (SND-1, SND-3).

It reads each scene the way a sound designer skims a page:

* **Music beds** follow the music plan from the tone stage (or the keyword
  :class:`~cinemaudio.sound.tone.RulesToner` when there is none). Each segment's
  tone picks a bed, and :mod:`cinemaudio.sound.music` decides which changes the
  timing rules allow, so the music changes at scene breaks and real turns but never
  flickers. Adjacent beds overlap, which the mixer turns into a crossfade.
* **Ambience** follows the setting the narration names (a fire, a street, rain,
  a crowd). Settings are sticky: the room stays until the text clearly moves.
* **Spot effects** come from narration that describes a sound ("a sharp pull at
  the bell"). Each is placed at the word that triggered it, using the line's
  timing, and the style caps how many play per minute.
* **Stingers** mark a turn toward danger and the end of the excerpt.

Every choice is written to the decision trace with the words that caused it, so a
person can see why each cue exists (AGT-4). The LLM sound director agent starts
from this draft and edits it.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from cinemaudio.agents.trace import DecisionTrace, TraceStep
from cinemaudio.mix import LEAD_IN_MS
from cinemaudio.schemas import (
    Anchor,
    Change,
    Cue,
    CueSheet,
    CueType,
    LibraryRequest,
    LineKind,
    Mood,
    MusicPlan,
    Scene,
    Script,
    ScriptLine,
)
from cinemaudio.sound.library import Library
from cinemaudio.sound.music import MAX_BED_OVERLAP_MS, bed_problems, plan_beds
from cinemaudio.sound.style import Style
from cinemaudio.sound.timeline import SCENE_END_RING_MS, SPOT_EFFECT_MS, Span, Timeline
from cinemaudio.sound.tone import RulesToner

RULES_VERSION = "4"
MIN_SETTING_MS = 20_000
BED_CROSSFADE_MS = 3_000
BED_INTENSITY = 0.8
"""Beds run under the whole scene, so they sit high enough to hear under speech."""
BED_INTENSITY_PER_ENERGY = 0.05
"""Each energy step above 2 lifts a bed this much (energy 4 sits at 0.9)."""
STING_MOODS = frozenset({Mood.TENSE, Mood.ACTION})
STING_CHANGES = frozenset({Change.ATTACK, Change.REVEAL})
SFX_REPEAT_GAP_MS = 90_000
"""Least time before the same effect plays again. The library is small, so a sound
heard twice in quick succession stands out as a repeat rather than a new event."""
SFX_MIN_GAP_MS = 2_000
"""Two effects closer than this blur into each other."""
SFX_WINDOW_MS = 60_000
"""The style's effects-per-minute budget is counted over any window this long."""
SCENE_LEAD_MS = 5_000
"""How far before its scene's first line a cue may start, to lead into the scene."""


def _words(*stems: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(stems) + r")", re.IGNORECASE)


SETTINGS: dict[str, tuple[re.Pattern[str], str]] = {
    "fireplace": (
        _words("fire", "hearth", "grate", "armchair", "sitting-room", "mantel", "chimney"),
        "amb_fireplace",
    ),
    "street": (
        _words("street", "road", "avenue", "pavement", "lamps", "corner", "square", "lane"),
        "amb_street",
    ),
    "rain": (_words("rain", "storm", "drizzl", "downpour"), "amb_rain"),
    "crowd": (_words("crowd", "throng", "loungers", "mob", "spectators"), "amb_crowd"),
}


@dataclass(frozen=True, slots=True)
class SpotRule:
    """A phrase in narration that calls for a sound effect."""

    sound: str
    pattern: re.Pattern[str]
    intensity: float = 0.8


SPOT_RULES: tuple[SpotRule, ...] = (
    SpotRule("sfx_carriage_arrives", _words(r"hoofs", r"hooves", r"grating wheels", r"drew up")),
    SpotRule("sfx_door_bell", _words(r"pull at the bell", r"rang the bell", r"bell rang")),
    SpotRule("sfx_door_knock", _words(r"knock", r"(?:loud|sharp|authoritative) tap", r"rapp")),
    SpotRule(
        "sfx_footsteps_stairs", _words(r"(?:heavy|slow|measured) step", r"footstep", r"tread")
    ),
    SpotRule("sfx_door_open", _words(r"door (?:opened|flew open|swung)", r"opened the door")),
    SpotRule("sfx_carriage_wheels", _words(r"rumble of wheels", r"sound of wheels", r"landau")),
    SpotRule("sfx_scuffle", _words(r"quarrel", r"blows", r"scuffle", r"brawl", r"sticks")),
    SpotRule("sfx_crowd_shout", _words(r"shriek", r"shout", r"general cry", r"yell")),
    SpotRule(
        "sfx_smoke_rocket",
        _words(r"(?:tossed|threw|flung|fired|let off) (?:my |the |a )?rocket", r"clouds of smoke"),
    ),
    SpotRule("sfx_paper_rustle", _words(r"note-?paper", r"envelope", r"sheet of"), intensity=0.6),
    SpotRule("sfx_clock_chime", _words(r"clock struck", r"chimed", r"struck the hour")),
)


@dataclass
class ScoreResult:
    """A cue sheet (requests only; assets are resolved later), why, and any notes."""

    cue_sheet: CueSheet
    trace: DecisionTrace
    notes: list[str] = field(default_factory=list)
    """Things a person should know, such as a scene that fell back to the rules."""


class SoundDirector(Protocol):
    """Anything that turns a timed script into a cue sheet."""

    def fingerprint(self) -> str:
        """Identity of the director and its settings; part of the score cache key."""
        ...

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
        """Place cues for the whole script, following ``plan`` for the music.

        ``retry_fallbacks`` (``run --fresh``) asks a director that caches its decisions
        to decide again where it fell back to the rules; others ignore it.
        """
        ...


@dataclass
class _Draft:
    """A cue sheet under construction, with its trace."""

    trace: DecisionTrace
    cues: list[Cue] = field(default_factory=list)
    last_by_sound: dict[str, float] = field(default_factory=dict)
    """When each spot effect last played, across scenes, for the repeat gap."""

    def add(self, cue: Cue, rule: str, reason: str) -> None:
        self.cues.append(cue)
        self.trace.steps.append(rule_step(len(self.trace.steps) + 1, cue, rule, reason))


class RulesDirector:
    """Deterministic cue placement from word lists and the script's timing."""

    name = "rules"

    def fingerprint(self) -> str:
        """Identity for the score cache key."""
        return f"sound-rules/{RULES_VERSION}"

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
        """Lay the beds from the music plan, then score every scene (nothing to retry)."""
        draft = _Draft(DecisionTrace(agent="sound_director"))
        if style.any_sound:
            if style.beds:
                self._beds(
                    script, plan or RulesToner().tone(script).plan, timeline, library, style, draft
                )
            for scene in script.scenes():
                self._scene(scene, timeline, style, draft)
            if style.stingers:
                self._ending(script, timeline, draft)
        return ScoreResult(CueSheet(cues=draft.cues), draft.trace)

    def _scene(self, scene: Scene, timeline: Timeline, style: Style, draft: _Draft) -> None:
        if style.ambience:
            self._ambience(scene, timeline, draft)
        if style.sfx_per_minute:
            self._spots(scene, timeline, style, draft)

    # ------------------------------------------------------------- music beds

    def _beds(
        self,
        script: Script,
        plan: MusicPlan,
        timeline: Timeline,
        library: Library,
        style: Style,
        draft: _Draft,
    ) -> None:
        beds = plan_beds(plan, timeline, library)
        last_scene = list(script.scenes())[-1].id
        per_scene: dict[str, int] = {}
        for index, bed in enumerate(beds):
            seg = bed.segment
            number = per_scene[seg.scene_id] = per_scene.get(seg.scene_id, 0) + 1
            offset = -LEAD_IN_MS if index == 0 else -BED_CROSSFADE_MS // 2
            following = beds[index + 1] if index + 1 < len(beds) else None
            if following is not None:
                duration: int | Literal["scene_end"] = round(
                    following.start_ms - bed.start_ms + BED_CROSSFADE_MS
                )
            elif seg.scene_id == last_scene:
                duration = "scene_end"
            else:
                duration = round(timeline.length_ms - bed.start_ms - offset + SCENE_END_RING_MS)
            intensity = BED_INTENSITY + BED_INTENSITY_PER_ENERGY * max(0, seg.energy - 2)
            cue = Cue(
                id=f"{seg.scene_id}-bed{number:02d}",
                type=CueType.MUSIC_BED,
                anchor=Anchor(line_id=bed.line_id, offset_ms=offset),
                duration_ms=duration,
                intensity=round(min(1.0, intensity), 2),
                mood=[seg.mood.value],
                request=LibraryRequest(query=bed.pick.entry.id),
            )
            held = f"; timing: {'; '.join(bed.skipped)}" if bed.skipped else ""
            draft.add(
                cue,
                "music_bed",
                f"{seg.change.value}: {seg.tone} ({bed.pick.why}); words: {seg.evidence}{held}",
            )
            turned = seg.change in STING_CHANGES or seg.mood in STING_MOODS
            if style.stingers and index and turned:
                sting = Cue(
                    id=paired_sting_id(cue.id),
                    type=CueType.STINGER,
                    anchor=Anchor(line_id=bed.line_id, offset_ms=-1200),
                    duration_ms=4000,
                    intensity=0.7,
                    mood=["tense"],
                    request=LibraryRequest(query="sting_suspense"),
                )
                draft.add(sting, "stinger", f"the music turns ({seg.change.value}, {seg.mood})")

    # ---------------------------------------------------------------- ambience

    def _ambience(self, scene: Scene, timeline: Timeline, draft: _Draft) -> None:
        segments = list(setting_segments(scene.lines, timeline))
        for index, (first, setting, evidence) in enumerate(segments):
            line = scene.lines[first]
            start = timeline.lines[line.id].start_ms
            if index == len(segments) - 1:
                duration: int | Literal["scene_end"] = "scene_end"
            else:
                following = timeline.lines[scene.lines[segments[index + 1][0]].id].start_ms
                duration = round(following - start + BED_CROSSFADE_MS)
            cue = Cue(
                id=f"{scene.id}-amb{index + 1:02d}",
                type=CueType.AMBIENCE,
                anchor=Anchor(line_id=line.id, offset_ms=-LEAD_IN_MS if first == 0 else -1500),
                duration_ms=duration,
                intensity=0.6,
                mood=[setting],
                request=LibraryRequest(query=SETTINGS[setting][1]),
            )
            draft.add(cue, "ambience", f"setting: {setting}; words: {evidence}")

    # ------------------------------------------------------------ spot effects

    def _spots(self, scene: Scene, timeline: Timeline, style: Style, draft: _Draft) -> None:
        placed: list[float] = []
        last_by_sound = draft.last_by_sound
        budget = style.sfx_budget(SFX_WINDOW_MS)
        count = 0
        for line in scene.lines:
            if line.kind is not LineKind.NARRATION:
                continue
            span = timeline.lines[line.id]
            for rule, match in _spot_matches(line):
                offset = round(span.duration_ms * match.start() / max(1, len(line.text)))
                at = span.start_ms + offset
                recent = at - last_by_sound.get(rule.sound, -float("inf"))
                in_window = sum(1 for t in placed if at - t < SFX_WINDOW_MS)
                too_close = bool(placed) and at - placed[-1] < SFX_MIN_GAP_MS
                if too_close or in_window >= budget or recent < SFX_REPEAT_GAP_MS:
                    continue
                count += 1
                cue = Cue(
                    id=f"{scene.id}-sfx{count:02d}",
                    type=CueType.SFX,
                    anchor=Anchor(line_id=line.id, offset_ms=offset),
                    duration_ms=SPOT_EFFECT_MS,
                    intensity=rule.intensity,
                    request=LibraryRequest(query=rule.sound),
                )
                draft.add(cue, "sfx", f'"{match.group(0)}" in {line.id}')
                placed.append(at)
                last_by_sound[rule.sound] = at

    # ------------------------------------------------------------------ ending

    def _ending(self, script: Script, timeline: Timeline, draft: _Draft) -> None:
        last = list(script.lines())[-1]
        cue = Cue(
            id="end-sting",
            type=CueType.STINGER,
            anchor=Anchor(line_id=last.id, offset_ms=round(timeline.lines[last.id].duration_ms)),
            duration_ms=6000,
            intensity=0.6,
            mood=["transition"],
            request=LibraryRequest(query="sting_transition"),
        )
        draft.add(cue, "stinger", "close the excerpt")


def rule_step(step: int, cue: Cue, rule: str, reason: str) -> TraceStep:
    """Record why the rules placed ``cue``; :func:`rule_steps` finds it again by its id."""
    return TraceStep(
        step=step,
        tool=f"rule:{rule}",
        args=cue.model_dump(mode="json", exclude_none=True),
        result=cue.id,
        reason=reason,
    )


def rule_steps(trace: DecisionTrace) -> dict[str, TraceStep]:
    """Map each cue the rules placed to its trace step, by the cue's own id."""
    return {
        str(s.args["id"]): s for s in trace.steps if s.tool.startswith("rule:") and "id" in s.args
    }


# ------------------------------------------------------------------ analysis


def paired_sting_id(bed_id: str) -> str:
    """Return the id of the stinger the rules put on the music change starting ``bed_id``."""
    head, _, number = bed_id.rpartition("-bed")
    return f"{head}-sting{number}"


def cross_scene_problems(cues: Sequence[Cue], timeline: Timeline) -> list[str]:
    """Rules that hold across scene breaks, as messages; empty means ``cues`` pass.

    The same spot effect never repeats within :data:`SFX_REPEAT_GAP_MS`, and the beds
    keep the timing rules of :func:`~cinemaudio.sound.music.bed_problems`. Both
    directors' output passes, and so must every scene the agent decides.
    """
    beds = [
        (c.id, span.start_ms, span.end_ms)
        for c in cues
        if c.type is CueType.MUSIC_BED
        for span in [timeline.cue_span(c)]
    ]
    return (
        out_of_scene(cues, timeline)
        + repeated_effects(cues, timeline)
        + bed_problems(beds, timeline.length_ms)
    )


def problems_after(new: Sequence[Cue], earlier: Sequence[Cue], timeline: Timeline) -> list[str]:
    """Check ``new`` cues against the cues decided before them; empty means they pass.

    Gives the same verdict as ``cross_scene_problems([*earlier, *new])`` whenever
    ``earlier`` passes on its own (every decided scene does), but looks only at
    :func:`nearby_cues`, so checking one scene costs the same early in a book as late
    in it. Cues in ``new`` replace the earlier cues with the same ids.
    """
    if not new:
        return []
    replaced = {c.id for c in new}
    start = min(timeline.cue_span(c).start_ms for c in new)
    before = nearby_cues([c for c in earlier if c.id not in replaced], start, timeline)
    return cross_scene_problems([*before, *new], timeline)


def nearby_cues(
    earlier: Sequence[Cue],
    from_ms: float,
    timeline: Timeline,
    spans: Mapping[str, Span] | None = None,
) -> list[Cue]:
    """Pick the earlier cues that can decide whether cues starting at ``from_ms`` pass.

    * **Effects** of the last :data:`SFX_REPEAT_GAP_MS`: an older one is too far back
      to be repeated.
    * **Beds**: in start order, the latest ones back to whichever comes first of (a)
      the first bed still playing within :data:`MAX_BED_OVERLAP_MS` of ``from_ms``
      (for overlaps) and (b) the second-to-last bed starting before ``from_ms`` (so a
      new bed has the same predecessor, and counts as the first change or a later
      one, exactly as in the whole list). Older beds can't overlap a new one.

    Other kinds of cue have no rule across scenes. The earlier cues keep their order,
    and a bed left out never gets a stricter check in the smaller list, so a list of
    earlier cues that passes still passes. ``spans`` may hold each cue's span already
    worked out, by id, so a caller checking scene after scene doesn't redo them.
    """
    known = spans or {}
    spans = {c.id: known.get(c.id) or timeline.cue_span(c) for c in earlier}
    beds = sorted(
        (c for c in earlier if c.type is CueType.MUSIC_BED), key=lambda c: spans[c.id].start_ms
    )
    starting_before = sum(1 for c in beds if spans[c.id].start_ms < from_ms)
    first = max(0, starting_before - 2)
    for index, bed in enumerate(beds[:first]):
        if spans[bed.id].end_ms > from_ms - MAX_BED_OVERLAP_MS:
            first = index
            break
    keep = {c.id for c in beds[first:]}
    return [
        c
        for c in earlier
        if c.id in keep
        or (c.type is CueType.SFX and spans[c.id].start_ms > from_ms - SFX_REPEAT_GAP_MS)
    ]


def out_of_scene(cues: Sequence[Cue], timeline: Timeline) -> list[str]:
    """Cues that start outside their own scene, or ambience that runs past its end.

    A cue belongs to the scene of the line it is anchored to. It may start up to
    :data:`SCENE_LEAD_MS` early, to lead in. Ambience is the scene's room, so it ends
    with the scene (``scene_end``) at the latest. Music beds may play on into later
    scenes; the bed timing rules check them there. One-shots are 10 s at most.
    """
    problems = []
    for cue in cues:
        scene = timeline.scenes[timeline.line_scene[cue.anchor.line_id]]
        span = timeline.cue_span(cue)
        if not scene.start_ms - SCENE_LEAD_MS <= span.start_ms <= scene.end_ms:
            where = (span.start_ms - scene.start_ms) / 1000
            problems.append(
                f"{cue.id} starts {where:.0f} s from the start of its scene, outside it; "
                f"anchor it to a line nearer where it plays"
            )
        elif cue.type is CueType.AMBIENCE and span.end_ms > scene.end_ms + SCENE_END_RING_MS:
            over = (span.end_ms - scene.end_ms) / 1000
            problems.append(
                f"{cue.id} ambience runs {over:.0f} s past the end of its scene; "
                "use until_scene_end or a shorter duration"
            )
    return problems


def fade_out_under(new: Cue, cues: dict[str, Cue], timeline: Timeline) -> list[str]:
    """Shorten every bed still playing when ``new`` starts, so it crossfades into ``new``.

    Edits ``cues`` in place and returns the ids of the beds it cut short.
    """
    begins = timeline.cue_span(new).start_ms
    faded = []
    for cue_id, cue in list(cues.items()):
        if cue.type is not CueType.MUSIC_BED or cue_id == new.id:
            continue
        span = timeline.cue_span(cue)
        if span.start_ms < begins and span.end_ms > begins + BED_CROSSFADE_MS:
            length = round(begins + BED_CROSSFADE_MS - span.start_ms)
            cues[cue_id] = cue.model_copy(update={"duration_ms": length})
            faded.append(cue_id)
    return faded


def repeated_effects(cues: Sequence[Cue], timeline: Timeline) -> list[str]:
    """Spot effects that play again within :data:`SFX_REPEAT_GAP_MS`, as messages.

    The same library sound, or the same generate prompt (which the cache turns into
    the same audio), counts as a repeat.
    """
    last: dict[str, tuple[float, str]] = {}
    problems = []
    timed = sorted(
        (timeline.lines[c.anchor.line_id].start_ms + c.anchor.offset_ms, c.id, _sound_of(c))
        for c in cues
        if c.type is CueType.SFX
    )
    for at, cue_id, sound in timed:
        if sound in last and at - last[sound][0] < SFX_REPEAT_GAP_MS:
            gap = (at - last[sound][0]) / 1000
            problems.append(
                f"{cue_id} repeats {sound} {gap:.0f} s after {last[sound][1]} "
                f"(keep the same effect {SFX_REPEAT_GAP_MS // 1000} s apart)"
            )
        else:
            last[sound] = (at, cue_id)
    return problems


def _sound_of(cue: Cue) -> str:
    request = cue.request
    return request.query if isinstance(request, LibraryRequest) else f"generated {request.prompt!r}"


def setting_segments(
    lines: Sequence[ScriptLine], timeline: Timeline
) -> Iterator[tuple[int, str, str]]:
    """Split ``lines`` by the setting the narration names; sticky until it clearly moves.

    The first setting named in the opening narration starts the ambience. A new
    setting takes over once two of its words appear within a few narration lines.
    """
    hits: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        if line.kind is LineKind.NARRATION:
            for setting, (pattern, _) in SETTINGS.items():
                hits += [(i, setting, m.group(0).lower()) for m in pattern.finditer(line.text)]
    if not hits:
        return
    first, current = hits[0][0], hits[0][1]
    start = 0 if first <= 3 else first  # named early: it is where the scene is set
    evidence = [w for i, s, w in hits if s == current and i <= first + 3]
    for k, (i, setting, _) in enumerate(hits):
        if setting == current:
            continue
        nearby = [w for j, s, w in hits[k:] if s == setting and j - i <= 4]
        here = timeline.lines[lines[i].id].start_ms
        if len(nearby) >= 2 and here - timeline.lines[lines[start].id].start_ms >= MIN_SETTING_MS:
            yield start, current, ", ".join(dict.fromkeys(evidence))
            current, start, evidence = setting, i, nearby
    yield start, current, ", ".join(dict.fromkeys(evidence))


def _spot_matches(line: ScriptLine) -> list[tuple[SpotRule, re.Match[str]]]:
    """Every spot rule that fires in ``line``, in text order, one per rule."""
    found = []
    for rule in SPOT_RULES:
        if match := rule.pattern.search(line.text):
            found.append((rule, match))
    return sorted(found, key=lambda pair: pair[1].start())
