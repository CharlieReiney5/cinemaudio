"""The rules fallback for one scene of the sound director agent (SND-1).

When the agent can't decide a scene (it runs out of steps, or its decision is still
invalid after its retry), that scene gets the rules director's draft instead, so one
bad answer never stops a book-length run.

The draft can't always be used as it is. It was written as if every earlier scene
had kept the rules' cues too, and the agent may have changed them: a bed the agent
placed may still be playing, or the agent may have used the knock the rules put at
the top of this scene a few seconds earlier. :func:`fit_rules_scene` adds the
drafted cues one at a time, in time order, and keeps each only if it breaks none of
the cross-scene rules (:func:`~cinemaudio.sound.director.cross_scene_problems`):

* a cue that already fits is kept exactly as drafted, so a book where every scene
  falls back comes out the same as the rules director's;
* a bed that would play over the music before it first tries fading that music out
  under itself, as a placed bed does;
* a bed that still breaks the timing rules (too soon after the last change) is
  dropped with its stinger, and the music already playing carries on in its place
  instead of leaving the scene silent;
* a spot effect that would repeat one heard just before is dropped.

Every drop and every change is returned with its reason, for the decision trace.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from cinemaudio.schemas import Cue, CueType
from cinemaudio.sound.director import cross_scene_problems, fade_out_under, paired_sting_id
from cinemaudio.sound.timeline import Timeline


@dataclass
class SceneFit:
    """The scene's cues after fitting, and a line on each change made to the draft."""

    cues: list[Cue]
    """Every cue the scene decides: kept drafted cues and any earlier bed it changed."""
    changes: list[str] = field(default_factory=list)


def fit_rules_scene(
    drafted: Sequence[Cue],
    earlier: Sequence[Cue],
    timeline: Timeline,
) -> SceneFit:
    """Fit one scene's rules draft to the cues ``earlier`` scenes decided.

    ``earlier`` holds every cue decided so far, beds still playing into this scene
    included. The result's cues replace the earlier cues with the same ids.
    """
    before = {c.id: c for c in earlier}
    state = dict(before)
    changes: list[str] = []
    skipped: set[str] = set()
    known = set(cross_scene_problems(list(state.values()), timeline))

    def try_add(trial: dict[str, Cue]) -> list[str]:
        """Problems ``trial`` adds to the ones already there; empty means it fits."""
        return [p for p in cross_scene_problems(list(trial.values()), timeline) if p not in known]

    for cue in sorted(drafted, key=lambda c: timeline.cue_span(c).start_ms):
        if cue.id in skipped:
            continue
        trial = {**state, cue.id: cue}
        problems = try_add(trial)
        if problems and cue.type is CueType.MUSIC_BED:
            faded = dict(trial)
            if (cut := fade_out_under(cue, faded, timeline)) and not try_add(faded):
                trial, problems = faded, []
                changes.append(f"{', '.join(cut)} now fade out under {cue.id}")
        if not problems:
            state = trial
            continue
        changes.append(f"dropped {cue.id}: {problems[0]}")
        if cue.type is CueType.MUSIC_BED:
            sting = paired_sting_id(cue.id)
            if any(c.id == sting for c in drafted):
                skipped.add(sting)
                changes.append(f"dropped {sting}: its music change was dropped")
            if carried := _play_on(cue, state, timeline):
                extended = {**state, carried.id: carried}
                if not try_add(extended):
                    state = extended
                    changes.append(f"{carried.id} plays on in place of {cue.id}")
    changed = [state[c.id] for c in earlier if state[c.id] != c]
    kept = [state[c.id] for c in drafted if c.id in state]  # in the draft's own order
    return SceneFit(cues=[*changed, *kept], changes=changes)


def _play_on(dropped: Cue, state: dict[str, Cue], timeline: Timeline) -> Cue | None:
    """Return the bed playing when ``dropped`` would have started, lengthened to its end."""
    begins = timeline.cue_span(dropped).start_ms
    playing = [
        c
        for c in state.values()
        if c.type is CueType.MUSIC_BED and timeline.cue_span(c).start_ms < begins
    ]
    if not playing:
        return None
    bed = max(playing, key=lambda c: timeline.cue_span(c).end_ms)
    span, wanted = timeline.cue_span(bed), timeline.cue_span(dropped)
    if wanted.end_ms <= span.end_ms:
        return None
    same_scene = (
        timeline.line_scene[bed.anchor.line_id] == timeline.line_scene[dropped.anchor.line_id]
    )
    length: int | Literal["scene_end"]
    if dropped.duration_ms == "scene_end" and same_scene:
        length = "scene_end"
    else:
        length = round(wanted.end_ms - span.start_ms)
    return bed.model_copy(update={"duration_ms": length})
