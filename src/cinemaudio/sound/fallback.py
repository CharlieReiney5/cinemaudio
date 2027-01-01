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
  dropped with its stinger, and the music still playing then carries on in its
  place instead of leaving the scene silent;
* a spot effect that would repeat one heard just before is dropped.

Every drop and every change is returned with its reason, for the decision trace.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from cinemaudio.schemas import Cue, CueType
from cinemaudio.sound.director import fade_out_under, paired_sting_id, problems_after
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

    ``earlier`` is every earlier cue the scene's cues are checked against: all of
    them, or just their :func:`~cinemaudio.sound.director.nearby_cues`, beds still
    playing into the scene included. It must pass the cross-scene rules on its own,
    as every decided scene does. The result's cues replace the earlier cues with
    the same ids.
    """
    before = {c.id: c for c in earlier}
    state = dict(before)
    changes: list[str] = []
    skipped: set[str] = set()

    def problems(trial: dict[str, Cue]) -> list[str]:
        """List what breaks if the scene decides ``trial``; empty means it fits."""
        new = [c for cid, c in trial.items() if before.get(cid) != c]
        return problems_after(new, earlier, timeline)

    for cue in sorted(drafted, key=lambda c: timeline.cue_span(c).start_ms):
        if cue.id in skipped:
            continue
        trial = {**state, cue.id: cue}
        found = problems(trial)
        if found and cue.type is CueType.MUSIC_BED:
            faded = dict(trial)
            if (cut := fade_out_under(cue, faded, timeline)) and not problems(faded):
                trial, found = faded, []
                changes.append(f"{', '.join(cut)} now fade out under {cue.id}")
        if not found:
            state = trial
            continue
        changes.append(f"dropped {cue.id}: {found[0]}")
        if cue.type is CueType.MUSIC_BED:
            sting = paired_sting_id(cue.id)
            if any(c.id == sting for c in drafted):
                skipped.add(sting)
                changes.append(f"dropped {sting}: its music change was dropped")
            if carried := _play_on(cue, state, timeline):
                extended = {**state, carried.id: carried}
                if not problems(extended):
                    state = extended
                    changes.append(f"{carried.id} plays on in place of {cue.id}")
    changed = [state[c.id] for c in earlier if state[c.id] != c]
    kept = [state[c.id] for c in drafted if c.id in state]  # in the draft's own order
    return SceneFit(cues=[*changed, *kept], changes=changes)


def _play_on(dropped: Cue, state: dict[str, Cue], timeline: Timeline) -> Cue | None:
    """Return the bed still playing when ``dropped`` would have started, lengthened to its end.

    Only a bed that is playing then carries on: music that already stopped stays stopped.
    """
    begins = timeline.cue_span(dropped).start_ms
    playing = [
        c
        for c in state.values()
        if c.type is CueType.MUSIC_BED
        and timeline.cue_span(c).start_ms < begins < timeline.cue_span(c).end_ms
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
