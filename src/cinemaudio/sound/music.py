"""Turn a music plan into beds: match each tone, then apply the hard timing rules.

This is where the score decides which of the plan's changes it can honor. The rules
are code, not prompt text, so neither the keyword toner nor an LLM can talk its way
past them:

* **Where:** the music may change only at a scene break, a reveal or an attack, or
  a gradual shift the toner is confident about (:data:`CONFIDENT_SHIFT`).
* **How often:** every bed plays at least :data:`MIN_BED_MS`, and there are at least
  :data:`MIN_CHANGE_GAP_MS` between two changes. A change never starts so close to
  the end that its bed couldn't reach the minimum. A change that comes too soon
  waits for the first line of its segment where the timing allows it, so a turn
  right after the last change still lands, a little late, instead of being lost.
* **No restarts:** when the next segment matches the bed already playing, the bed
  carries on (across a scene break too) instead of starting again.

Matching is by mood first (the plan's mood, then :data:`MOOD_FALLBACKS`; a bed whose
first mood is the one asked for beats a bed that only lists it), then the closest
energy, then tempo, so a richer library lands closer to the plan.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from cinemaudio.schemas import Change, CueType, Mood, MusicPlan, MusicSegment
from cinemaudio.sound.library import Library, LibraryEntry
from cinemaudio.sound.timeline import Timeline

MIN_BED_MS = 25_000
"""The least time any bed plays before the music changes again."""
MIN_CHANGE_GAP_MS = 30_000
"""The least time between two music changes."""
CONFIDENT_SHIFT = 0.6
"""A gradual shift changes the music only at this confidence or more."""
SUDDEN = frozenset({Change.SCENE_BREAK, Change.REVEAL, Change.ATTACK})
"""Changes that are allowed whatever their confidence."""
MAX_BED_OVERLAP_MS = 5_000
"""Two beds may overlap this long, for a crossfade; any longer and both are playing."""
DEFAULT_ENERGY = 3
"""The energy assumed for a library bed that doesn't say."""

MOOD_FALLBACKS: dict[Mood, tuple[Mood, ...]] = {
    Mood.CALM: (Mood.WARM,),
    Mood.WARM: (Mood.CALM,),
    Mood.PLAYFUL: (Mood.WARM, Mood.INTRIGUE),
    Mood.ROMANTIC: (Mood.WARM, Mood.CALM),
    Mood.INTRIGUE: (Mood.TENSE,),
    Mood.TENSE: (Mood.ACTION, Mood.INTRIGUE),
    Mood.ACTION: (Mood.TENSE,),
    Mood.SOMBER: (Mood.CALM,),
}
"""Where to look when a library has no bed for a mood, nearest first."""


@dataclass(frozen=True, slots=True)
class BedPick:
    """The library bed for a segment, and why."""

    entry: LibraryEntry
    why: str


@dataclass
class PlannedBed:
    """One bed in the score: where it starts, what plays, and the segments it covers."""

    segment: MusicSegment
    pick: BedPick
    line_id: str
    """The line the bed starts on: the segment's first, or a later one if it waited."""
    start_ms: float
    covers: list[MusicSegment] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    """Changes inside this bed that the rules held back, with why."""


def pick_bed(library: Library, segment: MusicSegment) -> BedPick | None:
    """Find the bed for ``segment``: its mood (or the nearest), then energy, then tempo."""
    for rank, mood in enumerate((segment.mood, *MOOD_FALLBACKS[segment.mood])):
        hits = [
            h.entry
            for h in library.search(CueType.MUSIC_BED, moods=[mood.value], limit=50)
            if h.score
        ]
        if not hits:
            continue
        best = min(
            hits,
            key=lambda e: (
                bool(e.moods) and e.moods[0].lower() != mood.value,  # a bed *for* this mood
                abs((e.energy or DEFAULT_ENERGY) - segment.energy),
                e.tempo is not None and e.tempo is not segment.tempo,
            ),
        )
        how = f"mood {mood.value}" + (f" (nearest to {segment.mood.value})" if rank else "")
        energy = best.energy or DEFAULT_ENERGY
        return BedPick(best, f"{how}, energy {energy} for {segment.energy}")
    return None


def plan_beds(plan: MusicPlan, timeline: Timeline, library: Library) -> list[PlannedBed]:
    """Choose the beds for the whole program, honoring only the changes the rules allow."""
    order = list(timeline.lines)
    position = {line_id: i for i, line_id in enumerate(order)}
    beds: list[PlannedBed] = []
    for k, seg in enumerate(plan.segments):
        pick = pick_bed(library, seg)
        if pick is None:
            continue
        first = position[seg.line_id]
        if not beds:
            start = timeline.lines[seg.line_id].start_ms
            beds.append(PlannedBed(seg, pick, seg.line_id, start, covers=[seg]))
            continue
        current = beds[-1]
        if pick.entry.id == current.pick.entry.id:
            current.covers.append(seg)
            continue
        if seg.change not in SUDDEN and seg.confidence < CONFIDENT_SHIFT:
            current.covers.append(seg)
            current.skipped.append(
                f"{seg.id} ({seg.mood.value}): a {seg.change.value} at confidence "
                f"{seg.confidence:.2f} is too unsure"
            )
            continue
        following = plan.segments[k + 1] if k + 1 < len(plan.segments) else None
        last = position[following.line_id] if following else len(order)
        least = MIN_BED_MS if len(beds) == 1 else max(MIN_BED_MS, MIN_CHANGE_GAP_MS)
        at_line = next(
            (
                order[i]
                for i in range(first, last)
                if timeline.lines[order[i]].start_ms - current.start_ms >= least
                and timeline.length_ms - timeline.lines[order[i]].start_ms >= MIN_BED_MS
            ),
            None,
        )
        if at_line is None:
            current.covers.append(seg)
            current.skipped.append(
                f"{seg.id} ({seg.mood.value}): no line in it leaves {least // 1000} s for the "
                f"current bed and {MIN_BED_MS // 1000} s for a new one"
            )
            continue
        start = timeline.lines[at_line].start_ms
        bed = PlannedBed(seg, pick, at_line, start, covers=[seg])
        if at_line != seg.line_id:
            wait = (start - timeline.lines[seg.line_id].start_ms) / 1000
            bed.skipped.append(f"waited {wait:.0f} s, until {at_line}, for the timing rules")
        beds.append(bed)
    return beds


def bed_problems(starts: Sequence[tuple[str, float, float]], length_ms: float) -> list[str]:
    """Check placed beds against the timing rules, as messages; empty means they pass.

    ``starts`` is ``(cue id, start ms, end ms)`` per bed, in any order. The sound
    director agent gets these back as validation errors, so its edits keep the rules.
    """
    beds = sorted(starts, key=lambda b: b[1])
    problems = []
    playing: tuple[str, float] | None = None  # the bed that ends last so far, and its end
    for index, (cue_id, start, end) in enumerate(beds):
        if playing is not None and playing[1] - start > MAX_BED_OVERLAP_MS:
            problems.append(
                f"{cue_id} and {playing[0]} play together for {(playing[1] - start) / 1000:.0f} s; "
                "a new bed should start as the one before fades out"
            )
        if playing is None or end > playing[1]:
            playing = (cue_id, end)
        reaches_end = end >= length_ms
        if end - start < MIN_BED_MS and not (reaches_end and start <= 0):
            problems.append(
                f"{cue_id} plays {(end - start) / 1000:.0f} s; beds need at least "
                f"{MIN_BED_MS // 1000} s"
            )
        if index >= 2 and start - beds[index - 1][1] < MIN_CHANGE_GAP_MS:
            gap = (start - beds[index - 1][1]) / 1000
            problems.append(
                f"{cue_id} changes the music {gap:.0f} s after {beds[index - 1][0]}; keep "
                f"{MIN_CHANGE_GAP_MS // 1000} s between changes"
            )
        elif index == 1 and start - beds[0][1] < MIN_BED_MS:
            problems.append(
                f"{cue_id} starts {(start - beds[0][1]) / 1000:.0f} s after {beds[0][0]}; the "
                f"first bed needs {MIN_BED_MS // 1000} s"
            )
    return problems
