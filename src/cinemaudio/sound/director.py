"""The rules-based sound director: the free, deterministic default (SND-1, SND-3).

It reads each scene the way a sound designer skims a page:

* **Music beds** follow the mood. Every line gets a score per mood from a small
  word list; a sliding window smooths those scores, and the bed only changes when a
  new mood clearly wins and the current bed has played long enough, so the music
  doesn't flicker. Adjacent beds overlap, which the mixer turns into a crossfade.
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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from cinemaudio.agents.trace import DecisionTrace, TraceStep
from cinemaudio.mix import LEAD_IN_MS
from cinemaudio.schemas import (
    Anchor,
    Cue,
    CueSheet,
    CueType,
    LibraryRequest,
    LineKind,
    Scene,
    Script,
    ScriptLine,
)
from cinemaudio.sound.library import Library
from cinemaudio.sound.style import Style
from cinemaudio.sound.timeline import SPOT_EFFECT_MS, Timeline

RULES_VERSION = "3"
MOOD_WINDOW = 4
"""Lines on each side of a line that count toward its smoothed mood."""
MOOD_MARGIN = 2
"""How many more mood words a new mood needs before the bed changes."""
MIN_BED_MS = 25_000
MIN_SETTING_MS = 20_000
BED_CROSSFADE_MS = 3_000
BED_INTENSITY = 0.8
"""Beds run under the whole scene, so they sit high enough to hear under speech."""
TENSE_BED_INTENSITY = 0.9
SFX_REPEAT_GAP_MS = 90_000
"""Least time before the same effect plays again. The library is small, so a sound
heard twice in quick succession stands out as a repeat rather than a new event."""
SFX_MIN_GAP_MS = 2_000
"""Two effects closer than this blur into each other."""
SFX_WINDOW_MS = 60_000
"""The style's effects-per-minute budget is counted over any window this long."""
DEFAULT_MOOD = "warm"


def _words(*stems: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(stems) + r")", re.IGNORECASE)


MOODS: dict[str, re.Pattern[str]] = {
    "warm": _words(
        "laugh", "smil", "chuckl", "kindly", "glad", "pleasure", "cheer", "comfort",
        "friend", "warm", "gentle", "happ", "delight", "merr", "affection", "fond",
    ),
    "intrigue": _words(
        "strange", "curious", "singular", "remarkable", "myster", "secret", "puzzl",
        "deduc", "observ", "clue", "note", "letter", "incognito", "disguis", "infer",
        "wonder", "peculiar", "conceal", "mask", "investigat", "problem",
    ),
    "tense": _words(
        "danger", "fight", "struggl", "scream", "shriek", "cry", "cried", "blood",
        "rush", "seiz", "pistol", "revolver", "police", "attack", "alarm", "panic",
        "fear", "afraid", "terror", "threat", "struck", "blow", "quarrel", "flame",
        "smoke", "burn", "escape", "desperate", "violen", "sudden", "crash", "fell",
    ),
    "somber": _words(
        "sad", "sorrow", "grief", "mourn", "death", "dead", "dying", "died", "tears",
        "weep", "wept", "lonel", "melanchol", "alas", "regret", "gloom", "funeral",
    ),
}  # fmt: skip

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
    """A cue sheet (requests only; assets are resolved later) and why."""

    cue_sheet: CueSheet
    trace: DecisionTrace


class SoundDirector(Protocol):
    """Anything that turns a timed script into a cue sheet."""

    def fingerprint(self) -> str:
        """Identity of the director and its settings; part of the score cache key."""
        ...

    def score(
        self, script: Script, timeline: Timeline, library: Library, style: Style
    ) -> ScoreResult:
        """Place cues for the whole script."""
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
        self.trace.steps.append(
            TraceStep(
                step=len(self.trace.steps) + 1,
                tool=f"rule:{rule}",
                args=cue.model_dump(mode="json", exclude_none=True),
                result=cue.id,
                reason=reason,
            )
        )


class RulesDirector:
    """Deterministic cue placement from word lists and the script's timing."""

    name = "rules"

    def fingerprint(self) -> str:
        """Identity for the score cache key."""
        return f"sound-rules/{RULES_VERSION}"

    def score(
        self, script: Script, timeline: Timeline, library: Library, style: Style
    ) -> ScoreResult:
        """Score every scene."""
        draft = _Draft(DecisionTrace(agent="sound_director"))
        if style.any_sound:
            for scene in script.scenes():
                self._scene(scene, timeline, library, style, draft)
            if style.stingers:
                self._ending(script, timeline, draft)
        return ScoreResult(CueSheet(cues=draft.cues), draft.trace)

    def _scene(
        self, scene: Scene, timeline: Timeline, library: Library, style: Style, draft: _Draft
    ) -> None:
        if style.beds:
            self._beds(scene, timeline, library, style, draft)
        if style.ambience:
            self._ambience(scene, timeline, draft)
        if style.sfx_per_minute:
            self._spots(scene, timeline, style, draft)

    # ------------------------------------------------------------- music beds

    def _beds(
        self, scene: Scene, timeline: Timeline, library: Library, style: Style, draft: _Draft
    ) -> None:
        segments = list(mood_segments(scene.lines, timeline, seed=_seed_mood(scene, library)))
        for index, (first, mood, evidence) in enumerate(segments):
            match = library.search(CueType.MUSIC_BED, moods=[mood], limit=1)
            if not match:
                continue
            line = scene.lines[first]
            is_last = index == len(segments) - 1
            start = timeline.lines[line.id].start_ms
            offset = -LEAD_IN_MS if first == 0 else -BED_CROSSFADE_MS // 2
            if is_last:
                duration: int | Literal["scene_end"] = "scene_end"
            else:
                following = timeline.lines[scene.lines[segments[index + 1][0]].id].start_ms
                duration = round(following - start + BED_CROSSFADE_MS)
            cue = Cue(
                id=f"{scene.id}-bed{index + 1:02d}",
                type=CueType.MUSIC_BED,
                anchor=Anchor(line_id=line.id, offset_ms=offset),
                duration_ms=duration,
                intensity=TENSE_BED_INTENSITY if mood == "tense" else BED_INTENSITY,
                mood=[mood],
                request=LibraryRequest(query=match[0].entry.id),
            )
            draft.add(cue, "music_bed", f"{mood} bed ({match[0].why}); words: {evidence}")
            if style.stingers and index and mood == "tense":
                sting = Cue(
                    id=f"{scene.id}-sting{index:02d}",
                    type=CueType.STINGER,
                    anchor=Anchor(line_id=line.id, offset_ms=-1200),
                    duration_ms=4000,
                    intensity=0.7,
                    mood=["tense"],
                    request=LibraryRequest(query="sting_suspense"),
                )
                draft.add(sting, "stinger", "the scene turns toward danger")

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


# ------------------------------------------------------------------ analysis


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


def mood_scores(text: str) -> dict[str, list[str]]:
    """Find the mood words in ``text``, by mood."""
    return {mood: [m.group(0).lower() for m in p.finditer(text)] for mood, p in MOODS.items()}


def mood_segments(
    lines: Sequence[ScriptLine], timeline: Timeline, *, seed: str = DEFAULT_MOOD
) -> Iterator[tuple[int, str, str]]:
    """Split ``lines`` where the smoothed mood changes for long enough.

    Yields ``(first line index, mood, evidence words)`` per segment.
    """
    found = [mood_scores(line.text) for line in lines]
    counts = [{mood: len(words) for mood, words in f.items()} for f in found]

    def window(i: int) -> dict[str, int]:
        lo, hi = max(0, i - MOOD_WINDOW), min(len(lines), i + MOOD_WINDOW + 1)
        return {mood: sum(c[mood] for c in counts[lo:hi]) for mood in MOODS}

    def evidence(lo: int, hi: int, mood: str) -> str:
        words = [w for f in found[lo:hi] for w in f[mood]]
        return ", ".join(dict.fromkeys(words)) or "none (default mood)"

    opening = window(0)
    best = max(opening, key=lambda m: opening[m])
    current = best if opening[best] > opening.get(seed, 0) else seed
    start = 0
    end_ms = timeline.lines[lines[-1].id].end_ms
    for i in range(1, len(lines)):
        here = timeline.lines[lines[i].id].start_ms
        if here - timeline.lines[lines[start].id].start_ms < MIN_BED_MS or end_ms - here < 15_000:
            continue
        scores = window(i)
        rival = max(scores, key=lambda m: scores[m])
        if rival != current and scores[rival] >= scores[current] + MOOD_MARGIN:
            yield start, current, evidence(start, i, current)
            start, current = i, rival
    yield start, current, evidence(start, len(lines), current)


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


def _seed_mood(scene: Scene, library: Library) -> str:
    """Start from the scene's own mood tags (the LLM scriptwriter sets them) if one fits."""
    for tag in scene.mood:
        match = library.search(CueType.MUSIC_BED, moods=[tag], limit=1)
        if match and match[0].score:
            moods = [m for m in match[0].entry.moods if m in MOODS]
            if moods:
                return moods[0]
    return DEFAULT_MOOD
