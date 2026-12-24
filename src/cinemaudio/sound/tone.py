"""The tone stage: what each scene should sound like, as a music plan (SND-1, SND-3).

A toner reads the scenes and writes a :class:`~cinemaudio.schemas.MusicPlan`: one
segment at the start of every scene, plus one wherever the tone turns inside a
scene. It works from the text alone, before any audio exists; the score stage later
decides which of those changes the timing allows.

:class:`RulesToner` is the free default and the fallback for every other toner. It
skims the way the rules sound director always has: every line gets a count of mood
words; a sliding window smooths the counts; a new mood takes over when it clearly
leads. Words for a sudden attack or a reveal mark that turn as such, and the
density of mood words sets the energy.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from cinemaudio.agents.trace import DecisionTrace, TraceStep
from cinemaudio.schemas import Change, Mood, MusicPlan, MusicSegment, Scene, Script, Tempo

RULES_VERSION = "1"
MOOD_WINDOW = 4
"""Lines on each side of a line that count toward its smoothed mood."""
MOOD_MARGIN = 2
"""How many more mood words a new mood needs before the tone shifts."""
MIN_SEGMENT_LINES = 3
"""A shift needs this many lines of the old tone first, so one word can't flip it."""
DEFAULT_MOOD = Mood.WARM
TURN_LOOKAHEAD = 2
"""Lines after a shift that are read for attack or reveal words."""


def _words(*stems: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(stems) + r")", re.IGNORECASE)


MOODS: dict[Mood, re.Pattern[str]] = {
    Mood.WARM: _words(
        "laugh", "smil", "chuckl", "kindly", "glad", "pleasure", "cheer", "comfort",
        "friend", "warm", "gentle", "happ", "delight", "merr", "affection", "fond",
    ),
    Mood.INTRIGUE: _words(
        "strange", "curious", "singular", "remarkable", "myster", "secret", "puzzl",
        "deduc", "observ", "clue", "note", "letter", "incognito", "disguis", "infer",
        "wonder", "peculiar", "conceal", "mask", "investigat", "problem",
    ),
    Mood.TENSE: _words(
        "danger", "fight", "struggl", "scream", "shriek", "cry", "cried", "blood",
        "rush", "seiz", "pistol", "revolver", "police", "attack", "alarm", "panic",
        "fear", "afraid", "terror", "threat", "struck", "blow", "quarrel", "flame",
        "smoke", "burn", "escape", "desperate", "violen", "sudden", "crash", "fell",
    ),
    Mood.SOMBER: _words(
        "sad", "sorrow", "grief", "mourn", "death", "dead", "dying", "died", "tears",
        "weep", "wept", "lonel", "melanchol", "alas", "regret", "gloom", "funeral",
    ),
}  # fmt: skip
"""The keyword moods. The other :class:`Mood` values come from an LLM toner or the
scriptwriter's scene tags; the rules can't tell playful from warm by word lists."""

ATTACK = _words(
    "attack", "seiz", "struck", "sprang", "rush", "burst", "fired", "shot", "scream",
    "shriek", "crash", "sudden", "lunged", "flung", "dashed",
)  # fmt: skip
REVEAL = _words(
    "reveal", "realiz", "realis", "recogni", "discover", "confess", "the truth",
    "unmask", "in an instant", "it was she", "it was he",
)  # fmt: skip

SYNONYMS: dict[str, Mood] = {
    "peaceful": Mood.CALM, "quiet": Mood.CALM, "serene": Mood.CALM,
    "friendly": Mood.WARM, "hopeful": Mood.WARM, "tender": Mood.WARM, "cozy": Mood.WARM,
    "comic": Mood.PLAYFUL, "funny": Mood.PLAYFUL, "light": Mood.PLAYFUL, "witty": Mood.PLAYFUL,
    "love": Mood.ROMANTIC, "longing": Mood.ROMANTIC, "yearning": Mood.ROMANTIC,
    "mystery": Mood.INTRIGUE, "mysterious": Mood.INTRIGUE, "curious": Mood.INTRIGUE,
    "suspense": Mood.TENSE, "danger": Mood.TENSE, "dread": Mood.TENSE, "fear": Mood.TENSE,
    "chase": Mood.ACTION, "fight": Mood.ACTION, "battle": Mood.ACTION,
    "sad": Mood.SOMBER, "grief": Mood.SOMBER, "melancholy": Mood.SOMBER, "grave": Mood.SOMBER,
}  # fmt: skip
"""Scene tags that aren't mood names but clearly mean one."""

_MOOD_NAMES = frozenset(m.value for m in Mood)

BASE_ENERGY: dict[Mood, int] = {
    Mood.CALM: 1,
    Mood.WARM: 2,
    Mood.PLAYFUL: 3,
    Mood.ROMANTIC: 2,
    Mood.INTRIGUE: 3,
    Mood.TENSE: 4,
    Mood.ACTION: 5,
    Mood.SOMBER: 2,
}


@dataclass
class ToneResult:
    """A music plan and why each segment is there."""

    plan: MusicPlan
    trace: DecisionTrace
    notes: list[str] = field(default_factory=list)
    """Anything a person should know, like a chapter that fell back to the rules."""


class Toner(Protocol):
    """Anything that turns scenes into a music plan."""

    def fingerprint(self) -> str:
        """Identity of the toner and its settings; part of the tone cache key."""
        ...

    def tone(self, script: Script) -> ToneResult:
        """Write the music plan for the whole script."""
        ...


def mood_scores(text: str) -> dict[Mood, list[str]]:
    """Find the mood words in ``text``, by mood."""
    return {mood: [m.group(0).lower() for m in p.finditer(text)] for mood, p in MOODS.items()}


def tempo_for(energy: int) -> Tempo:
    """Return the tempo that goes with an energy level."""
    return Tempo.SLOW if energy <= 2 else Tempo.MEDIUM if energy == 3 else Tempo.FAST


class RulesToner:
    """Mood words, smoothed. No model, no keys."""

    name = "rules"

    def fingerprint(self) -> str:
        """Identity for the tone cache key."""
        return f"tone-rules/{RULES_VERSION}"

    def tone(self, script: Script) -> ToneResult:
        """Segment every scene by its smoothed mood words."""
        trace = DecisionTrace(agent="tone")
        segments: list[MusicSegment] = []
        for number, scene in enumerate(script.scenes()):
            opening = Change.START if number == 0 else Change.SCENE_BREAK
            for seg in scene_segments(scene, opening):
                segments.append(seg)
                trace.steps.append(
                    TraceStep(
                        step=len(trace.steps) + 1,
                        tool="rule:tone",
                        args=seg.model_dump(mode="json"),
                        result=seg.id,
                        reason=f"{seg.change.value}: {seg.evidence}",
                    )
                )
        return ToneResult(MusicPlan(segments=segments), trace)


def scene_segments(scene: Scene, opening: Change) -> list[MusicSegment]:
    """Split one scene where its smoothed mood clearly changes."""
    lines = scene.lines
    found = [mood_scores(line.text) for line in lines]
    counts = [{mood: len(words) for mood, words in f.items()} for f in found]

    def window(i: int) -> dict[Mood, int]:
        lo, hi = max(0, i - MOOD_WINDOW), min(len(lines), i + MOOD_WINDOW + 1)
        return {mood: sum(c[mood] for c in counts[lo:hi]) for mood in MOODS}

    opening_scores = window(0)
    seed = _seed(scene)
    best = max(opening_scores, key=lambda m: opening_scores[m])
    current = best if opening_scores[best] > opening_scores.get(seed, 0) else seed
    turns: list[tuple[int, Mood, Change, float]] = [(0, current, opening, 1.0)]
    for i in range(1, len(lines)):
        if i - turns[-1][0] < MIN_SEGMENT_LINES:
            continue
        scores = window(i)
        rival = max(scores, key=lambda m: scores[m])
        lead = scores[rival] - scores.get(current, 0)
        if rival != current and lead >= MOOD_MARGIN:
            ahead = " ".join(line.text for line in lines[i : i + TURN_LOOKAHEAD + 1])
            if rival is Mood.TENSE and ATTACK.search(ahead):
                change = Change.ATTACK
            elif REVEAL.search(ahead):
                change = Change.REVEAL
            else:
                change = Change.SHIFT
            turns.append((i, rival, change, min(1.0, 0.4 + 0.1 * lead)))
            current = rival

    segments = []
    for k, (first, mood, change, confidence) in enumerate(turns):
        end = turns[k + 1][0] if k + 1 < len(turns) else len(lines)
        words = list(dict.fromkeys(w for f in found[first:end] for w in f.get(mood, [])))
        segments.append(_segment(scene, k, first, mood, change, confidence, words, end - first))
    return segments


def _segment(
    scene: Scene,
    k: int,
    first: int,
    mood: Mood,
    change: Change,
    confidence: float,
    words: Sequence[str],
    n_lines: int,
) -> MusicSegment:
    energy = BASE_ENERGY[mood]
    if len(words) >= max(3, n_lines // 3):
        energy += 1  # mood words on most lines: the scene is pressing on
    if change is Change.ATTACK:
        energy = 5
    elif change is Change.REVEAL:
        energy = max(energy, 3)
    energy = min(5, max(1, energy))
    evidence = ", ".join(words[:12]) or "no mood words; the default"
    return MusicSegment(
        id=f"{scene.id}-m{k + 1:02d}",
        scene_id=scene.id,
        line_id=scene.lines[first].id,
        tone=f"{mood.value}, energy {energy}"[:160],
        mood=mood,
        energy=energy,
        tempo=tempo_for(energy),
        change=change,
        confidence=round(confidence, 2),
        evidence=evidence[:400],
    )


def _seed(scene: Scene) -> Mood:
    """Start from the scene's own mood tags (the LLM scriptwriter sets them) if one is a mood."""
    for tag in scene.mood:
        word = tag.lower()
        if word in _MOOD_NAMES:
            return Mood(word)
        if word in SYNONYMS:
            return SYNONYMS[word]
    return DEFAULT_MOOD
