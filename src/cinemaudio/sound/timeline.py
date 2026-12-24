"""Where every line and scene falls in the finished audio, in milliseconds.

The sound director anchors cues to line ids, and the mixer needs absolute times.
The timeline is the bridge: it lays the rendered lines end to end with the same
lead-in and pauses the dialogue mix uses, so ``Anchor(line_id, offset_ms)`` and
``duration_ms="scene_end"`` turn into exact sample positions.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from cinemaudio.schemas import Cue, CueType, Script

SCENE_END_RING_MS = 1500
"""How far a ``scene_end`` cue runs past the scene's last pause, so it can fade out."""
ONE_SHOTS = frozenset({CueType.SFX, CueType.STINGER})
"""Cue types that play once; beds and ambiences loop to fill their span."""
SPOT_EFFECT_MS = 8_000
"""Default length of a one-shot: long enough for any starter-library effect to play out."""
SPOT_EFFECT_MAX_MS = 10_000
"""Longest one-shot either director may place, and the longest one ever generated."""


@dataclass(frozen=True, slots=True)
class Span:
    """A stretch of the program, in milliseconds from its start."""

    start_ms: float
    end_ms: float

    @property
    def duration_ms(self) -> float:
        """Length of the span."""
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class Timeline:
    """Line and scene spans for one script, plus the total program length."""

    lines: dict[str, Span]
    scenes: dict[str, Span]
    line_scene: dict[str, str]
    length_ms: float

    @classmethod
    def build(
        cls,
        script: Script,
        durations_ms: Sequence[float],
        gaps_ms: Sequence[float],
        lead_in_ms: float,
    ) -> "Timeline":
        """Lay lines end to end: ``lead_in``, then each line followed by its gap.

        ``durations_ms`` and ``gaps_ms`` are in script order, one per line, exactly as
        the dialogue mix joins them. A scene runs from its first line to the start of
        the next scene (its last pause included).
        """
        ordered = list(script.lines())
        if not len(ordered) == len(durations_ms) == len(gaps_ms):
            raise ValueError("need one duration and one gap per script line")
        lines: dict[str, Span] = {}
        cursor = lead_in_ms
        for line, duration, gap in zip(ordered, durations_ms, gaps_ms, strict=True):
            lines[line.id] = Span(cursor, cursor + duration)
            cursor += duration + gap
        scenes: dict[str, Span] = {}
        line_scene: dict[str, str] = {}
        scene_list = list(script.scenes())
        for index, scene in enumerate(scene_list):
            start = lines[scene.lines[0].id].start_ms
            following = scene_list[index + 1] if index + 1 < len(scene_list) else None
            end = lines[following.lines[0].id].start_ms if following else cursor
            scenes[scene.id] = Span(start, end)
            line_scene.update({line.id: scene.id for line in scene.lines})
        return cls(lines=lines, scenes=scenes, line_scene=line_scene, length_ms=cursor)

    def speech(self) -> list[Span]:
        """Every spoken line, in order."""
        return sorted(self.lines.values(), key=lambda s: s.start_ms)

    def cue_span(self, cue: Cue, asset_ms: float | None = None) -> Span:
        """Where ``cue`` plays. A one-shot with no set length plays its whole asset."""
        line = self.lines.get(cue.anchor.line_id)
        if line is None:
            raise ValueError(f"cue {cue.id} is anchored to unknown line {cue.anchor.line_id}")
        start = line.start_ms + cue.anchor.offset_ms
        if cue.duration_ms == "scene_end":
            end = self.scenes[self.line_scene[cue.anchor.line_id]].end_ms + SCENE_END_RING_MS
        else:
            end = start + cue.duration_ms
        if asset_ms is not None and cue.type in ONE_SHOTS:
            end = min(end, start + asset_ms)
        return Span(start, max(end, start + 1))
