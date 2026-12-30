"""The music plan format: where the score's tone changes, and to what (SND-1, SND-3).

The tone stage reads the scenes and writes one :class:`MusicSegment` wherever the
music should be able to change: the start of every scene, plus any shift in tone
inside a scene (a reveal, a sudden attack, a slow turn toward sorrow). Each segment
says *what it should sound like*, not which file to play:

* ``tone``: a short line a person can read ("quiet dread as the letter is opened");
* ``mood``: one of :class:`Mood`, so it can be matched against a library;
* ``energy`` (1-5) and ``tempo``: how much the music should move;
* ``change``: why a change is allowed here, and ``confidence`` in that call.

The score stage then matches each segment to a bed and decides which changes it
can honor under the hard timing rules (:mod:`cinemaudio.sound.music`). Keeping the
plan separate means the free keyword rules and an LLM write the same format, and a
person can read ``build/music-plan.json`` to see what the score was asked for. It is
written for reading only: the next run plans again, so to set the music by hand, use
a cue sheet (``[sound] cues``).
"""

from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from cinemaudio.schemas._base import Id, StrictModel, duplicates
from cinemaudio.schemas.script import Script

MUSIC_PLAN_SCHEMA_VERSION: Final = "0.1"


class Mood(StrEnum):
    """The moods a music segment can ask for; every library bed names one or more."""

    CALM = "calm"
    WARM = "warm"
    PLAYFUL = "playful"
    ROMANTIC = "romantic"
    INTRIGUE = "intrigue"
    TENSE = "tense"
    ACTION = "action"
    SOMBER = "somber"


class Tempo(StrEnum):
    """How fast the music should move."""

    SLOW = "slow"
    MEDIUM = "medium"
    FAST = "fast"


class Change(StrEnum):
    """Why the music may change where a segment starts.

    ``start`` opens the program; ``scene_break`` is a new scene; ``reveal`` and
    ``attack`` are sudden turns inside a scene; ``shift`` is a gradual one, honored
    only when its ``confidence`` is high (see :data:`cinemaudio.sound.music.CONFIDENT_SHIFT`).
    """

    START = "start"
    SCENE_BREAK = "scene_break"
    REVEAL = "reveal"
    ATTACK = "attack"
    SHIFT = "shift"


class MusicSegment(StrictModel):
    """A stretch of the script with one musical tone, from ``line_id`` to the next segment."""

    id: Id
    scene_id: Id
    line_id: Id = Field(description="The first line of the segment.")
    tone: str = Field(min_length=1, max_length=160, description="What it should feel like.")
    mood: Mood
    energy: int = Field(ge=1, le=5, description="1 = barely moving, 5 = driving.")
    tempo: Tempo
    change: Change
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str = Field(default="", max_length=400, description="Why: words or a reason.")


class MusicPlan(StrictModel):
    """Every music segment for one script, in reading order."""

    schema_version: Literal["0.1"] = MUSIC_PLAN_SCHEMA_VERSION
    segments: list[MusicSegment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        if dupes := duplicates([s.id for s in self.segments]):
            raise ValueError(f"duplicate music segment ids: {', '.join(dupes)}")
        return self

    def check_against(self, script: Script) -> None:
        """Raise ``ValueError`` unless the plan fits ``script``.

        Every segment must start on a line of its own scene, segments must be in
        reading order, and every scene must open with a segment, so the score always
        knows what each scene sounds like. Kept apart from model validation, like
        :meth:`~cinemaudio.schemas.cues.CueSheet.check_anchors`, so a plan can be
        loaded and edited on its own.
        """
        order = {line.id: i for i, line in enumerate(script.lines())}
        scene_of = {line.id: scene.id for scene in script.scenes() for line in scene.lines}
        problems = []
        for seg in self.segments:
            if seg.line_id not in order:
                problems.append(f"{seg.id} starts on unknown line {seg.line_id}")
            elif scene_of[seg.line_id] != seg.scene_id:
                problems.append(f"{seg.id}: {seg.line_id} isn't in scene {seg.scene_id}")
        if problems:
            raise ValueError("; ".join(problems))
        positions = [order[s.line_id] for s in self.segments]
        if positions != sorted(set(positions)):
            raise ValueError("music segments must be in reading order, one per line at most")
        starts = {s.line_id for s in self.segments}
        if missing := [sc.id for sc in script.scenes() if sc.lines[0].id not in starts]:
            raise ValueError(f"scenes with no opening music segment: {', '.join(missing)}")
