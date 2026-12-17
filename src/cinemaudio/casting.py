"""Casting (FIC-4): a fixed character-to-voice map, the same voice everywhere.

Phase 1 casts from the project config: the narrator voice, each character's voice,
and a default for anyone unlisted. Every pick records why. The casting director
agent (choosing voices from character descriptions) slots in here later, returning
the same :class:`Casting`.
"""

from collections.abc import Sequence

from cinemaudio.config import CastSection
from cinemaudio.providers import VoiceInfo
from cinemaudio.schemas import Script
from cinemaudio.schemas._base import Id, StrictModel


class CastingError(ValueError):
    """A configured voice doesn't exist for the chosen provider."""


class VoiceAssignment(StrictModel):
    """One character's voice and the reason for it."""

    voice: str
    reason: str


class Casting(StrictModel):
    """Which voice reads each character, for one voice provider."""

    provider: str
    voices: dict[Id, VoiceAssignment]


def fixed_cast(
    script: Script, cast: CastSection, provider: str, available: Sequence[VoiceInfo]
) -> Casting:
    """Assign every character in ``script`` a voice from ``cast``."""
    voices: dict[str, VoiceAssignment] = {}
    for character in script.characters:
        configured = cast.characters.get(character.id)
        if character.id == "narrator":
            voices[character.id] = VoiceAssignment(voice=cast.narrator_voice, reason="narrator")
        elif configured and configured.voice:
            voices[character.id] = VoiceAssignment(voice=configured.voice, reason="set in config")
        else:
            voices[character.id] = VoiceAssignment(voice=cast.default_voice, reason="default voice")

    known = {v.id for v in available}
    if bad := sorted({a.voice for a in voices.values()} - known):
        raise CastingError(
            f"voice provider {provider!r} has no voice named {', '.join(map(repr, bad))}"
        )
    return Casting(provider=provider, voices=voices)
