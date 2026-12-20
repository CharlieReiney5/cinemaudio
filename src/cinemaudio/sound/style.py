"""Sound style presets: how much sound the director adds, and how loud (SND-5).

One dial instead of a dozen knobs. ``off`` is a plain narration (the A/B baseline);
``subtle`` keeps beds and ambience low and spot effects rare; ``balanced`` is the
default; ``cinematic`` adds stingers and more effects, a little louder.
"""

from dataclasses import dataclass
from enum import StrEnum


class StyleName(StrEnum):
    """The style presets, from none to most."""

    OFF = "off"
    SUBTLE = "subtle"
    BALANCED = "balanced"
    CINEMATIC = "cinematic"


@dataclass(frozen=True, slots=True)
class Style:
    """What a preset allows. Levels are dB added to every cue's base level."""

    name: StyleName
    beds: bool
    ambience: bool
    stingers: bool
    sfx_per_minute: float
    level_db: float

    @property
    def any_sound(self) -> bool:
        """False for ``off``: the mix is dialogue only."""
        return self.beds or self.ambience or self.stingers or self.sfx_per_minute > 0

    def sfx_budget(self, window_ms: float) -> int:
        """How many spot effects fit in ``window_ms`` (at least one if any are allowed)."""
        if not self.sfx_per_minute:
            return 0
        return max(1, round(self.sfx_per_minute * window_ms / 60_000))


STYLES: dict[StyleName, Style] = {
    StyleName.OFF: Style(StyleName.OFF, False, False, False, 0, 0.0),
    StyleName.SUBTLE: Style(StyleName.SUBTLE, True, True, False, 2, -4.0),
    StyleName.BALANCED: Style(StyleName.BALANCED, True, True, True, 4, 0.0),
    StyleName.CINEMATIC: Style(StyleName.CINEMATIC, True, True, True, 8, 1.0),
}
