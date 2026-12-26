"""Project config: ``cinemaudio.toml`` in a project folder.

Everything a run needs to know, in one human-edited file. Paths inside it are
relative to the file. Generated files go in ``build/`` (things worth reading:
script, cast, review, the MP3) and ``.cinemaudio/`` (caches and checkpoints).

Example::

    [project]
    title = "A Scandal in Bohemia: Watson calls on Holmes"
    mode = "fiction"

    [source]
    path = "../../test-corpus/a-scandal-in-bohemia.txt"
    start = "His manner was not effusive"   # first paragraph containing this text
    end = "Read it aloud."                  # last paragraph containing this text

    [providers]
    script = "rules"    # or "anthropic:claude-sonnet-5-5", "ollama:llama3.1"
    scenes = "rules"    # where scenes start; or an LLM spec
    tone = "rules"      # what each scene's music should feel like; or an LLM spec
    voice = "kokoro"    # or "fake" for a dry run
    director = "rules"  # the sound director; or an LLM spec

    [sound]
    style = "balanced"  # off, subtle, balanced, cinematic

    [cast]
    narrator_voice = "bm_george"
    first_person = "watson"      # who "I" is in the narration

    [cast.characters.holmes]
    name = "Sherlock Holmes"
    aliases = ["Holmes"]
    pronoun = "he"
    voice = "bm_lewis"
"""

import os
import re
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from pydantic_core import to_json

from cinemaudio.schemas import Mode
from cinemaudio.schemas._base import Id
from cinemaudio.sound.style import StyleName

CONFIG_FILE = "cinemaudio.toml"


class ConfigError(ValueError):
    """The project config is missing or invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectSection(_Section):
    """What the project is."""

    title: str = Field(min_length=1)
    mode: Mode = Mode.FICTION
    synopsis: str = Field(
        default="",
        max_length=2000,
        description="A few sentences about the book, given to LLM steps as context.",
    )


class SourceSection(_Section):
    """The text to adapt, and optionally which stretch of it."""

    path: Path
    start: str | None = Field(default=None, description="Text in the first paragraph to use.")
    end: str | None = Field(default=None, description="Text in the last paragraph to use.")


class ProvidersSection(_Section):
    """Which provider handles each job (PRV-1). ``rules`` needs no LLM at all.

    ``music`` and ``sfx`` name a *generator*, used only for cues that ask to generate
    a sound; ``library`` means no generator (every cue comes from the library).
    """

    script: str = "rules"
    scenes: str = Field(default="rules", description="Scene splitter: rules or an LLM spec.")
    tone: str = Field(default="rules", description="Music plan writer: rules or an LLM spec.")
    voice: str = "kokoro"
    director: str = Field(default="rules", description="Sound director: rules or an LLM spec.")
    music: str = "library"
    sfx: str = "library"


class CharacterConfig(_Section):
    """A character the cast knows ahead of time (FIC-4)."""

    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    pronoun: Literal["he", "she", "they"] | None = None
    description: str = ""
    voice: str | None = None

    @property
    def names(self) -> list[str]:
        """The name plus aliases, longest first (so "Sherlock Holmes" beats "Holmes")."""
        return sorted({self.name, *self.aliases}, key=len, reverse=True)


class CastSection(_Section):
    """The fixed character-to-voice map."""

    narrator_voice: str = "bm_george"
    default_voice: str = "am_michael"
    first_person: Id | None = Field(
        default=None, description="The character who is 'I' in the narration, if any."
    )
    characters: dict[Id, CharacterConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _first_person_is_cast(self) -> Self:
        if self.first_person and self.first_person not in self.characters:
            raise ValueError(f"first_person {self.first_person!r} isn't in cast.characters")
        if reserved := {"narrator", "unknown"} & set(self.characters):
            raise ValueError(f"reserved character ids: {', '.join(sorted(reserved))}")
        return self


class RenderSection(_Section):
    """Voice rendering settings."""

    speed: float = Field(default=1.0, gt=0.5, le=2.0)


class MixSection(_Section):
    """Pacing and loudness (SND-4)."""

    line_gap_ms: PositiveInt = 250
    paragraph_gap_ms: PositiveInt = 650
    target_lufs: float = Field(default=-16.0, ge=-30.0, le=-9.0)
    true_peak_db: float = Field(default=-1.0, ge=-6.0, le=0.0)
    bitrate: Literal["96k", "128k", "160k", "192k"] = "128k"


class SoundSection(_Section):
    """Music and sound effects (SND-1 to SND-6)."""

    style: StyleName = StyleName.BALANCED
    libraries: list[Path] = Field(
        default_factory=list, description="Extra library manifests, besides the starter library."
    )
    cues: Path | None = Field(
        default=None,
        description="A hand-edited cue sheet to use instead of the sound director's.",
    )
    max_new_generated: int = Field(
        default=10,
        ge=0,
        description="Most sounds one run may newly generate; each one is a paid request.",
    )


class ProjectConfig(_Section):
    """The whole ``cinemaudio.toml``."""

    project: ProjectSection
    source: SourceSection
    providers: ProvidersSection = ProvidersSection()
    settings: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Per-provider settings, e.g. [settings.kokoro]."
    )
    cast: CastSection = CastSection()
    render: RenderSection = RenderSection()
    mix: MixSection = MixSection()
    sound: SoundSection = SoundSection()


@dataclass(frozen=True)
class Project:
    """A project folder and its parsed config."""

    root: Path
    config: ProjectConfig

    @classmethod
    def load(cls, root: Path) -> "Project":
        """Read and validate ``root/cinemaudio.toml``."""
        path = root / CONFIG_FILE
        if not path.is_file():
            raise ConfigError(f"no {CONFIG_FILE} in {root} (create one with `cinemaudio init`)")
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            return cls(root.resolve(), ProjectConfig.model_validate(data))
        except (tomllib.TOMLDecodeError, ValueError) as exc:
            raise ConfigError(f"{path}: {exc}") from exc

    @property
    def source_path(self) -> Path:
        """The source text, resolved against the project folder."""
        return (self.root / self.config.source.path).resolve()

    @property
    def build_dir(self) -> Path:
        """Readable outputs: script, cast, review, traces and the final audio."""
        return self.root / "build"

    @property
    def state_dir(self) -> Path:
        """Machine state: caches and checkpoints."""
        return self.root / ".cinemaudio"

    @property
    def cache_dir(self) -> Path:
        """Content-addressed stage outputs (PIPE-3)."""
        return self.state_dir / "cache"

    @cached_property
    def slug(self) -> str:
        """A file-name-safe version of the title."""
        return re.sub(r"[^a-z0-9]+", "-", self.config.project.title.lower()).strip("-")[:60]


TEMPLATE = """\
# cinemaudio project. Paths are relative to this file.

[project]
title = {title}
mode = "fiction"

[source]
path = {source}
# start = "text in the first paragraph to adapt"
# end = "text in the last paragraph to adapt"

[providers]
script = "rules"     # rule-based speaker attribution; or "anthropic:claude-sonnet-5-5"
scenes = "rules"     # scene breaks from markers, headings, time jumps; or an LLM spec
tone = "rules"       # music plan from mood words; or an LLM spec like "kimi:<model>"
voice = "kokoro"     # free local voices (uv sync --extra kokoro); or "fake" for a dry run
director = "rules"   # sound director; or an LLM spec like "anthropic:claude-sonnet-5-5"
sfx = "library"      # only cues that ask to generate use this; e.g. "elevenlabs"

[sound]
style = "balanced"   # off, subtle, balanced or cinematic
# libraries = ["my-sounds/library.toml"]   # your own sounds, with their licenses
# cues = "cues.json"                       # a hand-edited cue sheet instead of the director's
# max_new_generated = 10                  # most sounds one run may newly generate (paid)

[cast]
narrator_voice = "bm_george"
default_voice = "am_michael"
# first_person = "watson"   # who "I" is, for first-person narration

# [cast.characters.holmes]
# name = "Sherlock Holmes"
# aliases = ["Holmes"]
# pronoun = "he"
# voice = "bm_lewis"
"""


def write_template(root: Path, *, title: str, source: Path) -> Path:
    """Create ``root/cinemaudio.toml`` from the template; refuse to overwrite."""
    path = root / CONFIG_FILE
    if path.exists():
        raise ConfigError(f"{path} already exists")
    root.mkdir(parents=True, exist_ok=True)
    relative = Path(os.path.relpath(source.resolve(), root.resolve())).as_posix()
    path.write_text(
        TEMPLATE.format(title=_toml_string(title), source=_toml_string(relative)), encoding="utf-8"
    )
    return path


def _toml_string(value: str) -> str:
    """Quote ``value`` for TOML (a JSON string is a valid TOML basic string)."""
    return to_json(value).decode()
