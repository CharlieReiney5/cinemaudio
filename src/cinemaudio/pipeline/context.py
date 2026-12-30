"""What the stages need besides the state: config, keys, cache and providers.

Providers are built lazily, on first use, so a run that only needs cached audio
never loads a TTS model, and a cached adaptation never needs an LLM key. Nothing
here is stored in the graph state or its checkpoints.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

from cinemaudio.cache import ContentCache
from cinemaudio.config import Project
from cinemaudio.fiction.attribution import Attributor, RulesAttributor
from cinemaudio.fiction.scene_agent import SceneAgent
from cinemaudio.fiction.scenes import RulesSceneSplitter, SceneSplitter
from cinemaudio.fiction.scriptwriter import ScriptwriterAgent
from cinemaudio.keys import KeyStore
from cinemaudio.providers import (
    MUSIC,
    SCRIPT_LLMS,
    SFX,
    VOICES,
    ProviderContext,
    SoundProvider,
    VoiceProvider,
)
from cinemaudio.sound.agent import SoundDirectorAgent
from cinemaudio.sound.director import RulesDirector, SoundDirector
from cinemaudio.sound.library import Library
from cinemaudio.sound.style import STYLES, Style, StyleName
from cinemaudio.sound.tone import RulesToner, Toner
from cinemaudio.sound.tone_agent import ToneAgent

RULES = "rules"
LIBRARY = "library"


def _quiet(message: str) -> None:
    """Default progress reporter: say nothing."""


@dataclass
class RunContext:
    """Everything a run's stages share."""

    project: Project
    keys: KeyStore = field(default_factory=KeyStore)
    report: Callable[[str], None] = _quiet
    voice_override: VoiceProvider | None = None
    attributor_override: Attributor | None = None
    director_override: SoundDirector | None = None
    splitter_override: SceneSplitter | None = None
    toner_override: Toner | None = None
    style_override: StyleName | None = None
    retry_fallbacks: bool = False
    """Ask the sound director agent again for scenes that fell back to the rules.

    Without it those scenes stay cached like any other decision, so a resumed run
    never pays twice; ``run --fresh`` sets it.
    """

    @cached_property
    def cache(self) -> ContentCache:
        """The project's content-addressed cache."""
        return ContentCache(self.project.cache_dir)

    def _provider_context(self, spec: str) -> ProviderContext:
        name = spec.partition(":")[0]
        return ProviderContext(
            keys=self.keys,
            cache_dir=self.project.cache_dir,
            settings=self.project.config.settings.get(name, {}),
        )

    @cached_property
    def voice(self) -> VoiceProvider:
        """The configured voice provider."""
        if self.voice_override is not None:
            return self.voice_override
        spec = self.project.config.providers.voice
        return VOICES.create(spec, self._provider_context(spec))

    @cached_property
    def attributor(self) -> Attributor:
        """Rules by default; the scriptwriter agent when a script LLM is configured."""
        if self.attributor_override is not None:
            return self.attributor_override
        spec = self.project.config.providers.script
        if spec == RULES:
            return RulesAttributor()
        llm = SCRIPT_LLMS.create(spec, self._provider_context(spec))
        return ScriptwriterAgent(llm.chat_model, llm.fingerprint())

    @cached_property
    def splitter(self) -> SceneSplitter:
        """Rules by default; the scene agent when an LLM is configured."""
        if self.splitter_override is not None:
            return self.splitter_override
        spec = self.project.config.providers.scenes
        if spec == RULES:
            return RulesSceneSplitter()
        llm = SCRIPT_LLMS.create(spec, self._provider_context(spec))
        return SceneAgent(llm.chat_model, llm.fingerprint())

    @cached_property
    def toner(self) -> Toner:
        """Rules by default; the tone agent when an LLM is configured."""
        if self.toner_override is not None:
            return self.toner_override
        spec = self.project.config.providers.tone
        if spec == RULES:
            return RulesToner()
        llm = SCRIPT_LLMS.create(spec, self._provider_context(spec))
        project = self.project.config.project
        return ToneAgent(
            llm.chat_model,
            llm.fingerprint(),
            title=project.title,
            synopsis=project.synopsis,
            cache_breakpoints=llm.name == "anthropic",
            cache=self.cache,
        )

    @cached_property
    def style(self) -> Style:
        """The sound style: the run's override, else the project's."""
        return STYLES[self.style_override or self.project.config.sound.style]

    @cached_property
    def library(self) -> Library:
        """The starter library plus any manifests the project lists."""
        extras = [self.project.root / p for p in self.project.config.sound.libraries]
        return Library.with_extras(extras)

    @cached_property
    def generators(self) -> dict[str, SoundProvider | None]:
        """The music and SFX generators, or ``None`` where the library is the only source."""
        providers = self.project.config.providers
        out: dict[str, SoundProvider | None] = {}
        for kind, spec, registry in (
            ("music", providers.music, MUSIC),
            ("sfx", providers.sfx, SFX),
        ):
            out[kind] = (
                None if spec == LIBRARY else registry.create(spec, self._provider_context(spec))
            )
        return out

    @cached_property
    def director(self) -> SoundDirector:
        """Rules by default; the sound director agent when an LLM is configured."""
        if self.director_override is not None:
            return self.director_override
        spec = self.project.config.providers.director
        if spec == RULES:
            return RulesDirector()
        llm = SCRIPT_LLMS.create(spec, self._provider_context(spec))
        providers = self.project.config.providers
        can = {"music": providers.music != LIBRARY, "sfx": providers.sfx != LIBRARY}
        return SoundDirectorAgent(
            llm.chat_model,
            llm.fingerprint(),
            generators=can,
            cache=self.cache,
            cache_breakpoints=llm.name == "anthropic",
            retry_fallbacks=self.retry_fallbacks,
        )
