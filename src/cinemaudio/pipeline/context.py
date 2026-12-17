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
from cinemaudio.fiction.scriptwriter import ScriptwriterAgent
from cinemaudio.keys import KeyStore
from cinemaudio.providers import SCRIPT_LLMS, VOICES, ProviderContext, VoiceProvider

RULES = "rules"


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
