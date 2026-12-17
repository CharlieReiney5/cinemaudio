"""Provider interfaces and the registry (PRV-1).

Four kinds of provider sit behind small protocols: script LLMs, voices (TTS), music
and sound effects. Adapters register a factory by name; the pipeline asks the
registry for whatever the project config names, so swapping a provider is a config
change, never a code change (M3).

A factory gets a :class:`ProviderContext`: its settings table from the project
config, the key store, and a cache folder. Keys are fetched by the adapter that
needs them and never pass through project state.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from cinemaudio.audio import AudioClip
    from cinemaudio.keys import KeyStore


class ProviderError(RuntimeError):
    """A provider is unknown, misconfigured or failed."""


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    """One voice a TTS provider offers."""

    id: str
    language: str
    description: str = ""


@runtime_checkable
class VoiceProvider(Protocol):
    """Text-to-speech. One call renders one script line."""

    name: str

    def fingerprint(self) -> str:
        """Model and version identity; part of every render cache key."""
        ...

    def voices(self) -> Sequence[VoiceInfo]:
        """List the voices this provider can use."""
        ...

    def synthesize(self, text: str, voice: str, *, speed: float = 1.0) -> "AudioClip":
        """Speak ``text`` in ``voice`` and return mono 16-bit PCM."""
        ...


@runtime_checkable
class ScriptLLM(Protocol):
    """A chat model for the scriptwriter and other agents."""

    name: str

    def fingerprint(self) -> str:
        """Identify the provider and model; part of the adaptation cache key."""
        ...

    def chat_model(self) -> "BaseChatModel":
        """Build a LangChain chat model that supports tool calling."""
        ...


@dataclass(frozen=True, slots=True)
class GeneratedSound:
    """Audio a generator made, with what the credits need to say about it."""

    data: bytes
    suffix: str
    source: str
    license: str
    attribution: str | None = None


@runtime_checkable
class SoundProvider(Protocol):
    """Generates music or a sound effect from a text prompt (SND-1).

    The royalty-free library is the default and needs no provider; a generator is
    only used for cues whose request is ``kind = "generate"``.
    """

    name: str

    def fingerprint(self) -> str:
        """Model and settings identity; part of the generated asset's cache key."""
        ...

    def generate(self, prompt: str, *, duration_ms: int | None, loop: bool) -> GeneratedSound:
        """Make audio for ``prompt``; ``loop`` asks for a seamlessly looping result."""
        ...


@dataclass(frozen=True, slots=True)
class ProviderContext:
    """What a provider factory is given."""

    keys: "KeyStore"
    cache_dir: Path
    settings: Mapping[str, Any] = field(default_factory=dict)
    model: str | None = None
    """The part after ``:`` in a spec like ``anthropic:claude-sonnet-5-5``."""


class Registry[P]:
    """Named factories for one kind of provider."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[[ProviderContext], P]] = {}

    def register(
        self, name: str
    ) -> Callable[[Callable[[ProviderContext], P]], Callable[[ProviderContext], P]]:
        """Register the decorated factory under ``name``."""

        def add(factory: Callable[[ProviderContext], P]) -> Callable[[ProviderContext], P]:
            if name in self._factories:
                raise ValueError(f"{self.kind} provider {name!r} is already registered")
            self._factories[name] = factory
            return factory

        return add

    def names(self) -> list[str]:
        """Every registered name, sorted."""
        return sorted(self._factories)

    def create(self, spec: str, context: ProviderContext) -> P:
        """Build the provider for ``spec`` (``name`` or ``name:model``)."""
        name, _, model = spec.partition(":")
        factory = self._factories.get(name)
        if factory is None:
            known = ", ".join(self.names()) or "none"
            raise ProviderError(f"unknown {self.kind} provider {name!r} (known: {known})")
        if model:
            context = ProviderContext(context.keys, context.cache_dir, context.settings, model)
        return factory(context)


VOICES: Registry[VoiceProvider] = Registry("voice")
SCRIPT_LLMS: Registry[ScriptLLM] = Registry("script")
MUSIC: Registry[SoundProvider] = Registry("music")
SFX: Registry[SoundProvider] = Registry("sfx")
