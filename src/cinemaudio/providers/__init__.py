"""Provider adapters. Importing this package registers every built-in adapter."""

from cinemaudio.providers import fake, kokoro, llm
from cinemaudio.providers.base import (
    MUSIC,
    SCRIPT_LLMS,
    SFX,
    VOICES,
    ProviderContext,
    ProviderError,
    Registry,
    ScriptLLM,
    SoundProvider,
    VoiceInfo,
    VoiceProvider,
)

__all__ = [
    "MUSIC",
    "SCRIPT_LLMS",
    "SFX",
    "VOICES",
    "ProviderContext",
    "ProviderError",
    "Registry",
    "ScriptLLM",
    "SoundProvider",
    "VoiceInfo",
    "VoiceProvider",
    "fake",
    "kokoro",
    "llm",
]
