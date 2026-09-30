"""Text-to-speech providers."""

from __future__ import annotations

from audiobook.tts.base import TTSProvider


def get_provider(name: str = "kokoro") -> TTSProvider:
    if name == "kokoro":
        from audiobook.tts.kokoro import KokoroProvider

        return KokoroProvider()
    raise ValueError(f"Unknown TTS provider: {name!r}")


__all__ = ["TTSProvider", "get_provider"]
