"""Kokoro 82M (local, Apache 2.0) TTS provider.

The model (~300 MB) downloads from Hugging Face on first use.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from audiobook import config

KOKORO_REPO_ID = "hexgrad/Kokoro-82M"


class KokoroProvider:
    name = "kokoro"
    sample_rate = config.SAMPLE_RATE

    def __init__(self) -> None:
        self._pipelines: dict[str, Any] = {}  # lang_code -> KPipeline

    def _pipeline(self, lang_code: str) -> Any:
        if lang_code not in self._pipelines:
            # Imported lazily: pulls in torch, slow and heavy.
            from kokoro import KPipeline

            self._pipelines[lang_code] = KPipeline(lang_code=lang_code, repo_id=KOKORO_REPO_ID)
        return self._pipelines[lang_code]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> np.ndarray:
        pipeline = self._pipeline(config.lang_code_for_voice(voice))
        # split_pattern=None: we already chunked the text; don't let Kokoro
        # re-split on newlines. It may still yield several segments if a chunk
        # exceeds its 510-token limit, so concatenate whatever comes back.
        parts = []
        for result in pipeline(text, voice=voice, speed=speed, split_pattern=None):
            if result.audio is not None:
                parts.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts)
