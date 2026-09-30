"""TTS provider interface. Pipelines depend on this, never on a concrete engine."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class TTSProvider(Protocol):
    name: str
    sample_rate: int

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> np.ndarray:
        """Return mono float32 audio in [-1, 1] at `sample_rate`."""
        ...
