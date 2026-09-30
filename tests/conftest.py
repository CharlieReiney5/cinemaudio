from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

CORPUS = Path(__file__).resolve().parent.parent / "test-corpus" / "a-scandal-in-bohemia.txt"


@pytest.fixture
def scandal_snippet() -> str:
    """Title heading, section I (first ~20 lines), and the start of section II."""
    lines = CORPUS.read_text(encoding="utf-8").splitlines()
    ii = lines.index("II.")
    return "\n".join(lines[:25] + [""] + lines[ii: ii + 12]) + "\n"


class FakeTTS:
    """Stand-in provider: 10 ms of silence per character, records calls."""

    name = "fake"
    sample_rate = 24_000

    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> np.ndarray:
        self.calls.append(text)
        return np.zeros(len(text) * 240, dtype=np.float32)


@pytest.fixture
def fake_tts() -> FakeTTS:
    return FakeTTS()
