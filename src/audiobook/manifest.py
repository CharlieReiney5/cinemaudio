"""Per-project clip manifest: lets `produce` skip clips that are already done.

A clip is reused only if its WAV exists AND the manifest records the same
hash of (text, voice, speed) - so editing the text or switching voice
regenerates exactly the affected clips.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def clip_key(text: str, voice: str, speed: float) -> str:
    return hashlib.sha256(f"{voice}|{speed:g}|{text}".encode("utf-8")).hexdigest()


def clip_name(index: int) -> str:
    """0-based chunk index -> 'NNNN.wav' (1-based, zero-padded)."""
    return f"{index + 1:04d}.wav"


class Manifest:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.clips: dict[str, str] = {}  # clip file name -> clip_key
        if path.exists():
            self.clips = json.loads(path.read_text(encoding="utf-8")).get("clips", {})

    def is_done(self, clips_dir: Path, name: str, key: str) -> bool:
        return (clips_dir / name).exists() and self.clips.get(name) == key

    def record(self, name: str, key: str) -> None:
        """Record a finished clip and persist immediately (crash-safe resume)."""
        self.clips[name] = key
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"clips": self.clips}, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: never leaves a half-written manifest
