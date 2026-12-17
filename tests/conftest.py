import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from cinemaudio.config import CastSection, Project
from cinemaudio.ingest import SourceChapter, ingest_txt
from cinemaudio.keys import KeyStore
from cinemaudio.testing import MemoryKeyring

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script_data() -> dict[str, Any]:
    """A small, valid fiction script as plain JSON-style data."""
    return {
        "schema_version": "0.1",
        "title": "A Scandal in Bohemia",
        "mode": "fiction",
        "characters": [
            {"id": "narrator", "name": "Dr. Watson"},
            {"id": "holmes", "name": "Sherlock Holmes", "aliases": ["Holmes"]},
        ],
        "chapters": [
            {
                "id": "ch1",
                "title": "Chapter I",
                "scenes": [
                    {
                        "id": "ch1-s1",
                        "mood": ["warm", "quiet"],
                        "lines": [
                            {
                                "id": "L1",
                                "speaker": "narrator",
                                "kind": "narration",
                                "text": "To Sherlock Holmes she is always the woman.",
                                "source": {"chapter_id": "ch1", "start": 0, "end": 43},
                            },
                            {
                                "id": "L2",
                                "speaker": "holmes",
                                "kind": "dialogue",
                                "text": "Wedlock suits you.",
                                "attribution_confidence": 0.95,
                            },
                        ],
                    }
                ],
            }
        ],
    }


CORPUS = ROOT / "test-corpus"
EXAMPLE = ROOT / "examples" / "scandal-in-bohemia" / "cinemaudio.toml"


SCENE_START = "His manner was not effusive"
SCENE_END = "Read it aloud."


@pytest.fixture
def scandal_path() -> Path:
    return CORPUS / "a-scandal-in-bohemia.txt"


@pytest.fixture
def scene(scandal_path: Path) -> SourceChapter:
    """The Phase 1 demo scene: Watson's visit to Baker Street."""
    return ingest_txt(scandal_path, start=SCENE_START, end=SCENE_END).chapters[0]


@pytest.fixture
def cast(project: Project) -> CastSection:
    return project.config.cast


@pytest.fixture
def needs_ffmpeg() -> None:
    """Skip without ffmpeg, unless CI says it must be there (then the test fails)."""
    if shutil.which("ffmpeg") is None and not os.environ.get("CINEMAUDIO_REQUIRE_FFMPEG"):
        pytest.skip("ffmpeg isn't installed")


@pytest.fixture
def keyring() -> MemoryKeyring:
    return MemoryKeyring()


@pytest.fixture
def keys(tmp_path: Path, keyring: MemoryKeyring) -> KeyStore:
    """A key store that touches nothing outside ``tmp_path``."""
    return KeyStore(
        environ={},
        dotenv_path=tmp_path / ".env",
        keyring=keyring,
        credentials_path=tmp_path / "config" / "credentials.toml",
    )


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    """The example project, pointed at the corpus and the fake voice."""
    root = tmp_path / "scandal"
    root.mkdir()
    source = (CORPUS / "a-scandal-in-bohemia.txt").as_posix()
    text = EXAMPLE.read_text(encoding="utf-8")
    text = text.replace('"../../test-corpus/a-scandal-in-bohemia.txt"', f'"{source}"')
    text = text.replace('voice = "kokoro"', 'voice = "fake"')
    (root / "cinemaudio.toml").write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def project(project_dir: Path) -> Project:
    return Project.load(project_dir)


@pytest.fixture(scope="session")
def sound_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One cache of synthesized library sounds, shared by every test in the session."""
    return tmp_path_factory.mktemp("sound-cache")


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, sound_cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep caches and config written by code under test out of the real home."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("CINEMAUDIO_SOUND_CACHE", str(sound_cache))
