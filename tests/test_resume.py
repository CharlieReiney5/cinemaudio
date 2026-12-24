"""Resuming a failed run must not reuse work made from an older source or sound style."""

from pathlib import Path

import pytest

from cinemaudio.audio import AudioClip
from cinemaudio.config import Project
from cinemaudio.keys import KeyStore
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.run import run_project
from cinemaudio.providers import ProviderError
from cinemaudio.providers.fake import FakeVoice
from cinemaudio.sound.style import StyleName

pytestmark = pytest.mark.usefixtures("needs_ffmpeg")


class FailsOnce(FakeVoice):
    def __init__(self) -> None:
        super().__init__()
        self.failed = False

    def synthesize(self, text: str, voice: str, *, speed: float = 1.0) -> AudioClip:
        if not self.failed:
            self.failed = True
            raise ProviderError("voice service timed out")
        return super().synthesize(text, voice, speed=speed)


def test_edited_source_is_read_again_after_a_failed_run(
    project_dir: Path, scandal_path: Path, keys: KeyStore
) -> None:
    source = project_dir / "story.txt"
    source.write_text(scandal_path.read_text(encoding="utf-8"), encoding="utf-8")
    config = project_dir / "cinemaudio.toml"
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace(f'"{scandal_path.as_posix()}"', '"story.txt"'), encoding="utf-8")
    project = Project.load(project_dir)

    voice = FailsOnce()
    with pytest.raises(ProviderError):
        run_project(RunContext(project, keys=keys, voice_override=voice))

    # The user fixes the text and runs again; the config itself is unchanged.
    edited = source.read_text(encoding="utf-8").replace("a kindly eye", "a friendly eye")
    source.write_text(edited, encoding="utf-8")
    outcome = run_project(RunContext(project, keys=keys, voice_override=voice))

    assert not outcome.resumed
    assert outcome.state.script is not None
    first = next(outcome.state.script.lines())
    assert "a friendly eye" in first.text


def test_a_new_sound_style_starts_a_new_run(project_dir: Path, keys: KeyStore) -> None:
    project = Project.load(project_dir)
    voice = FailsOnce()
    with pytest.raises(ProviderError):
        run_project(RunContext(project, keys=keys, voice_override=voice))

    # `run --sound off` after a failed balanced run: same config, different style.
    off = RunContext(project, keys=keys, voice_override=voice, style_override=StyleName.OFF)
    outcome = run_project(off)

    assert not outcome.resumed
    assert outcome.state.cue_sheet is not None
    assert outcome.state.cue_sheet.cues == []
