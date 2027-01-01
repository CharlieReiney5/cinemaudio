"""Resuming a failed run must not reuse work made from older input files or sound style."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from cinemaudio.audio import AudioClip, AudioError
from cinemaudio.config import Project
from cinemaudio.keys import KeyStore
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.run import CHECKPOINTS, run_project
from cinemaudio.providers import ProviderError
from cinemaudio.providers.fake import FakeVoice
from cinemaudio.sound.style import StyleName
from cinemaudio.sound.synth import render_recipe, write_wav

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


def _threads(project: Project) -> set[str]:
    with closing(sqlite3.connect(project.state_dir / CHECKPOINTS)) as conn:
        return {row[0] for row in conn.execute("SELECT DISTINCT thread_id FROM checkpoints")}


def test_only_the_latest_run_keeps_its_checkpoints(project: Project, keys: KeyStore) -> None:
    voice = FailsOnce()
    with pytest.raises(ProviderError):
        run_project(RunContext(project, keys=keys, voice_override=voice))
    failed = _threads(project)
    assert len(failed) == 1

    # --fresh gives up on the failed run; a rerun after a finished run starts another.
    first = run_project(RunContext(project, keys=keys, voice_override=voice), fresh=True)
    assert _threads(project) == {first.thread_id}
    second = run_project(RunContext(project, keys=keys, voice_override=voice))
    assert not second.resumed
    assert _threads(project) == {second.thread_id}


def _use_files(project_dir: Path, sound: str) -> Project:
    """Point the example project at extra ``[sound]`` settings."""
    config = project_dir / "cinemaudio.toml"
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace("[sound]", f"[sound]\n{sound}", 1), encoding="utf-8")
    return Project.load(project_dir)


def _rain_cue(**extra: object) -> dict[str, object]:
    return {
        "id": "rain",
        "type": "ambience",
        "anchor": {"line_id": "ch01-l0001"},
        "duration_ms": "scene_end",
        "intensity": 0.5,
        "request": {"kind": "library", "query": "rain on the window"},
        **extra,
    }


def test_a_fixed_cue_sheet_is_read_again_after_a_failed_mix(
    project_dir: Path, keys: KeyStore
) -> None:
    (project_dir / "broken.wav").write_bytes(b"not audio")
    cues = project_dir / "cues.json"
    asset = {"path": "broken.wav", "source": "me", "license": "CC0-1.0"}
    cues.write_text(json.dumps({"cues": [_rain_cue(asset=asset)]}), encoding="utf-8")
    project = _use_files(project_dir, 'cues = "cues.json"')
    with pytest.raises(AudioError, match="can't decode"):
        run_project(RunContext(project, keys=keys))  # score passed; the mix failed

    # The user drops the broken file from the cue sheet and runs again.
    cues.write_text(json.dumps({"cues": [_rain_cue()]}), encoding="utf-8")
    outcome = run_project(RunContext(project, keys=keys))

    assert not outcome.resumed
    assert outcome.state.cue_sheet is not None
    (rain,) = outcome.state.cue_sheet.cues
    assert rain.asset is not None
    assert rain.asset.path != "broken.wav"


def test_a_fixed_sound_library_is_read_again_after_a_failed_mix(
    project_dir: Path, keys: KeyStore
) -> None:
    mine = project_dir / "my-sounds"
    mine.mkdir()
    (mine / "broken.wav").write_bytes(b"not audio")
    write_wav(mine / "rain.wav", render_recipe("amb_rain"))
    manifest = mine / "library.toml"
    entry = """\
[library]
name = "My sounds"
license = "CC0-1.0"

[[assets]]
id = "my_rain"
type = "ambience"
title = "My rain"
file = "{file}"
"""
    manifest.write_text(entry.format(file="broken.wav"), encoding="utf-8")
    cues = project_dir / "cues.json"
    sheet = {"cues": [_rain_cue(request={"kind": "library", "query": "my_rain"})]}
    cues.write_text(json.dumps(sheet), encoding="utf-8")
    project = _use_files(project_dir, 'libraries = ["my-sounds/library.toml"]\ncues = "cues.json"')
    with pytest.raises(AudioError, match="can't decode"):
        run_project(RunContext(project, keys=keys))

    # The user points the library entry at a good file and runs again.
    manifest.write_text(entry.format(file="rain.wav"), encoding="utf-8")
    outcome = run_project(RunContext(project, keys=keys))

    assert not outcome.resumed
    assert outcome.state.review is not None


def test_a_library_recording_fixed_in_place_is_read_again(
    project_dir: Path, keys: KeyStore
) -> None:
    mine = project_dir / "my-sounds"
    mine.mkdir()
    recording = mine / "rain.wav"
    recording.write_bytes(b"not audio")
    (mine / "library.toml").write_text(
        """\
[library]
name = "My sounds"
license = "CC0-1.0"

[[assets]]
id = "my_rain"
type = "ambience"
title = "My rain"
file = "rain.wav"
""",
        encoding="utf-8",
    )
    cues = project_dir / "cues.json"
    sheet = {"cues": [_rain_cue(request={"kind": "library", "query": "my_rain"})]}
    cues.write_text(json.dumps(sheet), encoding="utf-8")
    project = _use_files(project_dir, 'libraries = ["my-sounds/library.toml"]\ncues = "cues.json"')
    with pytest.raises(AudioError, match="can't decode"):
        run_project(RunContext(project, keys=keys))

    # The user replaces the recording under the same name; manifest and config are as before.
    write_wav(recording, render_recipe("amb_rain"))
    outcome = run_project(RunContext(project, keys=keys))

    assert not outcome.resumed  # resuming would mix the broken copy from the cache again
    assert outcome.state.review is not None


def test_a_cue_sheets_own_recording_edited_in_place_is_mixed_again(
    project_dir: Path, keys: KeyStore
) -> None:
    recording = project_dir / "my-rain.wav"
    write_wav(recording, render_recipe("amb_rain"))
    cues = project_dir / "cues.json"
    asset = {"path": "my-rain.wav", "source": "me", "license": "CC0-1.0"}
    cues.write_text(json.dumps({"cues": [_rain_cue(asset=asset)]}), encoding="utf-8")
    project = _use_files(project_dir, 'cues = "cues.json"')
    first = run_project(RunContext(project, keys=keys))
    assert first.state.mix is not None

    # The user re-exports their recording under the same name; the cue sheet is unchanged.
    write_wav(recording, render_recipe("amb_fireplace"))
    second = run_project(RunContext(project, keys=keys))

    assert second.state.mix is not None
    assert second.state.mix.key != first.state.mix.key
