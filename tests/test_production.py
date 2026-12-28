"""Casting, rendering, mixing and review: the steps after the script exists."""

from pathlib import Path

import pytest

from cinemaudio.audio import AudioError
from cinemaudio.cache import ContentCache
from cinemaudio.casting import CastingError, fixed_cast
from cinemaudio.config import CastSection, MixSection
from cinemaudio.fiction.adapt import build_script
from cinemaudio.fiction.attribution import AttributionResult, RulesAttributor
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import SourceChapter
from cinemaudio.mix import TAIL_MS, mix, pauses
from cinemaudio.providers.fake import FakeVoice
from cinemaudio.render import render_script
from cinemaudio.review import review
from cinemaudio.schemas import Script


@pytest.fixture
def script(scene: SourceChapter, cast: CastSection) -> Script:
    segments = segment_chapter(scene)
    return build_script("T", scene, segments, RulesAttributor().attribute(segments, cast), cast)


def test_fixed_cast(script: Script, cast: CastSection) -> None:
    casting = fixed_cast(script, cast, "fake", FakeVoice().voices())
    assert {c: a.voice for c, a in casting.voices.items()} == {
        "narrator": "bm_george",
        "holmes": "bm_lewis",
        "watson": "bm_daniel",
    }
    assert casting.voices["holmes"].reason == "set in config"


def test_unknown_and_new_speakers_get_the_default_voice(
    scene: SourceChapter, cast: CastSection
) -> None:
    segments = segment_chapter(scene)
    script = build_script("T", scene, segments, AttributionResult({}), cast)
    casting = fixed_cast(script, cast, "fake", FakeVoice().voices())
    assert casting.voices["unknown"].voice == "am_michael"


def test_cast_rejects_voices_the_provider_lacks(script: Script, cast: CastSection) -> None:
    bad = cast.model_copy(update={"narrator_voice": "zz_nobody"})
    with pytest.raises(CastingError, match="no voice named 'zz_nobody'"):
        fixed_cast(script, bad, "fake", FakeVoice().voices())


def test_render_caches_every_line(script: Script, cast: CastSection, tmp_path: Path) -> None:
    voice = FakeVoice()
    casting = fixed_cast(script, cast, "fake", voice.voices())
    cache = ContentCache(tmp_path / "cache")
    progress: list[tuple[int, int, bool]] = []
    first, stats = render_script(
        script, casting, voice, cache, tmp_path, on_line=lambda *p: progress.append(p)
    )
    assert (stats.rendered, stats.reused) == (33, 0)
    assert progress[-1] == (33, 33, False)
    again, stats = render_script(script, casting, voice, cache, tmp_path)
    assert (stats.rendered, stats.reused) == (0, 33)
    assert again == first
    assert len(voice.calls) == 33
    assert first[0].path.startswith("cache/render/")
    slower, stats = render_script(script, casting, voice, cache, tmp_path, speed=1.2)
    assert stats.rendered == 33  # speed is part of the key
    assert slower[0].key != first[0].key


def test_pauses_follow_paragraphs(script: Script, scene: SourceChapter) -> None:
    settings = MixSection(line_gap_ms=100, paragraph_gap_ms=500)
    gaps = pauses(script, scene, settings)
    assert len(gaps) == 33
    assert gaps[0] == 500  # paragraph 1 is one line of narration
    assert gaps[1] == 100  # "Wedlock suits you," then "he remarked." in one paragraph
    assert gaps[-1] == TAIL_MS


@pytest.mark.usefixtures("needs_ffmpeg")
def test_mix_and_review(
    script: Script, cast: CastSection, scene: SourceChapter, tmp_path: Path
) -> None:
    voice = FakeVoice()
    casting = fixed_cast(script, cast, "fake", voice.voices())
    renders, _ = render_script(script, casting, voice, ContentCache(tmp_path / "c"), tmp_path)
    settings = MixSection()
    out = tmp_path / "build"
    result, reused = mix(renders, pauses(script, scene, settings), settings, tmp_path, out, "demo")
    assert not reused
    assert (tmp_path / result.mp3).is_file()
    assert result.duration_ms > sum(r.duration_ms for r in renders)
    again, reused = mix(renders, pauses(script, scene, settings), settings, tmp_path, out, "demo")
    assert (again, reused) == (result, True)

    # A record from an older cinemaudio, or damaged on disk, means mix again, not crash.
    for stale in ('{"key": "old", "unknown_field": 1}', "{not json"):
        (out / "mix.json").write_text(stale, encoding="utf-8")
        redone, reused = mix(
            renders, pauses(script, scene, settings), settings, tmp_path, out, "demo"
        )
        assert (redone, reused) == (result, False)

    report = review(script, scene, casting, tmp_path / result.mp3, settings)
    assert report.passed, report.checks
    assert report.integrated_lufs == pytest.approx(-16, abs=0.5)
    assert len(report.needs_review) == 8

    quiet = review(script, scene, casting, tmp_path / result.mp3, MixSection(target_lufs=-23))
    assert not quiet.passed
    assert [c.name for c in quiet.checks if not c.passed] == ["loudness"]


def test_mix_needs_lines(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="no rendered lines"):
        mix([], [], MixSection(), tmp_path, tmp_path, "x")
