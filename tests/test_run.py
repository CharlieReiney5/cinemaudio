"""The real Phase 1 pipeline, end to end, offline: fake voice, rule-based script."""

import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from cinemaudio.audio import AudioClip
from cinemaudio.config import CastSection, Project
from cinemaudio.fiction.attribution import AttributionResult, RulesAttributor
from cinemaudio.fiction.scriptwriter import ScriptwriterAgent
from cinemaudio.fiction.segment import Segment, SegmentKind, segment_chapter
from cinemaudio.ingest import ingest_txt
from cinemaudio.keys import KeyStore
from cinemaudio.pipeline import ProjectState, Stage
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.run import CHECKPOINTS, checkpoint_types, run_project
from cinemaudio.pipeline.stages import FRESH_HINT, StageError, build_stages
from cinemaudio.providers import ProviderError
from cinemaudio.providers.fake import FakeVoice
from cinemaudio.schemas import Mode
from cinemaudio.sound.style import StyleName
from cinemaudio.testing import ScriptedChatModel, tool_call

ALL_STAGES = [
    Stage.INGEST, Stage.ADAPT_FICTION, Stage.SEGMENT_SCENES, Stage.TONE, Stage.CAST, Stage.RENDER,
    Stage.SCORE, Stage.MIX, Stage.REVIEW,
]  # fmt: skip


class CountingRules(RulesAttributor):
    def __init__(self) -> None:
        self.runs = 0

    def attribute(self, segments: Sequence[Segment], cast: CastSection) -> AttributionResult:
        self.runs += 1
        return super().attribute(segments, cast)


class FlakyVoice(FakeVoice):
    """Fails once, partway through rendering, like a dropped network call."""

    def __init__(self, fail_at: int) -> None:
        super().__init__()
        self.fail_at = fail_at

    def synthesize(self, text: str, voice: str, *, speed: float = 1.0) -> AudioClip:
        if len(self.calls) + 1 == self.fail_at:
            self.fail_at = 0
            raise ProviderError("voice service timed out")
        return super().synthesize(text, voice, speed=speed)


def context(project: Project, keys: KeyStore, **kwargs: object) -> RunContext:
    return RunContext(project, keys=keys, **kwargs)  # type: ignore[arg-type]


pytestmark = pytest.mark.usefixtures("needs_ffmpeg")


def test_one_command_makes_a_three_voice_mp3(project: Project, keys: KeyStore) -> None:
    progress: list[str] = []
    outcome = run_project(context(project, keys, report=progress.append))
    state = outcome.state

    assert state.completed == ALL_STAGES
    assert not outcome.resumed
    assert state.review is not None
    assert state.review.passed
    assert state.mix is not None
    assert state.casting is not None
    assert len({a.voice for a in state.casting.voices.values()}) == 3
    build = project.build_dir
    assert (project.root / state.mix.mp3) == build / "a-scandal-in-bohemia.mp3"
    for name in ("source", "script", "cast", "cues", "review"):
        json.loads((build / f"{name}.json").read_text())
    assert progress[0].startswith("ingest: 17 paragraphs")
    assert "render: 33 new, 0 from cache" in progress

    # Phase 2: the balanced style scores the scene from the starter library.
    assert "score: 1 ambience, 1 music_bed, 1 sfx, 1 stinger (balanced)" in progress
    assert state.cue_sheet is not None
    assert all(cue.asset is not None for cue in state.cue_sheet.cues)
    assert state.mix.cues == 4
    assert set(state.mix.stems) == {"dialogue", "music", "effects"}
    assert all((project.root / path).is_file() for path in state.mix.stems.values())
    assert state.mix.background_under_speech_db is not None
    assert state.mix.background_under_speech_db >= 15
    checks = {check.name: check.passed for check in state.review.checks}
    assert checks["dialogue clarity"]
    assert checks["sound licenses"]
    assert "CC0-1.0" in (build / "CREDITS.md").read_text()


def test_second_run_reuses_everything(project: Project, keys: KeyStore) -> None:
    run_project(context(project, keys))
    voice, rules = FakeVoice(), CountingRules()
    progress: list[str] = []
    outcome = run_project(
        context(
            project, keys, voice_override=voice, attributor_override=rules, report=progress.append
        )
    )
    assert not outcome.resumed  # the last run finished, so this is a new run...
    assert voice.calls == []  # ...that re-renders nothing
    assert rules.runs == 0  # and doesn't re-adapt
    assert "adapt: script unchanged, reused from cache" in progress
    assert any(line.endswith("(unchanged)") for line in progress)


def test_failed_run_resumes_where_it_stopped(project: Project, keys: KeyStore) -> None:
    rules = CountingRules()
    flaky = FlakyVoice(fail_at=20)
    with pytest.raises(ProviderError, match="timed out"):
        run_project(context(project, keys, voice_override=flaky, attributor_override=rules))
    assert rules.runs == 1
    assert len(flaky.calls) == 19

    progress: list[str] = []
    outcome = run_project(
        context(
            project, keys, voice_override=flaky, attributor_override=rules, report=progress.append
        )
    )
    assert outcome.resumed
    assert progress[0] == "resuming the last run from render"
    assert rules.runs == 1  # ingest and adapt were not run again
    assert "render: 14 new, 19 from cache" in progress
    assert outcome.state.completed == ALL_STAGES


def test_fresh_or_changed_config_starts_a_new_run(project: Project, keys: KeyStore) -> None:
    with pytest.raises(ProviderError):
        run_project(context(project, keys, voice_override=FlakyVoice(fail_at=5)))
    assert not run_project(context(project, keys), fresh=True).resumed

    slower = project.config.model_copy(
        update={"render": project.config.render.model_copy(update={"speed": 1.1})}
    )
    with pytest.raises(ProviderError):
        run_project(context(replace(project, config=slower), keys, voice_override=FlakyVoice(5)))
    assert not run_project(context(project, keys)).resumed  # not the config that stopped


def test_sound_style_changes_remix_without_rerendering(project: Project, keys: KeyStore) -> None:
    run_project(context(project, keys))
    voice = FakeVoice()
    progress: list[str] = []
    plain = run_project(
        context(
            project,
            keys,
            voice_override=voice,
            style_override=StyleName.OFF,
            report=progress.append,
        )
    ).state
    assert voice.calls == []  # the voices are reused; only the score and mix change
    assert "score: no cues (off)" in progress
    assert plain.mix is not None
    assert plain.mix.cues == 0
    assert plain.mix.stems == {}
    assert not (project.build_dir / "stems").exists()
    assert plain.review is not None
    assert "dialogue clarity" not in {check.name for check in plain.review.checks}


def test_no_music_plan_is_written_when_nothing_reads_it(project: Project, keys: KeyStore) -> None:
    # A paid tone agent with no key: any call to it would raise MissingKeyError.
    providers = project.config.providers.model_copy(update={"tone": "kimi:kimi-k3.1-pro"})
    paid = replace(project, config=project.config.model_copy(update={"providers": providers}))
    progress: list[str] = []
    off = context(paid, keys, style_override=StyleName.OFF, report=progress.append)
    state = run_project(off).state
    assert "tone: skipped, the off style has no music beds" in progress
    assert state.music_plan is None
    assert state.completed == ALL_STAGES
    assert not (project.build_dir / "music-plan.json").exists()

    (project.root / "my-cues.json").write_text(json.dumps({"cues": []}))
    sound = paid.config.sound.model_copy(update={"cues": Path("my-cues.json")})
    edited = replace(paid, config=paid.config.model_copy(update={"sound": sound}))
    progress.clear()
    state = run_project(context(edited, keys, report=progress.append)).state
    assert "tone: skipped, your cue sheet sets the music" in progress
    assert state.review is not None


def test_a_hand_edited_cue_sheet_wins(project: Project, keys: KeyStore) -> None:
    first_line = "ch01-l0001"
    sheet = {
        "schema_version": "0.1",
        "cues": [
            {
                "id": "rain",
                "type": "ambience",
                "anchor": {"line_id": first_line, "offset_ms": -500},
                "duration_ms": "scene_end",
                "intensity": 0.5,
                "request": {"kind": "library", "query": "rain on the window"},
            }
        ],
    }
    (project.root / "my-cues.json").write_text(json.dumps(sheet))
    sound = project.config.sound.model_copy(update={"cues": Path("my-cues.json")})
    edited = replace(project, config=project.config.model_copy(update={"sound": sound}))
    progress: list[str] = []
    state = run_project(context(edited, keys, report=progress.append)).state
    assert "score: using your cue sheet my-cues.json" in progress
    assert state.cue_sheet is not None
    (rain,) = state.cue_sheet.cues
    assert rain.asset is not None
    assert "Rain" in (rain.asset.attribution or "")

    sheet["cues"][0]["anchor"] = {"line_id": "ch09-l0001"}  # type: ignore[index]
    (project.root / "my-cues.json").write_text(json.dumps(sheet))
    with pytest.raises(StageError, match="can't use the cue sheet"):
        run_project(context(edited, keys), fresh=True)


def test_checkpoint_allowlist_covers_the_state() -> None:
    names = {name for _, name in checkpoint_types()}
    assert {"ProjectState", "Script", "ScriptLine", "SourceText", "Casting", "Stage"} <= names
    assert {"MixResult", "ReviewReport", "LineKind", "Mode"} <= names
    assert {"CueSheet", "Cue", "Asset", "CueType"} <= names


def test_nonfiction_is_a_clear_error_for_now(project: Project, keys: KeyStore) -> None:
    stage = build_stages(context(project, keys))[Stage.ADAPT_NONFICTION]
    state = ProjectState(mode=Mode.NONFICTION, source_path=Path("x"), project_dir=Path())
    with pytest.raises(StageError, match="Phase 3"):
        stage(state)
    with pytest.raises(StageError, match="source is missing"):
        build_stages(context(project, keys))[Stage.ADAPT_FICTION](state)


def test_api_keys_never_reach_project_files(project: Project, keys: KeyStore) -> None:
    """PRV-9: a key used by the scriptwriter appears in no output, cache or checkpoint."""
    secret = "sk-ant-TEST-0123456789-SECRET"
    keys.set("anthropic", secret)

    def model() -> ScriptedChatModel:
        keys.require("anthropic")  # the real provider passes the key to its client here
        return ScriptedChatModel(replies=[tool_call("submit_decision", **decision)])

    chapter = ingest_txt(
        project.source_path, start=project.config.source.start, end=project.config.source.end
    ).chapters[0]
    segments = segment_chapter(chapter)
    hints = RulesAttributor().attribute(segments, project.config.cast).attributions
    decision = {
        "attributions": [hints[s.id].model_dump() for s in segments if s.kind is SegmentKind.QUOTE],
        "mood": ["warm"],
    }
    agent = ScriptwriterAgent(model, "scripted")
    outcome = run_project(context(project, keys, attributor_override=agent))
    assert outcome.state.review is not None
    assert outcome.state.review.passed
    assert (project.build_dir / "traces" / "scriptwriter.trace.json").is_file()

    files = [p for p in project.root.rglob("*") if p.is_file()]
    assert any(p.name == CHECKPOINTS for p in files)
    for path in files:
        assert secret.encode() not in path.read_bytes(), path
    with closing(sqlite3.connect(project.state_dir / CHECKPOINTS)) as conn:
        dump = "\n".join(conn.iterdump())
    assert secret not in dump


def test_fallback_scenes_are_reported_and_a_fresh_run_retries_them(
    project: Project, keys: KeyStore
) -> None:
    from cinemaudio.cache import ContentCache
    from cinemaudio.sound.agent import SoundDirectorAgent

    cache = ContentCache(project.cache_dir)

    def run(agent: SoundDirectorAgent, *, fresh: bool = False) -> list[str]:
        said: list[str] = []
        run_project(
            context(project, keys, director_override=agent, report=said.append), fresh=fresh
        )
        return [line for line in said if line.startswith("score:")]

    gives_up = ScriptedChatModel(replies=[tool_call("list_cues") for _ in range(50)])
    first = run(SoundDirectorAgent(lambda: gives_up, "scripted", cache=cache, max_steps=1))
    fell_back = [line for line in first if "used the rules draft" in line]
    assert fell_back
    assert f"score: {FRESH_HINT}" in first

    def no_model() -> ScriptedChatModel:
        raise AssertionError("a plain rerun should reuse the cached score")

    second = run(SoundDirectorAgent(no_model, "scripted", cache=cache, max_steps=1))
    assert [line for line in second if "used the rules draft" in line] == fell_back

    decides = ScriptedChatModel(
        replies=[tool_call("submit_decision", summary="Fine.") for _ in range(len(fell_back))]
    )
    # The same kind of override as before: --fresh reaches it through the score stage.
    third = run(
        SoundDirectorAgent(lambda: decides, "scripted", cache=cache, max_steps=1), fresh=True
    )
    assert len(decides.calls) == len(fell_back)
    assert not any("used the rules draft" in line or "--fresh" in line for line in third)
    # With nothing left that fell back, a fresh run reuses the whole score.
    run(SoundDirectorAgent(no_model, "scripted", cache=cache, max_steps=1), fresh=True)


def test_a_resumed_fresh_run_still_retries_the_fallback_scenes(
    project: Project, keys: KeyStore
) -> None:
    from cinemaudio.cache import ContentCache
    from cinemaudio.sound.agent import SoundDirectorAgent

    cache = ContentCache(project.cache_dir)
    gives_up = ScriptedChatModel(replies=[tool_call("list_cues") for _ in range(50)])
    agent = SoundDirectorAgent(lambda: gives_up, "scripted", cache=cache, max_steps=1)
    run_project(context(project, keys, director_override=agent))
    fell_back = len(gives_up.calls)
    assert fell_back

    def out_of_credit() -> ScriptedChatModel:
        raise ProviderError("the host says the account is out of credit")

    broken = SoundDirectorAgent(out_of_credit, "scripted", cache=cache, max_steps=1)
    with pytest.raises(ProviderError):  # the fresh run stops in the score stage
        run_project(context(project, keys, director_override=broken), fresh=True)

    decides = ScriptedChatModel(
        replies=[tool_call("submit_decision", summary="Fine.") for _ in range(fell_back)]
    )
    said: list[str] = []
    agent = SoundDirectorAgent(lambda: decides, "scripted", cache=cache, max_steps=1)
    outcome = run_project(context(project, keys, director_override=agent, report=said.append))
    assert outcome.resumed  # a plain run picks the fresh one up where it stopped
    assert len(decides.calls) == fell_back  # and still asks again for the scenes that fell back
    assert not any("used the rules draft" in line for line in said)
