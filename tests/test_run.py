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
from cinemaudio.pipeline.stages import StageError, build_stages
from cinemaudio.providers import ProviderError
from cinemaudio.providers.fake import FakeVoice
from cinemaudio.schemas import Mode
from cinemaudio.testing import ScriptedChatModel, tool_call

ALL_STAGES = [
    Stage.INGEST, Stage.ADAPT_FICTION, Stage.CAST, Stage.SCORE,
    Stage.RENDER, Stage.MIX, Stage.REVIEW,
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


def test_checkpoint_allowlist_covers_the_state() -> None:
    names = {name for _, name in checkpoint_types()}
    assert {"ProjectState", "Script", "ScriptLine", "SourceText", "Casting", "Stage"} <= names
    assert {"MixResult", "ReviewReport", "LineKind", "Mode"} <= names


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
