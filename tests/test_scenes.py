"""Scene splitting: the rules, the scene agent, and the segment_scenes stage."""

from pathlib import Path

import pytest

from cinemaudio.agents import AgentDecisionError
from cinemaudio.config import CastSection, Project
from cinemaudio.fiction.adapt import build_script, verbatim_problems
from cinemaudio.fiction.attribution import RulesAttributor
from cinemaudio.fiction.scene_agent import SceneAgent, describe_chapter
from cinemaudio.fiction.scenes import (
    MIN_SOFT_SCENE_CHARS,
    RulesSceneSplitter,
    SceneBreak,
    SplitResult,
    analyse,
    regroup,
    same_lines,
    split_script,
)
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import SourceChapter, SourceText, build_chapter, ingest_txt, split_blocks
from cinemaudio.keys import KeyStore
from cinemaudio.pipeline import ProjectState, Stage
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.stages import StageError, build_stages
from cinemaudio.schemas import Chapter, Mode, Script
from cinemaudio.testing import ScriptedChatModel, tool_call

FILLER = "We talked of small things over the tea, and the clock ticked on the shelf."


def make_script(chapter: SourceChapter) -> Script:
    cast = CastSection()
    segments = segment_chapter(chapter)
    result = RulesAttributor().attribute(segments, cast)
    return build_script("T", chapter, segments, result, cast)


def chapter_of(paragraphs: list[str], wide: list[bool] | None = None) -> SourceChapter:
    return build_chapter("ch01", paragraphs, wide_gaps=wide or [])


def long_paragraphs(n: int) -> list[str]:
    """``n`` narration paragraphs, about :data:`MIN_SOFT_SCENE_CHARS` long in all."""
    return [FILLER] * n


ENOUGH = MIN_SOFT_SCENE_CHARS // len(FILLER) + 1
"""Paragraphs of filler that make a scene long enough for a soft break."""


def split(chapter: SourceChapter) -> tuple[Script, SplitResult]:
    script, results = split_script(
        make_script(chapter), {chapter.id: chapter}, RulesSceneSplitter()
    )
    return script, results[0]


# ------------------------------------------------------------------- ingest


def test_ingest_marks_wide_gaps() -> None:
    blocks = split_blocks("a\n\nb\n\n\nc\n \n \nd")
    assert blocks == [("a", False), ("b", False), ("c", True), ("d", True)]
    chapter = chapter_of(["a", "b", "c"], [True, False, True])
    assert [p.break_before for p in chapter.paragraphs] == [False, False, True]


def test_ingested_story_keeps_its_section_gaps(scandal_path: Path) -> None:
    chapter = ingest_txt(scandal_path).chapters[0]
    marked = [chapter.text[p.start : p.end] for p in chapter.paragraphs if p.break_before]
    assert {"I.", "II.", "III."} <= set(marked)


# -------------------------------------------------------------------- rules


def test_full_story_splits_at_sections_and_time_jumps(scandal_path: Path) -> None:
    source = ingest_txt(scandal_path).chapters[0]
    script, result = split(source)
    hard = [b.reason for b in result.breaks if b.hard]
    soft = [b.reason for b in result.breaks if not b.hard]
    assert hard == ["section heading 'II.'", "section heading 'III.'"]
    assert any('"One night"' in r for r in soft)
    assert any('"It was a quarter past six"' in r for r in soft)
    scenes = list(script.scenes())
    assert [s.id for s in scenes] == [f"ch01-sc{n:02d}" for n in range(1, len(scenes) + 1)]
    assert [s.title for s in scenes if s.title] == ["II.", "III."]
    # The title and the section number open the first scene together.
    assert scenes[0].lines[0].text == "I. A SCANDAL IN BOHEMIA"
    assert len(scenes[0].lines) > 2
    assert not verbatim_problems(script, source)


def test_splitting_only_regroups_lines(scandal_path: Path) -> None:
    source = ingest_txt(scandal_path).chapters[0]
    before = make_script(source)
    after, _ = split(source)
    assert same_lines(before, after)
    assert len(list(after.scenes())) > 1


def test_demo_excerpts_stay_one_scene(scene: SourceChapter) -> None:
    script, result = split(scene)
    assert result.breaks == []
    assert len(list(script.scenes())) == 1


def test_a_marker_always_breaks_even_a_short_scene() -> None:
    chapter = chapter_of(["We sat down.", "* * *", "Morning came."])
    script, result = split(chapter)
    assert [b.reason for b in result.breaks] == ["scene-break marker '* * *'"]
    assert [len(s.lines) for s in script.scenes()] == [1, 1]


def test_soft_breaks_need_long_scenes_on_both_sides() -> None:
    jump = "The next morning we took the early train to Leatherhead."
    long_enough = chapter_of([*long_paragraphs(ENOUGH), jump, *long_paragraphs(ENOUGH)])
    _, result = split(long_enough)
    assert [b.reason for b in result.breaks] == ['time or place moves on: "The next morning"']
    too_soon = chapter_of([*long_paragraphs(2), jump, *long_paragraphs(ENOUGH)])
    assert split(too_soon)[1].breaks == []
    too_late = chapter_of([*long_paragraphs(ENOUGH), jump, *long_paragraphs(2)])
    assert split(too_late)[1].breaks == []


def test_a_wide_gap_is_a_soft_break_unless_speech_follows() -> None:
    paragraphs = [*long_paragraphs(ENOUGH), "We went home.", *long_paragraphs(ENOUGH)]
    wide = [False] * len(paragraphs)
    wide[ENOUGH] = True
    _, result = split(chapter_of(paragraphs, wide))
    assert [b.reason for b in result.breaks] == ["wide gap in the text"]
    paragraphs[ENOUGH] = "\u201cVery truly yours,\u201d she wrote."
    assert split(chapter_of(paragraphs, wide))[1].breaks == []


def test_time_words_mid_paragraph_dont_break() -> None:
    jump = "I said that the next morning would do."
    chapter = chapter_of([*long_paragraphs(ENOUGH), jump, *long_paragraphs(ENOUGH)])
    assert split(chapter)[1].breaks == []


def test_regroup_puts_the_chapter_mood_on_every_scene(scene: SourceChapter) -> None:
    script = make_script(scene)
    chapter = script.chapters[0]
    tagged = chapter.model_copy(
        update={"scenes": [chapter.scenes[0].model_copy(update={"mood": ["tense"]})]}
    )
    lines = chapter.scenes[0].lines
    out = regroup(tagged, [SceneBreak(lines[5].id, "test")])
    assert [s.mood for s in out.scenes] == [["tense"], ["tense"]]
    assert out.scenes[1].lines[0].id == lines[5].id


# -------------------------------------------------------------------- agent


def _agent(model: ScriptedChatModel) -> SceneAgent:
    return SceneAgent(lambda: model, "scripted")


@pytest.fixture
def story(scandal_path: Path) -> tuple[Chapter, SourceChapter]:
    source = ingest_txt(scandal_path).chapters[0]
    return make_script(source).chapters[0], source


def test_agent_adds_soft_breaks_and_keeps_hard_ones(story: tuple[Chapter, SourceChapter]) -> None:
    chapter, source = story
    info = analyse(chapter, source)
    soft = next(c for c in info.candidates if c.soft and "quarter past six" in c.soft)
    model = ScriptedChatModel(
        replies=[
            tool_call(
                "submit_decision",
                "The walk to Briony Lodge starts a new scene.",
                breaks=[{"line_id": soft.line.id, "reason": "they set out", "title": "Dusk"}],
            )
        ]
    )
    result = _agent(model).split(chapter, source)
    rules = RulesSceneSplitter().split(chapter, source).breaks
    assert [b.line_id for b in result.breaks if b.hard] == [b.line_id for b in rules if b.hard]
    chosen = [b for b in result.breaks if not b.hard]
    assert [(b.line_id, b.title) for b in chosen] == [(soft.line.id, "Dusk")]
    assert result.trace is not None
    task = str(model.calls[0][1].content)
    assert "[HARD: section heading 'II.']" in task
    assert f"[{soft.line.id}]" in task


def test_agent_gets_one_retry_for_a_bad_break(story: tuple[Chapter, SourceChapter]) -> None:
    chapter, source = story
    starts = {c.line.id for c in analyse(chapter, source).candidates}
    lines = [line for scene in chapter.scenes for line in scene.lines]
    mid_paragraph = next(line.id for line in lines[1:] if line.id not in starts)
    model = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", breaks=[{"line_id": mid_paragraph, "reason": "x"}]),
            tool_call("submit_decision", breaks=[{"line_id": "nope", "reason": "x"}]),
        ]
    )
    with pytest.raises(AgentDecisionError, match="not lines where a scene can start"):
        _agent(model).split(chapter, source)


def test_agent_cant_make_a_tiny_scene(story: tuple[Chapter, SourceChapter]) -> None:
    chapter, source = story
    info = analyse(chapter, source)
    near = [c for c in info.candidates if c.hard is None][:2]
    model = ScriptedChatModel(
        replies=[
            tool_call(
                "submit_decision", breaks=[{"line_id": c.line.id, "reason": "x"} for c in near]
            ),
            tool_call("submit_decision", breaks=[]),
        ]
    )
    result = _agent(model).split(chapter, source)
    assert result.trace is not None
    assert "shorter than" in result.trace.steps[0].result
    assert all(b.hard for b in result.breaks)


def test_agent_task_and_fingerprint(story: tuple[Chapter, SourceChapter]) -> None:
    chapter, source = story
    text = describe_chapter(chapter, source, analyse(chapter, source).candidates)
    assert text.startswith("Chapter ch01 (")
    assert "[SOFT: time or place moves on" in text
    assert _agent(ScriptedChatModel(replies=[])).fingerprint() == "scene-agent/1/scripted"


# -------------------------------------------------------------------- stage


def _state(project: Project) -> ProjectState:
    source = ingest_txt(project.source_path).chapters[0]
    return ProjectState(
        mode=Mode.FICTION,
        source_path=project.source_path,
        project_dir=project.root,
        source=SourceText(path="x.txt", sha256="0", chapters=[source]),
        script=make_script(source),
    )


class Meddler(RulesSceneSplitter):
    """A broken splitter that drops a line."""

    def split(self, chapter: Chapter, source: SourceChapter) -> SplitResult:
        return SplitResult(breaks=[])

    def fingerprint(self) -> str:
        return "meddler"


def test_stage_publishes_scenes_and_caches_them(project: Project, keys: KeyStore) -> None:
    state = _state(project)
    stage = build_stages(RunContext(project, keys=keys))[Stage.SEGMENT_SCENES]
    update = stage(state)
    assert update["completed"] == [Stage.SEGMENT_SCENES]
    assert (project.build_dir / "script.json").exists()
    again = build_stages(RunContext(project, keys=keys))[Stage.SEGMENT_SCENES](state)
    assert again["script"] == update["script"]


def test_stage_refuses_a_splitter_that_changes_lines(
    project: Project, keys: KeyStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def drop_a_line(
        script: Script, sources: object, splitter: object
    ) -> tuple[Script, list[object]]:
        chapter = script.chapters[0]
        scene = chapter.scenes[0].model_copy(update={"lines": chapter.scenes[0].lines[1:]})
        out = script.model_copy(
            update={"chapters": [chapter.model_copy(update={"scenes": [scene]})]}
        )
        return out, []

    monkeypatch.setattr("cinemaudio.pipeline.stages.split_script", drop_a_line)
    stage = build_stages(RunContext(project, keys=keys, splitter_override=Meddler()))[
        Stage.SEGMENT_SCENES
    ]
    with pytest.raises(StageError, match="changed the script's lines"):
        stage(_state(project))


def test_context_builds_the_scene_agent_for_an_llm_spec(project: Project, keys: KeyStore) -> None:
    assert isinstance(RunContext(project, keys=keys).splitter, RulesSceneSplitter)
    config = project.config.model_copy(
        update={"providers": project.config.providers.model_copy(update={"scenes": "ollama:qwen3"})}
    )
    ctx = RunContext(Project(root=project.root, config=config), keys=keys)
    assert ctx.splitter.fingerprint().startswith("scene-agent/1/")


def test_traces_from_several_chapters_merge_into_one() -> None:
    from cinemaudio.agents.trace import DecisionTrace, TraceStep

    def trace(*tools: str) -> DecisionTrace:
        steps = [TraceStep(step=i + 1, tool=t, args={}, result="ok") for i, t in enumerate(tools)]
        return DecisionTrace(agent="scene_splitter", steps=steps)

    merged = DecisionTrace.merged("scene_splitter", [trace("a", "b"), trace("c")])
    assert [(s.step, s.tool) for s in merged.steps] == [(1, "a"), (2, "b"), (3, "c")]
