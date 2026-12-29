"""The LLM tone agent: one cached conversation per book, with a rules fallback."""

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from cinemaudio.cache import ContentCache
from cinemaudio.config import CastSection, Project
from cinemaudio.fiction.adapt import build_script
from cinemaudio.fiction.attribution import RulesAttributor
from cinemaudio.fiction.scenes import SceneBreak, regroup
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import build_chapter
from cinemaudio.keys import KeyStore
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.run import run_project
from cinemaudio.schemas import Change, CueType, Mode, Mood, Script
from cinemaudio.sound import tone_agent
from cinemaudio.sound.tone import RulesToner
from cinemaudio.sound.tone_agent import ToneAgent, describe_chapter
from cinemaudio.testing import ScriptedChatModel, tool_call

CALM = "We sat by the fire in the old armchair, glad and smiling, my friend in good cheer."
DANGER = "Then a sudden shout from the street, a scream of fear, and panic and terror below."


def chapter_script(chapter_id: str, *scenes: list[str]) -> Script:
    cast = CastSection()
    chapter = build_chapter(chapter_id, [t for scene in scenes for t in scene])
    segments = segment_chapter(chapter)
    script = build_script("T", chapter, segments, RulesAttributor().attribute(segments, cast), cast)
    lines = list(script.lines())
    breaks, at = [], 0
    for scene in scenes[:-1]:
        at += len(scene)
        breaks.append(SceneBreak(lines[at].id, "test"))
    return script.model_copy(update={"chapters": [regroup(script.chapters[0], breaks)]})


def book(*chapters: Script) -> Script:
    return Script(
        title="T",
        mode=Mode.FICTION,
        characters=chapters[0].characters,
        chapters=[c.chapters[0] for c in chapters],
    )


@pytest.fixture
def two_chapters() -> Script:
    return book(
        chapter_script("ch01", [CALM] * 4, [CALM] * 2 + [DANGER] * 3),
        chapter_script("ch02", [DANGER] * 3),
    )


def entry(line_id: str, mood: str, change: str = "opening", **kw: Any) -> dict[str, Any]:
    return {
        "line_id": line_id,
        "tone": kw.pop("tone", f"{mood} music"),
        "mood": mood,
        "energy": kw.pop("energy", 3),
        "tempo": kw.pop("tempo", "medium"),
        "change": change,
        **kw,
    }


def plan_ch01() -> dict[str, Any]:
    return {
        "segments": [
            entry("ch01-l0001", "warm", tone="a fireside evening", energy=2, tempo="slow"),
            entry("ch01-l0005", "warm"),
            entry("ch01-l0007", "action", "attack", confidence=0.9, energy=5, tempo="fast"),
        ],
        "summary": "A quiet evening ends in a street fight.",
    }


def plan_ch02() -> dict[str, Any]:
    return {"segments": [entry("ch02-l0001", "tense")], "summary": "The fight goes on."}


def agent(model: ScriptedChatModel, **kw: Any) -> ToneAgent:
    return ToneAgent(lambda: model, "scripted", title="A Scandal", **kw)


def test_agent_writes_the_plan_and_builds_on_earlier_chapters(two_chapters: Script) -> None:
    model = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", "Calm, then the fight.", **plan_ch01()),
            tool_call("submit_decision", **plan_ch02()),
        ]
    )
    result = agent(model, synopsis="Holmes meets his match.").tone(two_chapters)
    result.plan.check_against(two_chapters)
    plan = result.plan.segments
    assert [(s.id, s.change, s.mood) for s in plan] == [
        ("ch01-sc01-m01", Change.START, Mood.WARM),
        ("ch01-sc02-m01", Change.SCENE_BREAK, Mood.WARM),
        ("ch01-sc02-m02", Change.ATTACK, Mood.ACTION),
        ("ch02-sc01-m01", Change.SCENE_BREAK, Mood.TENSE),
    ]
    assert plan[0].tone == "a fireside evening"
    assert plan[2].confidence == 0.9
    assert result.notes == []

    first, second = model.calls
    # The second call repeats the first call's prompt exactly, then adds to it,
    # so a provider can bill the repeated part at its cached rate.
    assert [m.content for m in second[:2]] == [m.content for m in first[:2]]
    assert isinstance(second[0], SystemMessage)
    assert "Holmes meets his match." in str(second[0].content)
    assert isinstance(second[2], AIMessage)
    assert "Music plan:" in str(second[2].content)
    assert "A quiet evening ends in a street fight." in str(second[2].content)
    assert isinstance(second[3], HumanMessage)
    assert "Chapter ch02" in str(second[3].content)


def test_a_bad_chapter_falls_back_to_the_rules(two_chapters: Script) -> None:
    missing_scene = {"segments": [entry("ch01-l0001", "warm")], "summary": ""}
    model = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", **missing_scene),
            tool_call("submit_decision", **missing_scene),
            tool_call("submit_decision", **plan_ch02()),
        ]
    )
    result = agent(model).tone(two_chapters)
    result.plan.check_against(two_chapters)
    assert len(result.notes) == 1
    assert result.notes[0].startswith("ch01: used the keyword rules")
    rules = RulesToner().tone(two_chapters).plan.segments
    ch01 = [s for s in result.plan.segments if s.scene_id.startswith("ch01")]
    assert ch01 == [s for s in rules if s.scene_id.startswith("ch01")]
    errors = [str(m.content) for m in model.calls[1] if m.type == "tool"]
    assert any("no opening entry for the scenes starting at ch01-l0005" in e for e in errors)


def test_opening_must_be_on_each_scenes_first_line(two_chapters: Script) -> None:
    wrong = plan_ch01()
    wrong["segments"][2]["change"] = "opening"
    model = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", **wrong),
            tool_call("submit_decision", **plan_ch01()),
            tool_call("submit_decision", **plan_ch02()),
        ]
    )
    result = agent(model).tone(two_chapters)
    assert result.notes == []
    assert "use change 'opening' exactly" in result.trace.steps[0].result


def test_a_long_conversation_starts_again_with_a_recap(
    two_chapters: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tone_agent, "MAX_HISTORY_CHARS", 10)
    model = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", **plan_ch01()),
            tool_call("submit_decision", **plan_ch02()),
        ]
    )
    agent(model).tone(two_chapters)
    second = model.calls[1]
    assert len(second) == 2  # instructions and the task: the history was dropped
    task = str(second[1].content)
    assert task.startswith("The story so far")
    assert "ch01: A quiet evening ends in a street fight." in task


def test_anthropic_gets_cache_breakpoints(two_chapters: Script) -> None:
    model = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", **plan_ch01()),
            tool_call("submit_decision", **plan_ch02()),
        ]
    )
    agent(model, cache_breakpoints=True).tone(two_chapters)
    system, *_, task = model.calls[1]
    for message in (system, task):
        assert isinstance(message.content, list)
        assert message.content[0]["cache_control"] == {"type": "ephemeral"}  # type: ignore[index]


def test_fingerprint_follows_the_book_context() -> None:
    model = ScriptedChatModel(replies=[])
    plain = agent(model).fingerprint()
    assert plain.startswith("tone-agent/1/scripted/")
    assert agent(model, synopsis="A new synopsis.").fingerprint() != plain


def test_task_lists_scenes_and_lines(two_chapters: Script) -> None:
    text = describe_chapter(two_chapters.chapters[0])
    assert "Scene ch01-sc02" in text
    assert "[ch01-l0007] narrator: Then a sudden shout" in text
    assert describe_chapter(two_chapters.chapters[1], ["ch01: a fight"]).startswith(
        "The story so far (earlier chapters):\nch01: a fight"
    )


@pytest.mark.parametrize(("spec", "marks"), [("kimi:kimi-k3.1-pro", False), ("anthropic", True)])
def test_context_builds_the_tone_agent(
    project: Project, keys: KeyStore, spec: str, marks: bool
) -> None:
    providers = project.config.providers.model_copy(update={"tone": spec})
    config = project.config.model_copy(update={"providers": providers})
    toner = RunContext(Project(root=project.root, config=config), keys=keys).toner
    assert isinstance(toner, ToneAgent)
    assert toner.cache_breakpoints is marks
    assert toner.title == project.config.project.title


def test_rules_stay_the_default(project: Project, keys: KeyStore) -> None:
    assert isinstance(RunContext(project, keys=keys).toner, RulesToner)


def test_a_resumed_run_pays_only_for_chapters_it_hasnt_done(
    two_chapters: Script, tmp_path: Path
) -> None:
    cache = ContentCache(tmp_path / "cache")
    first = ScriptedChatModel(replies=[tool_call("submit_decision", **plan_ch01())])
    with pytest.raises(AssertionError, match="ran out of replies"):  # chapter 2 fails mid-book
        agent(first, cache=cache).tone(two_chapters)
    again = ScriptedChatModel(replies=[tool_call("submit_decision", **plan_ch02())])
    result = agent(again, cache=cache).tone(two_chapters)
    assert len(again.calls) == 1  # chapter 1 came from the cache
    assert [s.scene_id for s in result.plan.segments][-1] == "ch02-sc01"
    # The rebuilt history matches what the first run sent, so the host's cache still fits.
    assert [m.content for m in again.calls[0][:2]] == [m.content for m in first.calls[0][:2]]
    nothing_left = ScriptedChatModel(replies=[])
    assert agent(nothing_left, cache=cache).tone(two_chapters).plan == result.plan


def test_a_fallback_chapter_is_cached_and_cached_chapters_keep_their_trace(
    two_chapters: Script, tmp_path: Path
) -> None:
    cache = ContentCache(tmp_path / "cache")
    missing_scene = {"segments": [entry("ch01-l0001", "warm")], "summary": ""}
    first = ScriptedChatModel(
        replies=[
            tool_call("submit_decision", **missing_scene),
            tool_call("submit_decision", **missing_scene),
            tool_call("submit_decision", **plan_ch02()),
        ]
    )
    before = agent(first, cache=cache).tone(two_chapters)
    again = ScriptedChatModel(replies=[])  # every chapter, the fallback too, comes from the cache
    after = agent(again, cache=cache).tone(two_chapters)
    assert after.plan == before.plan
    assert after.notes == before.notes
    assert after.notes[0].startswith("ch01: used the keyword rules")
    assert [(s.tool, s.result) for s in after.trace.steps] == [
        (s.tool, s.result) for s in before.trace.steps
    ]
    assert any(s.tool == "submit_decision" for s in after.trace.steps)


@pytest.mark.usefixtures("needs_ffmpeg")
def test_the_whole_pipeline_scores_a_fallback_plan(project: Project, keys: KeyStore) -> None:
    # Both answers skip the first scene's opening, so the chapter falls back to the rules.
    bad = {"segments": [entry("ch01-l0002", "warm", "shift")], "summary": ""}
    model = ScriptedChatModel(replies=[tool_call("submit_decision", **bad) for _ in range(2)])
    toner = ToneAgent(
        lambda: model, "scripted", title="A Scandal", cache=ContentCache(project.cache_dir)
    )
    progress: list[str] = []
    ctx = RunContext(project, keys=keys, toner_override=toner, report=progress.append)
    state = run_project(ctx).state

    assert len(model.calls) == 2
    assert any(p.startswith("tone: ch01: used the keyword rules") for p in progress)
    assert state.script is not None
    assert state.music_plan is not None
    assert state.music_plan == RulesToner().tone(state.script).plan
    assert state.cue_sheet is not None
    assert any(c.type is CueType.MUSIC_BED for c in state.cue_sheet.cues)
    assert state.review is not None
    assert state.review.passed

    again = ScriptedChatModel(replies=[])  # a rerun reuses the plan and pays for nothing
    toner.model = lambda: again
    assert run_project(RunContext(project, keys=keys, toner_override=toner)).state == state
