"""The music plan: the keyword toner, bed matching, and the hard timing rules."""

import itertools
from pathlib import Path

import pytest

from cinemaudio.agents import SUBMIT_DECISION
from cinemaudio.config import CastSection
from cinemaudio.fiction.adapt import build_script
from cinemaudio.fiction.attribution import RulesAttributor
from cinemaudio.fiction.scenes import SceneBreak, regroup
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import build_chapter
from cinemaudio.schemas import Change, CueType, Mood, MusicPlan, MusicSegment, Script, Tempo
from cinemaudio.sound.agent import SoundDirectorAgent
from cinemaudio.sound.director import RulesDirector
from cinemaudio.sound.library import STARTER_MANIFEST, Library
from cinemaudio.sound.music import (
    CONFIDENT_SHIFT,
    MIN_BED_MS,
    MIN_CHANGE_GAP_MS,
    bed_problems,
    pick_bed,
    plan_beds,
)
from cinemaudio.sound.style import STYLES, StyleName
from cinemaudio.sound.timeline import Timeline
from cinemaudio.sound.tone import RulesToner, tempo_for
from cinemaudio.testing import ScriptedChatModel, tool_call

LINE_MS = 6_000
"""Every test line lasts this long, gap included, so times are easy to read."""
CALM = "We sat by the fire in the old armchair, glad and smiling, my friend in good cheer."
DANGER = "Then a sudden shout from the street, a scream of fear, and panic and terror below."
PLAIN = "We walked on along the road and said very little to each other for a while."


def script_of(*scenes: list[str]) -> Script:
    """One chapter, one paragraph per line, cut into the given scenes."""
    texts = [text for scene in scenes for text in scene]
    cast = CastSection()
    chapter = build_chapter("ch01", texts)
    segments = segment_chapter(chapter)
    script = build_script("T", chapter, segments, RulesAttributor().attribute(segments, cast), cast)
    lines = list(script.lines())
    breaks, at = [], 0
    for scene in scenes[:-1]:
        at += len(scene)
        breaks.append(SceneBreak(lines[at].id, "test"))
    return script.model_copy(update={"chapters": [regroup(script.chapters[0], breaks)]})


def timeline_for(script: Script) -> Timeline:
    n = len(list(script.lines()))
    return Timeline.build(script, [LINE_MS - 500] * n, [500] * n, 0)


def segment(script: Script, index: int, mood: Mood, change: Change, **kw: object) -> MusicSegment:
    lines = list(script.lines())
    scene = next(s for s in script.scenes() if lines[index] in s.lines)
    return MusicSegment(
        id=f"m{index}",
        scene_id=scene.id,
        line_id=lines[index].id,
        tone=mood.value,
        mood=mood,
        energy=kw.pop("energy", 2),  # type: ignore[arg-type]
        tempo=Tempo.SLOW,
        change=change,
        **kw,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------- toner


def test_toner_opens_every_scene_with_a_segment() -> None:
    script = script_of([CALM] * 8, [DANGER] * 8)
    plan = RulesToner().tone(script).plan
    plan.check_against(script)
    assert [(s.scene_id, s.change, s.mood) for s in plan.segments] == [
        ("ch01-sc01", Change.START, Mood.WARM),
        ("ch01-sc02", Change.SCENE_BREAK, Mood.TENSE),
    ]
    tense = plan.segments[1]
    assert tense.energy >= 4
    assert tense.tempo is Tempo.FAST
    assert "scream" in tense.evidence


def test_toner_marks_a_sudden_turn_as_an_attack() -> None:
    script = script_of([CALM] * 8 + [DANGER] * 8)
    plan = RulesToner().tone(script).plan
    turn = plan.segments[1]
    assert (turn.change, turn.mood, turn.energy) == (Change.ATTACK, Mood.TENSE, 5)
    assert turn.confidence >= CONFIDENT_SHIFT


def test_toner_seeds_from_the_scene_tags() -> None:
    script = script_of([PLAIN] * 4)
    chapter = script.chapters[0]
    tagged = [s.model_copy(update={"mood": ["mystery"]}) for s in chapter.scenes]
    script = script.model_copy(update={"chapters": [chapter.model_copy(update={"scenes": tagged})]})
    assert RulesToner().tone(script).plan.segments[0].mood is Mood.INTRIGUE


def test_tempo_follows_energy() -> None:
    assert [tempo_for(e) for e in (1, 2, 3, 4, 5)] == [
        Tempo.SLOW, Tempo.SLOW, Tempo.MEDIUM, Tempo.FAST, Tempo.FAST,
    ]  # fmt: skip


def test_plan_must_fit_the_script() -> None:
    script = script_of([CALM] * 3, [CALM] * 3)
    good = RulesToner().tone(script).plan
    with pytest.raises(ValueError, match="no opening music segment: ch01-sc02"):
        MusicPlan(segments=good.segments[:1]).check_against(script)
    with pytest.raises(ValueError, match="reading order"):
        MusicPlan(segments=list(reversed(good.segments))).check_against(script)
    wrong_scene = good.segments[1].model_copy(update={"scene_id": "ch01-sc01"})
    with pytest.raises(ValueError, match="isn't in scene ch01-sc01"):
        MusicPlan(segments=[good.segments[0], wrong_scene]).check_against(script)
    with pytest.raises(ValueError, match="duplicate music segment ids"):
        MusicPlan(segments=[good.segments[0], good.segments[0]])


# ------------------------------------------------------------------ matching


def test_pick_bed_uses_mood_then_the_nearest_mood(tmp_path: Path) -> None:
    script = script_of([CALM])
    romantic = segment(script, 0, Mood.ROMANTIC, Change.START)
    pick = pick_bed(Library(), romantic)
    assert pick is not None
    assert pick.entry.id == "bed_romantic"
    manifest = tmp_path / "library.toml"
    manifest.write_text(
        '[library]\nname = "Mine"\nlicense = "CC0-1.0"\n\n'
        '[[assets]]\nid = "my_warm"\nrecipe = "bed_warm"\ntype = "music_bed"\n'
        'title = "Warm"\nmoods = ["warm"]\n',
        encoding="utf-8",
    )
    nearest = pick_bed(Library([manifest]), romantic)
    assert nearest is not None
    assert nearest.entry.id == "my_warm"
    assert "nearest to romantic" in nearest.why


@pytest.mark.parametrize("mood", list(Mood))
def test_every_mood_has_a_quiet_and_a_lively_bed(mood: Mood) -> None:
    script = script_of([CALM])
    quiet = pick_bed(Library(), segment(script, 0, mood, Change.START, energy=1))
    lively = pick_bed(Library(), segment(script, 0, mood, Change.START, energy=5))
    assert quiet is not None
    assert lively is not None
    assert quiet.entry.moods[0] == lively.entry.moods[0] == mood.value
    assert quiet.entry.id != lively.entry.id
    assert (quiet.entry.energy or 0) < (lively.entry.energy or 0)


def test_pick_bed_prefers_the_closest_energy(tmp_path: Path) -> None:
    manifest = tmp_path / "library.toml"
    manifest.write_text(
        '[library]\nname = "Mine"\nlicense = "CC0-1.0"\n\n'
        '[[assets]]\nid = "my_storm"\nrecipe = "bed_tense"\ntype = "music_bed"\n'
        'title = "Storm"\nmoods = ["somber"]\nenergy = 5\n',
        encoding="utf-8",
    )
    library = Library([STARTER_MANIFEST, manifest])
    script = script_of([CALM])
    picks = [
        pick_bed(library, segment(script, 0, Mood.SOMBER, Change.START, energy=e))
        for e in (1, 2, 5)
    ]
    assert [p.entry.id for p in picks if p] == ["bed_somber_deep", "bed_somber", "my_storm"]


# -------------------------------------------------------------------- timing


def test_scene_break_changes_the_bed_at_the_scene() -> None:
    script = script_of([CALM] * 6, [DANGER] * 8)  # the break comes at 36 s
    beds = plan_beds(RulesToner().tone(script).plan, timeline_for(script), Library())
    assert [(b.pick.entry.id, b.line_id) for b in beds] == [
        ("bed_warm_lift", "ch01-l0001"),
        ("bed_tense", "ch01-l0007"),
    ]


def test_an_early_change_waits_for_the_timing_rules() -> None:
    script = script_of([CALM] * 2, [DANGER] * 10)  # the break comes at 12 s
    beds = plan_beds(RulesToner().tone(script).plan, timeline_for(script), Library())
    assert [b.pick.entry.id for b in beds] == ["bed_warm_lift", "bed_tense"]
    assert beds[1].start_ms - beds[0].start_ms >= MIN_BED_MS
    assert beds[1].line_id == "ch01-l0006"  # the first line at 25 s or later
    assert "waited" in beds[1].skipped[0]


def test_no_change_too_close_to_the_end() -> None:
    script = script_of([CALM] * 6, [DANGER] * 3)  # 18 s of danger at the end
    beds = plan_beds(RulesToner().tone(script).plan, timeline_for(script), Library())
    assert [b.pick.entry.id for b in beds] == ["bed_warm_lift"]
    assert "25 s for a new one" in beds[0].skipped[0]


def test_an_unsure_shift_never_changes_the_music() -> None:
    script = script_of([CALM] * 20)
    plan = MusicPlan(
        segments=[
            segment(script, 0, Mood.WARM, Change.START),
            segment(script, 10, Mood.TENSE, Change.SHIFT, confidence=CONFIDENT_SHIFT - 0.1),
        ]
    )
    beds = plan_beds(plan, timeline_for(script), Library())
    assert len(beds) == 1
    assert "too unsure" in beds[0].skipped[0]


def test_changes_keep_thirty_seconds_apart() -> None:
    script = script_of([CALM] * 30)
    plan = MusicPlan(
        segments=[
            segment(script, 0, Mood.WARM, Change.START),
            segment(script, 5, Mood.TENSE, Change.ATTACK),  # 30 s: allowed
            segment(script, 9, Mood.SOMBER, Change.SCENE_BREAK),  # 24 s after: waits to 60 s
            segment(script, 11, Mood.WARM, Change.REVEAL),  # 6 s after that: waits to 90 s
        ]
    )
    beds = plan_beds(plan, timeline_for(script), Library())
    starts = [b.start_ms for b in beds]
    assert [b.pick.entry.id for b in beds] == [
        "bed_warm",
        "bed_tense_low",
        "bed_somber",
        "bed_warm",
    ]
    assert starts == [0, 30_000, 60_000, 90_000]
    assert all(b - a >= MIN_CHANGE_GAP_MS for a, b in itertools.pairwise(starts[1:]))
    ends = [*starts[1:], starts[-1] + 60_000]
    spans = [(b.segment.id, b.start_ms, end + 3_000) for b, end in zip(beds, ends, strict=True)]
    assert bed_problems(spans, 1e9) == []


def test_the_same_bed_carries_on_across_a_scene_break() -> None:
    script = script_of([CALM] * 6, [CALM] * 6)
    timeline = timeline_for(script)
    cues = RulesDirector().score(script, timeline, Library(), STYLES[StyleName.BALANCED])
    beds = [c for c in cues.cue_sheet.cues if c.type is CueType.MUSIC_BED]
    assert len(beds) == 1
    assert timeline.cue_span(beds[0]).end_ms >= timeline.length_ms


def test_director_follows_the_plan_it_is_given() -> None:
    script = script_of([PLAIN] * 12)
    plan = MusicPlan(segments=[segment(script, 0, Mood.SOMBER, Change.START)])
    result = RulesDirector().score(
        script, timeline_for(script), Library(), STYLES[StyleName.BALANCED], plan
    )
    beds = [c for c in result.cue_sheet.cues if c.type is CueType.MUSIC_BED]
    assert [b.request.query for b in beds] == ["bed_somber"]  # type: ignore[union-attr]


def test_bed_problems_names_each_broken_rule() -> None:
    problems = bed_problems(
        [("a", 0, 40_000), ("b", 10_000, 50_000), ("c", 70_000, 75_000)], 200_000
    )
    assert any("b starts 10 s after a" in p for p in problems)
    assert any("c plays 5 s" in p for p in problems)
    assert bed_problems([("only", 0, 9_000)], 9_000) == []  # a short program is fine


def test_agent_cannot_crowd_the_music() -> None:
    script = script_of([CALM] * 12)
    lines = [line.id for line in script.lines()]
    model = ScriptedChatModel(
        replies=[
            tool_call(
                "place_cue",
                type="music_bed",
                line_id=lines[1],
                sound="bed_tense",
                until_scene_end=True,
            ),
            tool_call(SUBMIT_DECISION, summary="A sudden change."),
            tool_call("remove_cue", cue_id="ch01-sc01-ai01"),
            tool_call(SUBMIT_DECISION, summary="Warm throughout."),
        ]
    )
    agent = SoundDirectorAgent(lambda: model, "scripted")
    result = agent.score(script, timeline_for(script), Library(), STYLES[StyleName.BALANCED])
    errors = [step.result for step in result.trace.steps if step.error]
    assert any("the first bed needs 25 s" in e for e in errors)
    beds = [c for c in result.cue_sheet.cues if c.type is CueType.MUSIC_BED]
    assert [b.request.query for b in beds] == ["bed_warm_lift"]  # type: ignore[union-attr]


def test_bed_problems_catches_two_beds_at_once() -> None:
    problems = bed_problems([("a", 0, 120_000), ("b", 60_000, 120_000)], 200_000)
    assert any("b and a play together for 60 s" in p for p in problems)
    crossfade = bed_problems([("a", 0, 63_000), ("b", 60_000, 120_000)], 200_000)
    assert crossfade == []


def test_agent_sees_and_can_replace_a_bed_from_an_earlier_scene() -> None:
    script = script_of([CALM] * 12, [CALM] * 12)
    second = list(script.scenes())[1]
    first_line = second.lines[0].id
    model = ScriptedChatModel(
        replies=[
            tool_call(SUBMIT_DECISION, summary="Warm by the fire."),
            tool_call("remove_cue", cue_id="ch01-sc01-bed01"),
            tool_call(
                "place_cue",
                type="music_bed",
                line_id=first_line,
                sound="bed_tense",
                until_scene_end=True,
            ),
            tool_call(SUBMIT_DECISION, summary="The mood darkens."),
        ]
    )
    agent = SoundDirectorAgent(lambda: model, "scripted")
    timeline = timeline_for(script)
    result = agent.score(script, timeline, Library(), STYLES[StyleName.BALANCED])
    task = str(model.calls[1][1].content)
    assert "'from_earlier_scene': True" in task
    results = [step.result for step in result.trace.steps]
    assert any("plays from an earlier scene" in r for r in results)
    assert any("ch01-sc01-bed01 now fade out under it" in r for r in results)
    beds = sorted(
        (c for c in result.cue_sheet.cues if c.type is CueType.MUSIC_BED),
        key=lambda c: timeline.cue_span(c).start_ms,
    )
    assert [b.request.query for b in beds][1:] == ["bed_tense"]  # type: ignore[union-attr]
    assert len(beds) == 2
    old, new = (timeline.cue_span(b) for b in beds)
    assert old.end_ms - new.start_ms == pytest.approx(3_000)


def test_removing_a_placed_bed_never_brings_back_an_overlap() -> None:
    script = script_of([CALM] * 12, [CALM] * 12)
    lines = [line.id for line in list(script.scenes())[1].lines]
    model = ScriptedChatModel(
        replies=[
            tool_call(SUBMIT_DECISION, summary="Warm by the fire."),
            tool_call(
                "place_cue",
                type="music_bed",
                line_id=lines[0],
                sound="bed_tense",
                duration_ms=60_000,
            ),
            tool_call(
                "place_cue",
                type="music_bed",
                line_id=lines[6],
                sound="bed_somber",
                until_scene_end=True,
            ),
            tool_call("remove_cue", cue_id="ch01-sc02-ai01"),
            tool_call(SUBMIT_DECISION, summary="Warm, then sorrow."),
        ]
    )
    agent = SoundDirectorAgent(lambda: model, "scripted")
    timeline = timeline_for(script)
    result = agent.score(script, timeline, Library(), STYLES[StyleName.BALANCED])
    assert not [s for s in result.trace.steps if s.error]
    beds = sorted(
        (c for c in result.cue_sheet.cues if c.type is CueType.MUSIC_BED),
        key=lambda c: timeline.cue_span(c).start_ms,
    )
    assert [b.request.query for b in beds][1:] == ["bed_somber"]  # type: ignore[union-attr]
    carried, somber = (timeline.cue_span(b) for b in beds)
    assert carried.end_ms - somber.start_ms == pytest.approx(3_000)  # it fades under the new bed
