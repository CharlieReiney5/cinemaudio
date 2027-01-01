"""The sound director agent scene by scene: its per-scene cache and the rules fallback."""

import random
from pathlib import Path

import pytest

from cinemaudio.agents import SUBMIT_DECISION
from cinemaudio.cache import ContentCache
from cinemaudio.config import CastSection
from cinemaudio.fiction.adapt import build_script
from cinemaudio.fiction.attribution import RulesAttributor
from cinemaudio.fiction.scenes import SceneBreak, regroup
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import build_chapter
from cinemaudio.schemas import Anchor, Cue, CueType, LibraryRequest, Script
from cinemaudio.sound.agent import SCENE_CACHE, SoundDirectorAgent
from cinemaudio.sound.director import (
    RulesDirector,
    cross_scene_problems,
    fade_out_under,
    problems_after,
)
from cinemaudio.sound.fallback import fit_rules_scene
from cinemaudio.sound.library import Library
from cinemaudio.sound.style import STYLES, StyleName
from cinemaudio.sound.timeline import Timeline
from cinemaudio.testing import ScriptedChatModel, tool_call

LINE_MS = 6_000
CALM = "We sat by the fire in the old armchair, glad and smiling, my friend in good cheer."
DANGER = "Then a sudden shout from the street, a scream of fear, and panic and terror below."
KNOCK = "There was a knock at the door, and then a second knock, louder than the first."
BALANCED = STYLES[StyleName.BALANCED]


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


def timeline_for(script: Script, longer: dict[int, int] | None = None) -> Timeline:
    """Every line lasts LINE_MS with its gap; ``longer`` adds ms to the lines it names."""
    n = len(list(script.lines()))
    durations = [LINE_MS - 500 + (longer or {}).get(i, 0) for i in range(n)]
    return Timeline.build(script, durations, [500] * n, 0)


def keep_draft(scenes: int) -> list:  # type: ignore[type-arg]
    """Model replies that accept the draft, one per scene."""
    return [tool_call(SUBMIT_DECISION, summary="The draft works.") for _ in range(scenes)]


def no_model() -> ScriptedChatModel:
    raise AssertionError("the model was built, but every scene should come from the cache")


def by_id(cues: list[Cue]) -> dict[str, Cue]:
    return {c.id: c for c in cues}


# ------------------------------------------------------------------ fallback


def test_every_scene_falling_back_gives_the_rules_score() -> None:
    script = script_of([CALM] * 12, [DANGER] * 12, [CALM] * 12)
    timeline = timeline_for(script)
    model = ScriptedChatModel(replies=[tool_call("list_cues") for _ in range(6)])
    agent = SoundDirectorAgent(lambda: model, "scripted", max_steps=2)
    result = agent.score(script, timeline, Library(), BALANCED)
    rules = RulesDirector().score(script, timeline, Library(), BALANCED)
    assert by_id(result.cue_sheet.cues) == by_id(rules.cue_sheet.cues)
    assert len(result.notes) == 3
    assert all("used the rules draft" in note for note in result.notes)


def test_a_failed_scene_fits_what_the_agent_decided_before_it() -> None:
    script = script_of([CALM] * 12, [KNOCK, *[DANGER] * 11])
    first, second = list(script.scenes())
    timeline = timeline_for(script)
    model = ScriptedChatModel(
        replies=[
            tool_call(  # 54 s in, so too close to the next scene's change; plays 40 s
                "place_cue",
                type="music_bed",
                line_id=first.lines[9].id,
                sound="bed_somber",
                duration_ms=40_000,
            ),
            tool_call("place_cue", type="sfx", line_id=first.lines[11].id, sound="sfx_door_knock"),
            tool_call(SUBMIT_DECISION, summary="Sorrow, then a knock."),
            *[tool_call("list_cues") for _ in range(3)],  # scene 2 gives up
        ]
    )
    agent = SoundDirectorAgent(lambda: model, "scripted", max_steps=3)
    result = agent.score(script, timeline, Library(), BALANCED)
    cues = result.cue_sheet.cues
    assert cross_scene_problems(cues, timeline) == []
    ids = {c.id for c in cues}
    assert "ch01-sc02-bed01" not in ids  # the tense bed came too soon after the somber one
    assert "ch01-sc02-sting01" not in ids  # and its stinger went with it
    assert "ch01-sc02-sfx01" not in ids  # the knock repeated the agent's knock
    assert "ch01-sc02-sfx02" in ids  # the crowd shout didn't
    somber = next(c for c in cues if c.id == "ch01-sc01-ai01")
    assert timeline.cue_span(somber).end_ms >= timeline.scenes[second.id].end_ms
    changes = [s.result for s in result.trace.steps if s.tool == "rule:fit"]
    assert any(c.startswith("dropped ch01-sc02-bed01") for c in changes)
    assert "ch01-sc01-ai01 plays on in place of ch01-sc02-bed01" in changes
    assert any(c.startswith("dropped ch01-sc02-sfx01") and "repeats" in c for c in changes)
    assert result.notes == [
        "ch01-sc02: used the rules draft (sound_director made no decision within 3 steps)"
    ]


def test_fit_fades_music_still_playing_under_a_new_bed() -> None:
    script = script_of([CALM] * 12, [DANGER] * 12)
    timeline = timeline_for(script)
    rules = RulesDirector().score(script, timeline, Library(), BALANCED).cue_sheet.cues
    second = [c for c in rules if c.id.startswith("ch01-sc02")]
    long_bed = Cue(
        id="ch01-sc01-ai01",
        type=CueType.MUSIC_BED,
        anchor=Anchor(line_id=next(script.lines()).id, offset_ms=0),
        duration_ms=600_000,
        intensity=0.8,
        request=LibraryRequest(query="bed_warm"),
    )
    fit = fit_rules_scene(second, [long_bed], timeline)
    faded = next(c for c in fit.cues if c.id == long_bed.id)
    bed = next(c for c in fit.cues if c.id == "ch01-sc02-bed01")
    assert timeline.cue_span(faded).end_ms - timeline.cue_span(bed).start_ms == pytest.approx(3_000)
    assert fit.changes == ["ch01-sc01-ai01 now fade out under ch01-sc02-bed01"]
    assert cross_scene_problems([*fit.cues], timeline) == []


def test_provider_errors_stop_the_run_and_keep_the_scenes_paid_for(tmp_path: Path) -> None:
    script = script_of([CALM] * 12, [DANGER] * 12)
    timeline = timeline_for(script)
    cache = ContentCache(tmp_path)
    broken = ScriptedChatModel(replies=keep_draft(1))  # runs out on scene 2: not an AgentError
    with pytest.raises(AssertionError):
        SoundDirectorAgent(lambda: broken, "scripted", cache=cache).score(
            script, timeline, Library(), BALANCED
        )
    model = ScriptedChatModel(replies=keep_draft(1))
    SoundDirectorAgent(lambda: model, "scripted", cache=cache).score(
        script, timeline, Library(), BALANCED
    )
    assert len(model.calls) == 1  # only the second scene was asked for


# ------------------------------------------------------------------ cache


def test_a_resumed_run_pays_for_nothing_already_decided(tmp_path: Path) -> None:
    script = script_of([CALM] * 12, [DANGER] * 12)
    timeline = timeline_for(script)
    cache = ContentCache(tmp_path)
    model = ScriptedChatModel(
        replies=[
            tool_call("remove_cue", cue_id="ch01-sc01-amb01"),
            tool_call(SUBMIT_DECISION, summary="Music only."),
            tool_call("list_cues"),  # scene 2 gives up: its fallback is cached too
            tool_call("list_cues"),
        ]
    )
    first = SoundDirectorAgent(lambda: model, "scripted", cache=cache, max_steps=2).score(
        script, timeline, Library(), BALANCED
    )
    assert len(list((tmp_path / SCENE_CACHE).iterdir())) == 2
    again = SoundDirectorAgent(no_model, "scripted", cache=cache, max_steps=2).score(
        script, timeline, Library(), BALANCED
    )
    assert again.cue_sheet == first.cue_sheet
    assert again.notes == first.notes
    assert [s.tool for s in again.trace.steps] == [s.tool for s in first.trace.steps]


def test_a_re_recorded_line_re_decides_only_the_scenes_it_reaches(tmp_path: Path) -> None:
    script = script_of([CALM] * 12, [DANGER] * 12, [CALM] * 12)
    cache = ContentCache(tmp_path)

    def run(timeline: Timeline, replies: int) -> ScriptedChatModel:
        model = ScriptedChatModel(replies=keep_draft(replies))
        SoundDirectorAgent(lambda: model, "scripted", cache=cache).score(
            script, timeline, Library(), BALANCED
        )
        return model

    assert len(run(timeline_for(script), 3).calls) == 3
    longer = run(timeline_for(script, longer={2: 4_000}), 2)  # a line in scene 1 got longer
    asked = [str(call[-1].content).splitlines()[0] for call in longer.calls]
    assert [a.split()[1] for a in asked] == ["ch01-sc01", "ch01-sc02"]  # not ch01-sc03


def test_a_different_model_or_style_is_a_new_decision(tmp_path: Path) -> None:
    script = script_of([CALM] * 12)
    timeline = timeline_for(script)
    cache = ContentCache(tmp_path)
    for model_id, style in [("a", BALANCED), ("b", BALANCED), ("a", STYLES[StyleName.SUBTLE])]:
        model = ScriptedChatModel(replies=keep_draft(1))
        SoundDirectorAgent(lambda m=model: m, model_id, cache=cache).score(  # type: ignore[misc]
            script, timeline, Library(), style
        )
        assert len(model.calls) == 1
    assert len(list((tmp_path / SCENE_CACHE).iterdir())) == 3


def test_fit_never_breaks_the_cross_scene_rules() -> None:
    """Whatever valid music an earlier scene left playing, the fitted draft adds no problem."""
    rng = random.Random(7)
    script = script_of([CALM] * 10, [KNOCK, *[DANGER] * 9], [CALM] * 10)
    timeline = timeline_for(script)
    scenes = list(script.scenes())
    rules = RulesDirector().score(script, timeline, Library(), BALANCED).cue_sheet.cues
    first = [c for c in rules if c.id.startswith("ch01-sc01")]
    tried = 0
    while tried < 40:
        earlier = {c.id: c for c in first}
        bed = Cue(
            id="ch01-sc01-ai01",
            type=CueType.MUSIC_BED,
            anchor=Anchor(line_id=rng.choice(scenes[0].lines).id, offset_ms=0),
            duration_ms=rng.randrange(25_000, 200_000, 1_000),
            intensity=0.8,
            request=LibraryRequest(query="bed_somber"),
        )
        earlier[bed.id] = bed
        fade_out_under(bed, earlier, timeline)
        knock = Cue(
            id="ch01-sc01-ai02",
            type=CueType.SFX,
            anchor=Anchor(line_id=rng.choice(scenes[0].lines).id, offset_ms=0),
            duration_ms=8_000,
            intensity=0.7,
            request=LibraryRequest(query="sfx_door_knock"),
        )
        earlier[knock.id] = knock
        if cross_scene_problems(list(earlier.values()), timeline):
            continue  # the agent couldn't have submitted this
        tried += 1
        decided = dict(earlier)
        for scene in scenes[1:]:
            own = [c for c in rules if timeline.line_scene[c.anchor.line_id] == scene.id]
            fit = fit_rules_scene(own, list(decided.values()), timeline)
            decided |= {c.id: c for c in fit.cues}
            assert cross_scene_problems(list(decided.values()), timeline) == []


# ------------------------------------------------------------------ scene bounds


@pytest.mark.parametrize("style", list(StyleName))
def test_the_rules_score_keeps_every_cross_scene_rule(style: StyleName) -> None:
    script = script_of([CALM] * 12, [KNOCK, *[DANGER] * 11], [CALM] * 12)
    timeline = timeline_for(script)
    cues = RulesDirector().score(script, timeline, Library(), STYLES[style]).cue_sheet.cues
    assert cross_scene_problems(cues, timeline) == []


def test_agent_cues_stay_in_their_scene() -> None:
    script = script_of([CALM] * 12, [DANGER] * 12)
    first = next(script.scenes())
    model = ScriptedChatModel(
        replies=[
            tool_call(  # 70 s on from the last line: well into the next scene
                "place_cue",
                type="sfx",
                line_id=first.lines[-1].id,
                sound="sfx_door_knock",
                offset_ms=70_000,
            ),
            tool_call(  # 3 minutes of street from line 6 runs past the scene's end
                "place_cue",
                type="ambience",
                line_id=first.lines[6].id,
                sound="amb_street",
                duration_ms=180_000,
            ),
            tool_call(
                "place_cue",
                type="ambience",
                line_id=first.lines[6].id,
                sound="amb_street",
                until_scene_end=True,
            ),
            tool_call(SUBMIT_DECISION, summary="Street noise."),
            *keep_draft(1),
        ]
    )
    timeline = timeline_for(script)
    result = SoundDirectorAgent(lambda: model, "scripted").score(
        script, timeline, Library(), BALANCED
    )
    errors = [s.result for s in result.trace.steps if s.error]
    assert len(errors) == 2
    assert "outside the scene" in errors[0]
    assert "ambience ends with its scene" in errors[1]
    street = next(c for c in result.cue_sheet.cues if c.id == "ch01-sc01-ai01")
    assert street.duration_ms == "scene_end"
    assert cross_scene_problems(result.cue_sheet.cues, timeline) == []


def test_the_shared_check_catches_cues_outside_their_scene() -> None:
    script = script_of([CALM] * 12, [DANGER] * 12)
    first = next(script.scenes())
    timeline = timeline_for(script)

    def amb(line: int, offset: int = 0, duration: int | str = "scene_end") -> Cue:
        return Cue.model_validate(
            {
                "id": f"amb{line}",
                "type": CueType.AMBIENCE,
                "anchor": {"line_id": first.lines[line].id, "offset_ms": offset},
                "duration_ms": duration,
                "intensity": 0.6,
                "request": LibraryRequest(query="amb_street"),
            }
        )

    assert cross_scene_problems([amb(6)], timeline) == []
    long = amb(6, duration=180_000)
    late = amb(11, offset=60_000)
    problems = cross_scene_problems([long, late], timeline)
    assert any(p.startswith("amb6 ambience runs") for p in problems)
    assert any(p.startswith("amb11 starts") and "outside it" in p for p in problems)


def test_merged_traces_never_repeat_a_step_number() -> None:
    from cinemaudio.agents.trace import DecisionTrace, TraceStep

    def trace(*steps: int) -> DecisionTrace:
        return DecisionTrace(
            agent="a", steps=[TraceStep(step=n, tool="t", args={}, result="") for n in steps]
        )

    merged = DecisionTrace.merged("a", [trace(1, 1, 3), trace(1, 2)])  # a gap, then two calls
    assert [s.step for s in merged.steps] == [1, 1, 3, 4, 5]


def test_retrying_fallbacks_asks_again_only_for_scenes_that_fell_back(tmp_path: Path) -> None:
    script = script_of([CALM] * 12, [DANGER] * 12)
    timeline = timeline_for(script)
    cache = ContentCache(tmp_path)
    gives_up = ScriptedChatModel(replies=[*keep_draft(1), tool_call("list_cues")])
    first = SoundDirectorAgent(lambda: gives_up, "scripted", cache=cache, max_steps=1).score(
        script, timeline, Library(), BALANCED
    )
    assert [n.split(":")[0] for n in first.notes] == ["ch01-sc02"]
    again = SoundDirectorAgent(no_model, "scripted", cache=cache, max_steps=1).score(
        script, timeline, Library(), BALANCED
    )
    assert again.notes == first.notes  # without a retry the fallback stays cached
    model = ScriptedChatModel(replies=keep_draft(1))
    retried = SoundDirectorAgent(lambda: model, "scripted", cache=cache, max_steps=1).score(
        script, timeline, Library(), BALANCED, retry_fallbacks=True
    )
    assert retried.notes == []
    assert len(model.calls) == 1  # scene 1's decision was reused
    assert str(model.calls[0][-1].content).startswith("Scene ch01-sc02")


# ------------------------------------------------------------------ nearby window


def test_checking_only_nearby_cues_gives_the_same_verdict() -> None:
    """problems_after agrees with a check of the whole book, for any valid book so far."""
    rng = random.Random(11)
    script = script_of(*([CALM] * 6 for _ in range(12)))
    timeline = timeline_for(script)
    lines = list(script.lines())
    sounds = ["sfx_door_knock", "sfx_clock_chime", "sfx_paper_rustle"]

    def random_cue(n: int, after: int) -> Cue:
        kind = rng.choice([CueType.MUSIC_BED, CueType.SFX, CueType.SFX, CueType.AMBIENCE])
        length: int | str = 8_000
        if kind is not CueType.SFX:
            length = rng.choice([rng.randrange(10_000, 120_000), 0]) or "scene_end"
        return Cue.model_validate(
            {
                "id": f"c{n}",
                "type": kind,
                "anchor": {
                    "line_id": rng.choice(lines[after : after + 12]).id,
                    "offset_ms": rng.randrange(-6_000, 3_000),
                },
                "duration_ms": length,
                "intensity": 0.7,
                "request": {"kind": "library", "query": rng.choice(sounds)},
            }
        )

    agreed = problems_seen = 0
    for trial in range(300):
        earlier: list[Cue] = []
        at = 0
        for n in range(rng.randrange(0, 25)):  # a valid book so far, cue by cue
            cue = random_cue(n, at)
            if not cross_scene_problems([*earlier, cue], timeline):
                earlier.append(cue)
            at = min(at + rng.randrange(0, 3), len(lines) - 12)
        new = [random_cue(100 + n, at) for n in range(rng.randrange(1, 4))]
        if earlier and rng.random() < 0.3:  # sometimes a scene changes an earlier cue
            old = rng.choice(earlier)
            new.append(old.model_copy(update={"duration_ms": rng.randrange(10_000, 90_000)}))
        replaced = {c.id for c in new}
        whole = cross_scene_problems(
            [*(c for c in earlier if c.id not in replaced), *new], timeline
        )
        windowed = problems_after(new, earlier, timeline)
        assert bool(windowed) == bool(whole), (trial, whole, windowed)
        agreed += 1
        problems_seen += bool(whole)
    assert agreed == 300
    assert 30 < problems_seen < 270  # both verdicts came up plenty of times


def test_a_long_book_checks_each_scene_against_a_few_cues(monkeypatch: pytest.MonkeyPatch) -> None:
    import cinemaudio.sound.director as director

    script = script_of(*([[CALM] * 10, [KNOCK, *[DANGER] * 9]] * 40))  # 80 scenes
    timeline = timeline_for(script)
    sizes: list[int] = []
    real = director.cross_scene_problems

    def counting(cues: list[Cue], timeline: Timeline) -> list[str]:
        sizes.append(len(cues))
        return real(cues, timeline)

    monkeypatch.setattr(director, "cross_scene_problems", counting)
    model = ScriptedChatModel(replies=[tool_call("list_cues") for _ in range(80)])
    result = SoundDirectorAgent(lambda: model, "scripted", max_steps=1).score(
        script, timeline, Library(), BALANCED
    )
    rules = RulesDirector().score(script, timeline, Library(), BALANCED).cue_sheet.cues
    assert by_id(result.cue_sheet.cues) == by_id(rules)
    assert len(rules) > 250
    assert max(sizes) < 25  # the window, not the whole book, however long it gets
    assert real(result.cue_sheet.cues, timeline) == []
