"""Timing, style presets, the rules sound director and the sound director agent."""

from collections import Counter

import pytest

from cinemaudio.agents import SUBMIT_DECISION
from cinemaudio.config import CastSection
from cinemaudio.fiction.adapt import build_script
from cinemaudio.fiction.attribution import RulesAttributor
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import SourceChapter, build_chapter
from cinemaudio.schemas import (
    Anchor,
    Cue,
    CueType,
    GenerateRequest,
    LibraryRequest,
    LineKind,
    Mood,
    Script,
)
from cinemaudio.sound.agent import SoundDirectorAgent, describe_scene
from cinemaudio.sound.director import (
    SFX_REPEAT_GAP_MS,
    RulesDirector,
    repeated_effects,
)
from cinemaudio.sound.library import Library
from cinemaudio.sound.style import STYLES, StyleName
from cinemaudio.sound.timeline import SCENE_END_RING_MS, SPOT_EFFECT_MS, Timeline
from cinemaudio.sound.tone import mood_scores
from cinemaudio.testing import ScriptedChatModel, tool_call

MS_PER_CHAR = 65
GAP_MS = 400
LEAD_IN_MS = 500


def make_script(chapter: SourceChapter, cast: CastSection) -> Script:
    segments = segment_chapter(chapter)
    return build_script("T", chapter, segments, RulesAttributor().attribute(segments, cast), cast)


def timeline_for(script: Script) -> Timeline:
    lines = list(script.lines())
    return Timeline.build(
        script, [len(line.text) * MS_PER_CHAR for line in lines], [GAP_MS] * len(lines), LEAD_IN_MS
    )


@pytest.fixture
def baker_street(scene: SourceChapter, cast: CastSection) -> Script:
    return make_script(scene, cast)


CALM = "We sat by the fire in the old armchair, glad and smiling, my friend in good cheer."
DANGER = "Then a sudden shout from the street, a scream of fear, and panic and terror below."
CALM_THEN_DANGER = [
    *[CALM] * 8,
    "There was a knock at the door, and then a second knock, louder than the first.",
    *[DANGER] * 7,
]


@pytest.fixture
def turning_scene(cast: CastSection) -> Script:
    return make_script(build_chapter("ch01", CALM_THEN_DANGER), cast)


# ------------------------------------------------------------------ timeline


def test_timeline_lays_lines_end_to_end(baker_street: Script) -> None:
    timeline = timeline_for(baker_street)
    lines = list(baker_street.lines())
    first, second = timeline.lines[lines[0].id], timeline.lines[lines[1].id]
    assert first.start_ms == LEAD_IN_MS
    assert second.start_ms == first.end_ms + GAP_MS
    scene = next(iter(baker_street.scenes()))
    assert timeline.scenes[scene.id].end_ms == timeline.length_ms
    assert [s.start_ms for s in timeline.speech()] == sorted(s.start_ms for s in timeline.speech())
    with pytest.raises(ValueError, match="one duration and one gap"):
        Timeline.build(baker_street, [1.0], [1.0], 0)


def cue(type: CueType, line_id: str, duration: int | str, offset: int = 0) -> Cue:
    return Cue.model_validate(
        {
            "id": "c1",
            "type": type,
            "anchor": Anchor(line_id=line_id, offset_ms=offset),
            "duration_ms": duration,
            "intensity": 0.5,
            "request": LibraryRequest(query="x"),
        }
    )


def test_cue_spans(baker_street: Script) -> None:
    timeline = timeline_for(baker_street)
    line = list(baker_street.lines())[3].id
    start = timeline.lines[line].start_ms
    bed = timeline.cue_span(cue(CueType.MUSIC_BED, line, "scene_end", offset=-1500))
    assert bed.start_ms == start - 1500
    assert bed.end_ms == timeline.length_ms + SCENE_END_RING_MS
    knock = timeline.cue_span(cue(CueType.SFX, line, 15_000), asset_ms=1200)
    assert knock.duration_ms == 1200  # a one-shot plays its sound, not the whole window
    amb = timeline.cue_span(cue(CueType.AMBIENCE, line, 15_000), asset_ms=1200)
    assert amb.duration_ms == 15_000  # ambience loops to fill
    with pytest.raises(ValueError, match="unknown line"):
        timeline.cue_span(cue(CueType.SFX, "nope", 100))


def test_style_presets() -> None:
    assert not STYLES[StyleName.OFF].any_sound
    subtle, cinematic = STYLES[StyleName.SUBTLE], STYLES[StyleName.CINEMATIC]
    assert not subtle.stingers
    assert cinematic.stingers
    assert subtle.sfx_budget(60_000) < cinematic.sfx_budget(60_000)
    assert STYLES[StyleName.OFF].sfx_budget(60_000) == 0
    assert subtle.sfx_budget(1_000) == 1
    assert subtle.level_db < STYLES[StyleName.BALANCED].level_db < cinematic.level_db


# ------------------------------------------------------------------ rules director


def score(script: Script, style: StyleName) -> list[Cue]:
    result = RulesDirector().score(script, timeline_for(script), Library(), STYLES[style])
    return result.cue_sheet.cues


def test_rules_score_baker_street(baker_street: Script) -> None:
    timeline = timeline_for(baker_street)
    result = RulesDirector().score(baker_street, timeline, Library(), STYLES[StyleName.BALANCED])
    sounds = {c.id: (c.type, c.request.query) for c in result.cue_sheet.cues}  # type: ignore[union-attr]
    assert sounds == {
        "ch01-sc01-bed01": (CueType.MUSIC_BED, "bed_warm"),
        "ch01-sc01-bed02": (CueType.MUSIC_BED, "bed_intrigue"),
        "ch01-sc01-amb01": (CueType.AMBIENCE, "amb_fireplace"),
        "ch01-sc01-sfx01": (CueType.SFX, "sfx_paper_rustle"),
        "end-sting": (CueType.STINGER, "sting_transition"),
    }
    result.cue_sheet.check_anchors(baker_street)
    # Every placement is explained in the trace, with the words that justified it.
    reasons = {step.result: step.reason for step in result.trace.steps}
    assert "armchair" in reasons["ch01-sc01-amb01"]
    assert '"sheet of"' in reasons["ch01-sc01-sfx01"]
    # The first bed and the fire start before the first word and run to the end.
    first_bed = result.cue_sheet.cues[0]
    assert first_bed.anchor.offset_ms < 0
    assert first_bed.duration_ms != "scene_end"
    assert result.cue_sheet.cues[1].duration_ms == "scene_end"


def test_styles_change_how_much_is_placed(baker_street: Script) -> None:
    assert score(baker_street, StyleName.OFF) == []
    subtle = Counter(c.type for c in score(baker_street, StyleName.SUBTLE))
    assert subtle[CueType.STINGER] == 0
    assert subtle[CueType.MUSIC_BED] == 2


def test_turn_to_danger_gets_a_stinger_and_spot_effects(turning_scene: Script) -> None:
    cues = score(turning_scene, StyleName.CINEMATIC)
    beds = [c for c in cues if c.type is CueType.MUSIC_BED]
    assert [c.mood for c in beds] == [["warm"], ["tense"]]
    assert beds[1].intensity > beds[0].intensity
    stings = [c.request.query for c in cues if c.type is CueType.STINGER]  # type: ignore[union-attr]
    assert stings == ["sting_suspense", "sting_transition"]
    sfx = [c.request.query for c in cues if c.type is CueType.SFX]  # type: ignore[union-attr]
    assert "sfx_crowd_shout" in sfx
    assert sfx.count("sfx_door_knock") == 1  # the second knock is too soon after the first
    assert sfx.count("sfx_crowd_shout") == 1  # seven shouting lines, one shout effect
    ambience = [c.request.query for c in cues if c.type is CueType.AMBIENCE]  # type: ignore[union-attr]
    assert ambience[0] == "amb_fireplace"

    subtle_sfx = [c for c in score(turning_scene, StyleName.SUBTLE) if c.type is CueType.SFX]
    assert len(subtle_sfx) <= len(sfx)


def test_the_same_effect_never_repeats_quickly(baker_street: Script) -> None:
    timeline = timeline_for(baker_street)
    first = next(baker_street.lines()).id

    def knock(cue_id: str, at_ms: int, request: LibraryRequest | GenerateRequest) -> Cue:
        return Cue(
            id=cue_id,
            type=CueType.SFX,
            anchor=Anchor(line_id=first, offset_ms=at_ms),
            duration_ms=2000,
            intensity=0.7,
            request=request,
        )

    library = LibraryRequest(query="sfx_door_knock")
    soon, later = SFX_REPEAT_GAP_MS - 1000, SFX_REPEAT_GAP_MS + 1000
    assert repeated_effects([knock("a", 0, library), knock("b", soon, library)], timeline) == [
        f"b repeats sfx_door_knock {soon // 1000} s after a "
        f"(keep the same effect {SFX_REPEAT_GAP_MS // 1000} s apart)"
    ]
    assert repeated_effects([knock("a", 0, library), knock("b", later, library)], timeline) == []
    same = GenerateRequest(prompt="a knock")  # one prompt is one cached sound: a repeat
    assert len(repeated_effects([knock("a", 0, same), knock("b", soon, same)], timeline)) == 1
    other = GenerateRequest(prompt="a softer knock")
    assert repeated_effects([knock("a", 0, same), knock("b", soon, other)], timeline) == []


def test_agent_cannot_repeat_an_effect(baker_street: Script) -> None:
    lines = [line.id for line in baker_street.lines()]
    model = ScriptedChatModel(
        replies=[
            tool_call("place_cue", type="sfx", line_id=lines[1], sound="sfx_door_knock"),
            tool_call("place_cue", type="sfx", line_id=lines[2], sound="sfx_door_knock"),
            tool_call(SUBMIT_DECISION, summary="Two knocks."),
            tool_call("remove_cue", cue_id="ch01-sc01-ai02"),
            tool_call(SUBMIT_DECISION, summary="One knock."),
        ]
    )
    result = agent(model).score(
        baker_street, timeline_for(baker_street), Library(), STYLES[StyleName.CINEMATIC]
    )
    errors = [step.result for step in result.trace.steps if step.error]
    assert any("ai02 repeats sfx_door_knock" in e for e in errors)
    knocks = [
        c.id for c in result.cue_sheet.cues if c.request == LibraryRequest(query="sfx_door_knock")
    ]
    assert knocks == ["ch01-sc01-ai01"]


def test_spot_effects_are_short_and_never_repeat_across_scenes(baker_street: Script) -> None:
    one = next(iter(baker_street.chapters[0].scenes))
    knock = one.lines[0].model_copy(
        update={"kind": LineKind.NARRATION, "text": "There was a sharp knock at the door."}
    )
    scenes = [
        one.model_copy(
            update={"id": f"ch01-sc0{n}", "lines": [knock.model_copy(update={"id": f"ch01-l{n}"})]}
        )
        for n in (1, 2)
    ]
    chapter = baker_street.chapters[0].model_copy(update={"scenes": scenes})
    script = baker_street.model_copy(update={"chapters": [chapter]})
    cues = RulesDirector().score(
        script, timeline_for(script), Library(), STYLES[StyleName.CINEMATIC]
    )
    knocks = [c for c in cues.cue_sheet.cues if c.type is CueType.SFX]
    assert [c.anchor.line_id for c in knocks] == ["ch01-l1"]  # the next scene starts too soon
    assert all(c.duration_ms == SPOT_EFFECT_MS for c in knocks)


def test_agent_keeps_one_shots_short_and_generated_sounds_few(baker_street: Script) -> None:
    lines = [line.id for line in baker_street.lines()]
    whistle = {"type": "sfx", "line_id": lines[1], "prompt": "a police whistle"}
    model = ScriptedChatModel(
        replies=[
            tool_call("place_cue", **whistle, duration_ms=30_000),
            tool_call("place_cue", **whistle, until_scene_end=True),
            *[
                tool_call("place_cue", type="sfx", line_id=lines[n], prompt=f"bird {n}")
                for n in range(4)
            ],
            tool_call(SUBMIT_DECISION, summary="Birds."),
            tool_call("remove_cue", cue_id="ch01-sc01-ai04"),
            tool_call(SUBMIT_DECISION, summary="Three birds."),
        ]
    )
    result = agent(model, sfx=True).score(
        baker_street, timeline_for(baker_street), Library(), STYLES[StyleName.CINEMATIC]
    )
    errors = [step.result for step in result.trace.steps if step.error]
    assert sum("keep it to 10 s or less" in e for e in errors) == 2
    assert any("4 generated sounds is more than 3 per scene" in e for e in errors)
    made = [c for c in result.cue_sheet.cues if isinstance(c.request, GenerateRequest)]
    assert len(made) == 3
    assert all(c.duration_ms == SPOT_EFFECT_MS for c in made)


def test_mood_words() -> None:
    found = mood_scores("A strange, curious note. Then a scream!")
    assert found[Mood.INTRIGUE] == ["strange", "curious", "note"]
    assert found[Mood.TENSE] == ["scream"]
    assert found[Mood.SOMBER] == []


# ------------------------------------------------------------------ agent


def agent(model: ScriptedChatModel, **generators: bool) -> SoundDirectorAgent:
    return SoundDirectorAgent(lambda: model, "scripted", generators=generators)


def test_agent_edits_the_rules_draft(baker_street: Script) -> None:
    lines = [line.id for line in baker_street.lines()]
    model = ScriptedChatModel(
        replies=[
            tool_call("get_scene_timing", "Check timing first."),
            tool_call("search_library", type="sfx", keywords="clock"),
            tool_call("remove_cue", "The rustle is too busy.", cue_id="ch01-sc01-sfx01"),
            tool_call(
                "place_cue",
                "A clock in the quiet room.",
                type="sfx",
                line_id=lines[2],
                sound="sfx_clock_chime",
                intensity=0.5,
            ),
            tool_call("list_cues"),
            tool_call(SUBMIT_DECISION, summary="Fire and a warm bed; a clock for stillness."),
        ]
    )
    timeline = timeline_for(baker_street)
    result = agent(model).score(baker_street, timeline, Library(), STYLES[StyleName.BALANCED])
    ids = [c.id for c in result.cue_sheet.cues]
    assert "ch01-sc01-sfx01" not in ids
    clock = next(c for c in result.cue_sheet.cues if c.id == "ch01-sc01-ai01")
    assert (clock.anchor.line_id, clock.request) == (
        lines[2],
        LibraryRequest(query="sfx_clock_chime"),
    )
    assert "end-sting" in ids  # drafted cues it didn't touch stay
    tools = [step.tool for step in result.trace.steps]
    assert tools[:3] == ["get_scene_timing", "search_library", "remove_cue"]
    assert result.trace.steps[2].reason == "The rustle is too busy."
    result.cue_sheet.check_anchors(baker_street)


def test_agent_tool_errors_come_back_to_the_model(baker_street: Script) -> None:
    line = next(baker_street.lines())
    model = ScriptedChatModel(
        replies=[
            tool_call("place_cue", type="sfx", line_id="nope", sound="sfx_door_knock"),
            tool_call("place_cue", type="sfx", line_id=line.id, sound="bed_warm"),
            tool_call("place_cue", type="sfx", line_id=line.id, prompt="a whistle"),
            tool_call("place_cue", type="sfx", line_id=line.id, sound="sfx_door_knock",
                      at_text="xylophone"),
            tool_call("place_cue", type="music_bed", line_id=line.id, sound="bed_warm"),
            tool_call("remove_cue", cue_id="nope"),
            tool_call("place_cue", type="sfx", line_id=line.id, prompt="a police whistle",
                      at_text=line.text.split()[-1]),
            tool_call(SUBMIT_DECISION, summary="Added a whistle."),
        ]
    )  # fmt: skip
    timeline = timeline_for(baker_street)
    result = agent(model).score(baker_street, timeline, Library(), STYLES[StyleName.BALANCED])
    errors = [step.result for step in result.trace.steps if step.error]
    expected = [
        "isn't a line in this scene",
        "is a music_bed, not a sfx",
        "no generator is configured",
        "'xylophone' isn't in",
        "give `duration_ms` or set `until_scene_end`",
        "no cue nope",
        "no generator is configured",
    ]
    assert len(errors) == len(expected)
    for error, words in zip(errors, expected, strict=True):
        assert words in error
    assert not any(c.id.startswith("ch01-sc01-ai") for c in result.cue_sheet.cues)


def test_agent_that_gives_up_leaves_the_rules_draft(baker_street: Script) -> None:
    model = ScriptedChatModel(replies=[tool_call("list_cues") for _ in range(3)])
    timeline = timeline_for(baker_street)
    style = STYLES[StyleName.BALANCED]
    slow = SoundDirectorAgent(lambda: model, "scripted", max_steps=3)
    result = slow.score(baker_street, timeline, Library(), style)
    rules = RulesDirector().score(baker_street, timeline, Library(), style)
    assert result.cue_sheet.cues == rules.cue_sheet.cues
    assert len(result.notes) == 1
    assert "used the rules draft" in result.notes[0]
    assert "made no decision within 3 steps" in result.notes[0]
    first = result.trace.steps[0]
    assert (first.tool, first.error) == ("rule:fallback", True)
    assert {s.tool for s in result.trace.steps[1:]} <= {"rule:music_bed", "rule:ambience",
                                                         "rule:sfx", "rule:stinger"}  # fmt: skip


def test_agent_can_ask_for_a_generated_sound(baker_street: Script) -> None:
    line = next(baker_street.lines())
    model = ScriptedChatModel(
        replies=[
            tool_call("place_cue", type="sfx", line_id=line.id, prompt="a police whistle"),
            tool_call(SUBMIT_DECISION, summary="Added a whistle."),
        ]
    )
    timeline = timeline_for(baker_street)
    result = agent(model, sfx=True).score(
        baker_street, timeline, Library(), STYLES[StyleName.BALANCED]
    )
    whistle = next(c for c in result.cue_sheet.cues if c.id == "ch01-sc01-ai01")
    assert whistle.request == GenerateRequest(prompt="a police whistle")
    assert agent(model, sfx=True).fingerprint().endswith("/sfx")


def test_agent_respects_the_style(baker_street: Script) -> None:
    line = next(baker_street.lines())
    knocks = [
        tool_call("place_cue", type="sfx", line_id=line.id, sound="sfx_door_knock")
        for _ in range(8)
    ]
    model = ScriptedChatModel(
        replies=[
            tool_call("place_cue", type="stinger", line_id=line.id, sound="sting_reveal"),
            *knocks,
            tool_call(SUBMIT_DECISION, summary="Knocks."),
            tool_call("list_cues"),
            *[tool_call("remove_cue", cue_id=f"ch01-sc01-ai{n:02d}") for n in range(1, 8)],
            tool_call(SUBMIT_DECISION, summary="One knock."),
        ]
    )
    timeline = timeline_for(baker_street)
    result = SoundDirectorAgent(lambda: model, "scripted", max_steps=20).score(
        baker_street, timeline, Library(), STYLES[StyleName.SUBTLE]
    )
    errors = [step.result for step in result.trace.steps if step.error]
    assert any("subtle style allows no stinger cues" in e for e in errors)
    assert any("more than the subtle style allows" in e for e in errors)
    sfx = [c for c in result.cue_sheet.cues if c.type is CueType.SFX]
    assert len(sfx) == 2  # the rules' paper rustle and one knock


def test_agent_with_sound_off_does_nothing(baker_street: Script) -> None:
    model = ScriptedChatModel(replies=[])
    timeline = timeline_for(baker_street)
    result = agent(model).score(baker_street, timeline, Library(), STYLES[StyleName.OFF])
    assert result.cue_sheet.cues == []


def test_scene_description_lists_lines_and_draft(baker_street: Script) -> None:
    timeline = timeline_for(baker_street)
    scene = next(iter(baker_street.scenes()))
    draft = score(baker_street, StyleName.BALANCED)
    text = describe_scene(scene, timeline, draft, STYLES[StyleName.BALANCED])
    assert "Style: balanced" in text
    assert f"[{scene.lines[0].id}]     0.0s" in text  # seconds from the scene's start
    assert "ch01-sc01-amb01" in text
    assert "sfx_door_knock (sfx)" not in text  # the library is in the instructions
    assert "- sfx_door_knock (sfx)" in agent(ScriptedChatModel(replies=[])).instructions(Library())
