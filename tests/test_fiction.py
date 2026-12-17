from typing import Literal

import pytest

from cinemaudio.config import CastSection, CharacterConfig
from cinemaudio.fiction.adapt import build_script, needs_review, verbatim_problems
from cinemaudio.fiction.attribution import UNKNOWN, AttributionResult, RulesAttributor
from cinemaudio.fiction.segment import SegmentKind, segment_chapter, words
from cinemaudio.ingest import SourceChapter, build_chapter

# Who speaks each quote of the demo scene, in order (checked by hand against the text).
SCENE_SPEAKERS = [
    "holmes", "holmes", "watson", "holmes", "watson", "holmes", "watson", "watson",
    "holmes", "holmes", "watson", "watson", "holmes", "holmes", "watson", "holmes",
    "watson", "holmes", "watson", "holmes", "holmes", "holmes",
]  # fmt: skip


def chapter(*paragraphs: str) -> SourceChapter:
    return build_chapter("ch01", list(paragraphs))


def test_segments_are_exact_slices_without_quote_marks() -> None:
    ch = chapter("\u201cWedlock suits you,\u201d he remarked. \u201cI think so.\u201d", "Plain.")
    segments = segment_chapter(ch)
    assert [(s.kind, s.text) for s in segments] == [
        (SegmentKind.QUOTE, "Wedlock suits you,"),
        (SegmentKind.NARRATION, "he remarked."),
        (SegmentKind.QUOTE, "I think so."),
        (SegmentKind.NARRATION, "Plain."),
    ]
    assert all(ch.text[s.start : s.end] == s.text for s in segments)
    assert [s.paragraph for s in segments] == [0, 0, 0, 1]


def test_straight_quotes_and_quotes_across_paragraphs() -> None:
    ch = chapter('"First part of a long speech', '"and the rest of it," said he.')
    segments = segment_chapter(ch)
    assert [(s.kind, s.text, s.continues) for s in segments] == [
        (SegmentKind.QUOTE, "First part of a long speech", False),
        (SegmentKind.QUOTE, "and the rest of it,", True),
        (SegmentKind.NARRATION, "said he.", False),
    ]


def test_punctuation_only_pieces_are_dropped() -> None:
    segments = segment_chapter(chapter("\u201cYes.\u201d \u2014"))
    assert [s.text for s in segments] == ["Yes."]


def test_words_keep_contractions() -> None:
    assert words("I don\u2019t KNOW, it's") == ["i", "don\u2019t", "know", "it's"]


def test_rules_attribute_the_whole_scene(scene: SourceChapter, cast: CastSection) -> None:
    segments = segment_chapter(scene)
    result = RulesAttributor().attribute(segments, cast)
    quotes = [s for s in segments if s.kind is SegmentKind.QUOTE]
    assert len(segments) == 33
    assert [result.attributions[q.id].speaker for q in quotes] == SCENE_SPEAKERS
    tagged = result.attributions[quotes[0].id]
    assert tagged.confidence >= 0.9
    assert "he" in tagged.reason


def test_rules_attribution_cases() -> None:
    cast = CastSection(
        characters={
            "holmes": CharacterConfig(name="Sherlock Holmes", aliases=["Holmes"], pronoun="he"),
            "irene": CharacterConfig(name="Irene Adler", pronoun="she"),
        }
    )
    ch = chapter(
        "\u201cGood evening,\u201d said Irene Adler.",
        "Holmes looked up. \u201cGood evening,\u201d he replied.",
        "\u201cAnd you?\u201d she asked.",
        "\u201cWho said that?\u201d",
    )
    segments = segment_chapter(ch)
    result = RulesAttributor().attribute(segments, cast)
    quotes = [s for s in segments if s.kind is SegmentKind.QUOTE]
    picks = [
        (result.attributions[q.id].speaker, result.attributions[q.id].confidence) for q in quotes
    ]
    assert picks[0] == ("irene", 1.0)
    assert picks[1] == ("holmes", 0.9)  # the only "he" in the cast
    assert picks[2] == ("irene", 0.9)
    assert picks[3][0] == "holmes"  # turn-taking: whoever spoke two quotes ago
    assert picks[3][1] < 0.7


def test_unknown_speaker_without_history() -> None:
    segments = segment_chapter(chapter("\u201cHello?\u201d"))
    result = RulesAttributor().attribute(segments, CastSection())
    assert result.attributions[segments[0].id].speaker == UNKNOWN


def test_build_script_is_verbatim(scene: SourceChapter, cast: CastSection) -> None:
    segments = segment_chapter(scene)
    result = RulesAttributor().attribute(segments, cast)
    script = build_script("A Scandal in Bohemia", scene, segments, result, cast)
    assert verbatim_problems(script, scene) == []
    lines = list(script.lines())
    assert lines[0].speaker == "narrator"
    assert lines[0].attribution_confidence is None
    assert [c.id for c in script.characters] == ["narrator", "holmes", "watson"]
    assert len(needs_review(script)) == 8
    assert needs_review(script)[0] == "ch01-l0007 (holmes, 0.65)"


def test_verbatim_problems_are_reported(scene: SourceChapter, cast: CastSection) -> None:
    segments = segment_chapter(scene)
    script = build_script("T", scene, segments, AttributionResult({}), cast)
    assert {c.id for c in script.characters} >= {UNKNOWN}
    first = next(script.lines())
    changed = first.model_copy(update={"text": first.text.replace("effusive", "gushing")})
    scene_lines = [changed, *list(script.lines())[1:]]
    edited = script.model_copy(
        update={
            "chapters": [
                script.chapters[0].model_copy(
                    update={
                        "scenes": [
                            script.chapters[0].scenes[0].model_copy(update={"lines": scene_lines})
                        ]
                    }
                )
            ]
        }
    )
    problems = verbatim_problems(edited, scene)
    assert problems[0] == "ch01-l0001: text differs from its source span"
    assert "gushing" in problems[1]


@pytest.mark.parametrize("pronoun", ["he", "she"])
def test_pronoun_with_two_candidates_prefers_most_recent(pronoun: Literal["he", "she"]) -> None:
    cast = CastSection(
        characters={
            "a": CharacterConfig(name="Alpha", pronoun=pronoun),
            "b": CharacterConfig(name="Beta", pronoun=pronoun),
        }
    )
    ch = chapter(f"Beta frowned. \u201cNo,\u201d {pronoun} said.")
    segments = segment_chapter(ch)
    pick = RulesAttributor().attribute(segments, cast).attributions[segments[1].id]
    assert (pick.speaker, pick.confidence) == ("b", 0.7)
