from cinemaudio.agents import SUBMIT_DECISION
from cinemaudio.config import CastSection
from cinemaudio.fiction.attribution import REVIEW_BELOW, RulesAttributor
from cinemaudio.fiction.scriptwriter import ScriptwriterAgent, describe
from cinemaudio.fiction.segment import Segment, SegmentKind, segment_chapter
from cinemaudio.ingest import SourceChapter, build_chapter
from cinemaudio.testing import ScriptedChatModel, tool_call

PASSAGE = build_chapter(
    "ch01",
    [
        "\u201cWedlock suits you,\u201d he remarked.",
        "\u201cWho is it?\u201d asked a voice at the door.",
    ],
)


def segments() -> list[Segment]:
    return segment_chapter(PASSAGE)


def agent(model: ScriptedChatModel) -> ScriptwriterAgent:
    return ScriptwriterAgent(lambda: model, "scripted")


def decision(
    *picks: tuple[str, str, float], mood: tuple[str, ...] = ("warm",)
) -> dict[str, object]:
    return {
        "attributions": [
            {"segment_id": sid, "speaker": who, "confidence": conf, "reason": "test"}
            for sid, who, conf in picks
        ],
        "mood": list(mood),
    }


def test_agent_uses_tools_and_returns_attributions(cast: CastSection) -> None:
    quote_ids = [s.id for s in segments() if s.kind is SegmentKind.QUOTE]
    model = ScriptedChatModel(
        replies=[
            tool_call("lookup_character", "Who is he?", name="Holmes"),
            tool_call("add_character", id="mrs_hudson", name="Mrs. Hudson"),
            tool_call(
                "flag_attribution",
                segment_id=quote_ids[1],
                candidates=["mrs_hudson"],
                note="unnamed voice",
            ),
            tool_call(
                SUBMIT_DECISION,
                **decision((quote_ids[0], "holmes", 0.95), (quote_ids[1], "mrs_hudson", 0.8)),
            ),
        ]
    )
    result = agent(model).attribute(segments(), cast)

    assert result.attributions[quote_ids[0]].speaker == "holmes"
    flagged = result.attributions[quote_ids[1]]
    assert (flagged.speaker, flagged.confidence < REVIEW_BELOW) == ("mrs_hudson", True)
    assert [c.id for c in result.new_characters] == ["mrs_hudson"]
    assert result.mood == ["warm"]
    assert result.trace is not None
    assert result.trace.agent == "scriptwriter"
    tool_results = [m.content for m in model.calls[-1] if m.type == "tool"]
    assert tool_results[:2] == ["holmes: Sherlock Holmes", "added mrs_hudson"]


def test_incomplete_decision_gets_one_retry(cast: CastSection) -> None:
    quote_ids = [s.id for s in segments() if s.kind is SegmentKind.QUOTE]
    model = ScriptedChatModel(
        replies=[
            tool_call(SUBMIT_DECISION, **decision((quote_ids[0], "holmes", 0.9))),
            tool_call(
                SUBMIT_DECISION,
                **decision((quote_ids[0], "holmes", 0.9), (quote_ids[1], "watson", 0.5)),
            ),
        ]
    )
    result = agent(model).attribute(segments(), cast)
    assert result.attributions[quote_ids[1]].speaker == "watson"
    retry_feedback = str(model.calls[1][-1].content)
    assert f"no speaker for: {quote_ids[1]}" in retry_feedback


def test_unknown_speakers_and_non_quotes_are_rejected(cast: CastSection) -> None:
    quote_ids = [s.id for s in segments() if s.kind is SegmentKind.QUOTE]
    narration_id = next(s.id for s in segments() if s.kind is SegmentKind.NARRATION)
    bad = decision(
        (quote_ids[0], "moriarty", 0.9),
        (quote_ids[1], "holmes", 0.9),
        (narration_id, "holmes", 1.0),
    )
    good = decision((quote_ids[0], "holmes", 0.9), (quote_ids[1], "watson", 0.9))
    model = ScriptedChatModel(
        replies=[tool_call(SUBMIT_DECISION, **bad), tool_call(SUBMIT_DECISION, **good)]
    )
    agent(model).attribute(segments(), cast)
    feedback = str(model.calls[1][-1].content)
    assert "unknown speakers (add them first): moriarty" in feedback
    assert f"not QUOTE segments: {narration_id}" in feedback


def test_add_character_refuses_existing_ids(cast: CastSection) -> None:
    quote_ids = [s.id for s in segments() if s.kind is SegmentKind.QUOTE]
    model = ScriptedChatModel(
        replies=[
            tool_call("add_character", id="holmes", name="Holmes again"),
            tool_call("lookup_character", name="Lestrade"),
            tool_call(
                SUBMIT_DECISION,
                **decision((quote_ids[0], "holmes", 0.9), (quote_ids[1], "watson", 0.9)),
            ),
        ]
    )
    result = agent(model).attribute(segments(), cast)
    assert result.new_characters == []
    tool_results = [m.content for m in model.calls[-1] if m.type == "tool"]
    assert tool_results == ["'holmes' already exists", "not found"]


def test_describe_lists_cast_segments_and_hints(scene: SourceChapter, cast: CastSection) -> None:
    segs = segment_chapter(scene)
    text = describe(segs, cast, RulesAttributor().attribute(segs, cast).attributions)
    assert "- holmes: Sherlock Holmes (aliases: Holmes, Mr. Holmes)" in text
    assert '"I" is watson' in text
    assert "[s0002] QUOTE: Wedlock suits you,  [hint: holmes, 0.90]" in text


def test_fingerprint_names_version_and_model() -> None:
    assert agent(ScriptedChatModel(replies=[])).fingerprint() == "scriptwriter/1/scripted"
