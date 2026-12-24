import json
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field

from cinemaudio.agents import (
    SUBMIT_DECISION,
    AgentDecisionError,
    AgentSpec,
    AgentStepLimitError,
    DecisionTrace,
    run_agent,
)
from cinemaudio.testing import ScriptedChatModel, malformed_call, says, tool_call


class VoicePick(BaseModel):
    """The voice chosen for one character."""

    character: str
    voice_id: str
    reason: str = Field(min_length=3)


VOICES = {"af_bella": "warm, low", "bm_george": "crisp, British"}


def list_voices(style: str) -> list[str]:
    """List voice ids whose description mentions ``style``."""
    return [voice for voice, notes in VOICES.items() if style in notes]


def preview_voice(voice_id: str) -> str:
    """Describe how a voice sounds."""
    if voice_id not in VOICES:
        raise ToolException(f"no voice {voice_id!r}")
    return VOICES[voice_id]


CASTING = AgentSpec(
    name="casting_director",
    instructions="Pick one voice for the character.",
    decision=VoicePick,
    tools=[list_voices, preview_voice],
    max_steps=4,
)

GOOD_PICK = {"character": "holmes", "voice_id": "bm_george", "reason": "crisp and exact"}


def test_tools_then_decision() -> None:
    model = ScriptedChatModel(
        replies=[
            tool_call("list_voices", "Holmes should sound British.", style="British"),
            tool_call(SUBMIT_DECISION, **GOOD_PICK),
        ]
    )
    result = run_agent(CASTING, model, "Cast Sherlock Holmes.")

    assert result.decision == VoicePick(**GOOD_PICK)
    assert model.bound_tool_names == ["list_voices", "preview_voice", SUBMIT_DECISION]
    tool_reply = model.calls[1][-1]
    assert isinstance(tool_reply, ToolMessage)
    assert json.loads(str(tool_reply.content)) == ["bm_george"]

    first, last = result.trace.steps
    assert (first.tool, first.args, first.reason) == (
        "list_voices",
        {"style": "British"},
        "Holmes should sound British.",
    )
    assert (last.tool, last.result) == (SUBMIT_DECISION, "accepted")


def test_invalid_decision_is_sent_back_once() -> None:
    model = ScriptedChatModel(
        replies=[
            tool_call(SUBMIT_DECISION, character="holmes", voice_id="bm_george"),
            tool_call(SUBMIT_DECISION, **GOOD_PICK),
        ]
    )
    result = run_agent(CASTING, model, "Cast Holmes.")

    assert result.decision.voice_id == "bm_george"
    feedback = model.calls[1][-1]
    assert isinstance(feedback, ToolMessage)
    assert feedback.status == "error"
    assert "reason" in str(feedback.content)
    assert [step.error for step in result.trace.steps] == [True, False]


def test_second_invalid_decision_fails_clearly() -> None:
    bad = tool_call(SUBMIT_DECISION, character="holmes")
    model = ScriptedChatModel(replies=[bad, tool_call(SUBMIT_DECISION, character="holmes")])
    with pytest.raises(AgentDecisionError, match="casting_director invalid decision"):
        run_agent(CASTING, model, "Cast Holmes.")


def test_reply_without_tool_call_gets_one_nudge() -> None:
    model = ScriptedChatModel(
        replies=[says("I think George."), tool_call(SUBMIT_DECISION, **GOOD_PICK)]
    )
    run_agent(CASTING, model, "Cast Holmes.")
    nudge = model.calls[1][-1]
    assert isinstance(nudge, HumanMessage)
    assert SUBMIT_DECISION in str(nudge.content)


def test_a_nudge_does_not_use_up_the_decision_retry() -> None:
    """AGT-2: an invalid decision always gets its error back once, even after a nudge."""
    model = ScriptedChatModel(
        replies=[
            says("Let me decide."),
            tool_call(SUBMIT_DECISION, character="holmes", voice_id="bm_george"),
            tool_call(SUBMIT_DECISION, **GOOD_PICK),
        ]
    )
    result = run_agent(CASTING, model, "Cast Holmes.")

    assert result.decision == VoicePick(**GOOD_PICK)
    feedback = model.calls[2][-1]
    assert isinstance(feedback, ToolMessage)
    assert feedback.status == "error"


def test_second_reply_without_tool_call_fails_clearly() -> None:
    model = ScriptedChatModel(replies=[says("Hmm."), says("Still thinking.")])
    with pytest.raises(AgentDecisionError, match="replied without a tool call"):
        run_agent(CASTING, model, "Cast Holmes.")


def test_malformed_arguments_are_answered_not_dropped() -> None:
    """Chat APIs reject a history with an unanswered tool call, so each one gets a reply."""
    bad = malformed_call("list_voices", '{"style": "warm"')
    model = ScriptedChatModel(replies=[bad, tool_call(SUBMIT_DECISION, **GOOD_PICK)])
    result = run_agent(CASTING, model, "Cast Holmes.")

    assert result.decision == VoicePick(**GOOD_PICK)
    answer = model.calls[1][-1]
    assert isinstance(answer, ToolMessage)
    assert answer.tool_call_id == bad.invalid_tool_calls[0]["id"]
    assert answer.status == "error"
    assert "not valid JSON" in str(answer.content)
    assert result.trace.steps[0].tool == "list_voices"
    assert result.trace.steps[0].error


def test_malformed_calls_beside_good_ones_are_answered_too() -> None:
    reply = tool_call("list_voices", style="warm")
    reply.invalid_tool_calls = malformed_call("preview_voice", "{").invalid_tool_calls
    model = ScriptedChatModel(replies=[reply, tool_call(SUBMIT_DECISION, **GOOD_PICK)])
    run_agent(CASTING, model, "Cast Holmes.")

    answered = {m.tool_call_id for m in model.calls[1] if isinstance(m, ToolMessage)}
    assert answered == {reply.tool_calls[0]["id"], reply.invalid_tool_calls[0]["id"]}


def test_a_malformed_decision_counts_as_an_invalid_one() -> None:
    bad = malformed_call(SUBMIT_DECISION, "{")
    model = ScriptedChatModel(replies=[bad, malformed_call(SUBMIT_DECISION, "{")])
    with pytest.raises(AgentDecisionError, match="invalid decision: arguments weren't valid JSON"):
        run_agent(CASTING, model, "Cast Holmes.")


def test_step_limit() -> None:
    model = ScriptedChatModel(replies=[tool_call("list_voices", style="warm")] * 4)
    with pytest.raises(AgentStepLimitError, match="within 4 steps"):
        run_agent(CASTING, model, "Cast Holmes.")


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (tool_call("preview_voice", voice_id="nobody"), "no voice 'nobody'"),
        (tool_call("preview_voice"), "voice_id"),
        (tool_call("delete_everything"), "Unknown tool 'delete_everything'"),
    ],
)
def test_recoverable_tool_errors_go_back_to_the_model(call: object, expected: str) -> None:
    model = ScriptedChatModel(replies=[call, tool_call(SUBMIT_DECISION, **GOOD_PICK)])  # type: ignore[list-item]
    result = run_agent(CASTING, model, "Cast Holmes.")

    error_reply = model.calls[1][-1]
    assert isinstance(error_reply, ToolMessage)
    assert error_reply.status == "error"
    assert expected in str(error_reply.content)
    assert result.trace.steps[0].error


def test_a_bug_in_a_tool_is_not_swallowed() -> None:
    def broken(x: int) -> int:
        """Always fails."""
        raise ZeroDivisionError

    spec = AgentSpec(name="a", instructions="", decision=VoicePick, tools=[broken])
    model = ScriptedChatModel(replies=[tool_call("broken", x=1)])
    with pytest.raises(ZeroDivisionError):
        run_agent(spec, model, "go")


def test_spec_rules() -> None:
    def no_docs(x: int) -> int:
        return x

    def submit_decision(x: int) -> int:
        """Pretends to be the decision tool."""
        return x

    model = ScriptedChatModel(replies=[])
    with pytest.raises(ValueError, match="needs a docstring"):
        run_agent(
            AgentSpec(name="a", instructions="", decision=VoicePick, tools=[no_docs]), model, ""
        )
    with pytest.raises(ValueError, match="reserved"):
        run_agent(
            AgentSpec(name="a", instructions="", decision=VoicePick, tools=[submit_decision]),
            model,
            "",
        )
    with pytest.raises(ValueError, match="max_steps"):
        AgentSpec(name="a", instructions="", decision=VoicePick, max_steps=0)


def test_trace_is_written_to_the_project_folder(tmp_path: Path) -> None:
    model = ScriptedChatModel(replies=[tool_call(SUBMIT_DECISION, **GOOD_PICK)])
    path = run_agent(CASTING, model, "Cast Holmes.").trace.write(tmp_path / "traces")

    assert path == tmp_path / "traces" / "casting_director.trace.json"
    assert DecisionTrace.model_validate_json(path.read_text()).steps[0].tool == SUBMIT_DECISION


def test_fake_model_fails_loudly_when_out_of_replies() -> None:
    model = ScriptedChatModel(replies=[tool_call("list_voices", style="warm")])
    with pytest.raises(AssertionError, match="ran out of replies after 1 calls"):
        run_agent(CASTING, model, "Cast Holmes.")
