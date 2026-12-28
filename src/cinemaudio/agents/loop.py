"""The shared agent loop (AGT-1 to AGT-3).

Every decision-making stage (scriptwriter, casting director, sound director, ...) is
an :class:`AgentSpec`: instructions, a few plain tool functions, and the Pydantic
model of the decision it must return. :func:`run_agent` drives any chat model through
the same bounded loop:

1. Ask the model what to do next. It can call its tools or ``submit_decision``.
2. Run each tool call and send the result back, recording it in the trace.
3. When it calls ``submit_decision``, validate the arguments against the decision
   model. If they're invalid, send the validation error back once; a second invalid
   decision fails the run. A reply with no tool call gets one nudge of its own, so
   it never uses up the decision's retry. A call whose arguments weren't valid JSON
   is answered with the parse error, like any other tool error (for
   ``submit_decision`` it counts as an invalid decision).
4. Stop with an error if it hasn't decided within ``max_steps`` model turns.

``history`` puts earlier turns between the instructions and the task, so a stage
that calls an agent once per chapter can show it the chapters before. Built the same
way every time, it makes each call's prompt start with the previous call's prompt,
which is what lets providers bill the repeated part at their cheaper cached rate.
``cache_breakpoints`` also marks the instructions and the task for providers that
cache only marked prefixes (Anthropic); others cache matching prefixes on their own.

Agents change nothing directly: tools return values, and the decision is returned to
the calling stage, which decides what goes into the project state.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    InvalidToolCall,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from cinemaudio.agents.trace import DecisionTrace, TraceStep

SUBMIT_DECISION = "submit_decision"
DEFAULT_MAX_STEPS = 8
DECISION_RETRIES = 1
NUDGES = 1


class AgentError(RuntimeError):
    """Base class for an agent run that ended without a valid decision."""


class AgentStepLimitError(AgentError):
    """The agent used all its steps without submitting a decision."""


class AgentDecisionError(AgentError):
    """The agent's decision was still invalid after it was given a chance to fix it."""


@dataclass(frozen=True, slots=True)
class AgentSpec[D: BaseModel]:
    """What an agent is: its job, its tools, and the shape of its answer.

    ``tools`` are plain, typed Python functions with docstrings (AGT-3). Their type
    hints become the argument schema the model sees, and they stay directly callable
    in unit tests.
    """

    name: str
    instructions: str
    decision: type[D]
    tools: Sequence[Callable[..., Any]] = ()
    max_steps: int = DEFAULT_MAX_STEPS

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")


@dataclass(frozen=True, slots=True)
class AgentResult[D: BaseModel]:
    """A validated decision and the trace that explains it."""

    decision: D
    trace: DecisionTrace


def run_agent[D: BaseModel](
    spec: AgentSpec[D],
    model: BaseChatModel,
    task: str,
    *,
    history: Sequence[BaseMessage] = (),
    cache_breakpoints: bool = False,
) -> AgentResult[D]:
    """Run ``spec`` on ``task`` with ``model`` and return its validated decision."""
    tools = {tool.name: tool for tool in map(_as_tool, spec.tools)}
    if SUBMIT_DECISION in tools:
        raise ValueError(f"{SUBMIT_DECISION!r} is reserved for the agent's decision")
    bound = model.bind_tools([*tools.values(), _decision_tool(spec.decision)])

    system = (
        f"{spec.instructions}\n\n"
        f"When you are done, call `{SUBMIT_DECISION}` once with your final decision."
    )
    messages: list[BaseMessage] = [
        SystemMessage(_cached(system) if cache_breakpoints else system),
        *history,
        HumanMessage(_cached(task) if cache_breakpoints else task),
    ]
    trace = DecisionTrace(agent=spec.name)
    retries_left, nudges_left = DECISION_RETRIES, NUDGES

    for step in range(1, spec.max_steps + 1):
        reply = bound.invoke(messages)
        messages.append(reply)
        reason = str(reply.text)

        if not reply.tool_calls and not reply.invalid_tool_calls:
            nudges_left = _spend_retry(nudges_left, spec.name, "replied without a tool call")
            messages.append(HumanMessage(f"Call a tool, or call `{SUBMIT_DECISION}` to finish."))
            continue

        # Every call the model made needs an answer, or the provider rejects the next
        # request: chat APIs require a result for each tool call id in the history.
        for bad in reply.invalid_tool_calls:
            call = _as_call(bad)
            problem = f"arguments weren't valid JSON: {bad.get('error') or bad.get('args')}"
            trace.steps.append(_step(step, call, problem, reason, error=True))
            messages.append(_tool_message(call, f"Error: {problem}", error=True))
            if call["name"] == SUBMIT_DECISION:
                retries_left = _spend_retry(retries_left, spec.name, f"invalid decision: {problem}")

        for call in reply.tool_calls:
            if call["name"] == SUBMIT_DECISION:
                try:
                    decision = spec.decision.model_validate(call["args"])
                except ValidationError as exc:
                    trace.steps.append(_step(step, call, str(exc), reason, error=True))
                    messages.append(_tool_message(call, f"Invalid decision:\n{exc}", error=True))
                    retries_left = _spend_retry(retries_left, spec.name, f"invalid decision: {exc}")
                    continue
                trace.steps.append(_step(step, call, "accepted", reason))
                return AgentResult(decision=decision, trace=trace)

            result, error = _call_tool(tools, call)
            trace.steps.append(_step(step, call, result, reason, error=error))
            messages.append(_tool_message(call, result, error=error))

    raise AgentStepLimitError(f"{spec.name} made no decision within {spec.max_steps} steps")


def _cached(text: str) -> list[str | dict[Any, Any]]:
    """Text as one content block marked as a cache breakpoint (Anthropic's format)."""
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _as_tool(func: Callable[..., Any]) -> BaseTool:
    if not func.__doc__:
        raise ValueError(f"tool {func.__name__!r} needs a docstring; the model reads it")
    return StructuredTool.from_function(func)


def _decision_tool(decision: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": SUBMIT_DECISION,
            "description": decision.__doc__ or f"Submit the final {decision.__name__}.",
            "parameters": decision.model_json_schema(),
        },
    }


def _call_tool(tools: dict[str, BaseTool], call: ToolCall) -> tuple[str, bool]:
    """Run one tool call. Mistakes the model can fix come back as error text.

    Bad arguments and ``ToolException`` are the model's to fix, so they are returned
    to it. Any other exception is a bug in the tool and propagates.
    """
    tool = tools.get(call["name"])
    if tool is None:
        return f"Unknown tool {call['name']!r}. Available: {', '.join(tools) or 'none'}.", True
    try:
        output = tool.invoke(call["args"])
    except (ValidationError, ToolException) as exc:
        return f"Error: {exc}", True
    return _to_text(output), False


def _as_call(bad: InvalidToolCall) -> ToolCall:
    """Turn a malformed call into a :class:`ToolCall` with no arguments, to answer it."""
    name = bad.get("name") or "unknown"
    return ToolCall(name=name, args={}, id=bad.get("id") or name, type="tool_call")


def _to_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return to_json(value).decode()


def _tool_message(call: ToolCall, content: str, *, error: bool) -> ToolMessage:
    return ToolMessage(
        content,
        tool_call_id=call["id"] or call["name"],
        name=call["name"],
        status="error" if error else "success",
    )


def _step(step: int, call: ToolCall, result: str, reason: str, *, error: bool = False) -> TraceStep:
    return TraceStep(
        step=step, tool=call["name"], args=call["args"], result=result, error=error, reason=reason
    )


def _spend_retry(retries_left: int, agent: str, problem: str) -> int:
    if retries_left <= 0:
        raise AgentDecisionError(f"{agent} {problem}")
    return retries_left - 1
