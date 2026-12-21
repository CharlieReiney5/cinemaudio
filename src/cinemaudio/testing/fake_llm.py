"""A fake chat model that replays scripted replies (AGT-5).

Agent tests script the model's side of the conversation: which tools it calls, with
what arguments, and when it submits. The real loop, tools and validation then run
offline, for free, and deterministically::

    model = ScriptedChatModel(replies=[
        tool_call("search_library", "Something tense.", mood="tense", type="ambience"),
        tool_call("submit_decision", cues=[...]),
    ])
"""

import itertools
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field, PrivateAttr

_call_ids = itertools.count(1)


def tool_call(name: str, text: str = "", /, **args: Any) -> AIMessage:
    """Build a model reply that calls tool ``name`` with ``args``, after saying ``text``."""
    return AIMessage(
        content=text,
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{next(_call_ids)}", "type": "tool_call"}
        ],
    )


def malformed_call(name: str, raw_args: str, text: str = "") -> AIMessage:
    """Build a reply whose call to ``name`` has arguments that aren't valid JSON.

    Real models do this now and then; LangChain reports it in ``invalid_tool_calls``.
    """
    return AIMessage(
        content=text,
        invalid_tool_calls=[
            {
                "name": name,
                "args": raw_args,
                "id": f"call_{next(_call_ids)}",
                "error": f"Function {name} arguments are not valid JSON",
                "type": "invalid_tool_call",
            }
        ],
    )


def says(text: str) -> AIMessage:
    """Build a model reply with text and no tool call."""
    return AIMessage(content=text)


class ScriptedChatModel(BaseChatModel):
    """Returns ``replies`` in order and records what it was sent.

    Raises ``AssertionError`` if asked for more replies than were scripted, so a test
    fails loudly when the loop runs longer than expected.
    """

    replies: list[AIMessage]
    bound_tool_names: list[str] = Field(default_factory=list)
    _calls: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def calls(self) -> list[list[BaseMessage]]:
        """The message history sent on each call, oldest first."""
        return self._calls

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Record the tool names the loop offered; replies are scripted anyway."""
        self.bound_tool_names = [_tool_name(t) for t in tools]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        index = len(self._calls)
        if index >= len(self.replies):
            raise AssertionError(f"ScriptedChatModel ran out of replies after {index} calls")
        self._calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies[index])])


def _tool_name(tool: dict[str, Any] | type | Callable[..., Any] | BaseTool) -> str:
    if isinstance(tool, BaseTool):
        return tool.name
    if isinstance(tool, dict):
        return str(tool["function"]["name"])
    return getattr(tool, "__name__", repr(tool))
