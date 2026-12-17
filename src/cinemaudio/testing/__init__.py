"""Test helpers that ship with the package so every phase's tests can use them."""

from cinemaudio.testing.fake_llm import ScriptedChatModel, says, tool_call

__all__ = ["ScriptedChatModel", "says", "tool_call"]
