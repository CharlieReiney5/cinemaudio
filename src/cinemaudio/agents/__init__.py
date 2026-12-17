"""Agents: bounded tool-calling loops that return typed decisions."""

from cinemaudio.agents.loop import (
    SUBMIT_DECISION,
    AgentDecisionError,
    AgentError,
    AgentResult,
    AgentSpec,
    AgentStepLimitError,
    run_agent,
)
from cinemaudio.agents.trace import DecisionTrace, TraceStep

__all__ = [
    "SUBMIT_DECISION",
    "AgentDecisionError",
    "AgentError",
    "AgentResult",
    "AgentSpec",
    "AgentStepLimitError",
    "DecisionTrace",
    "TraceStep",
    "run_agent",
]
