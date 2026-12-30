"""Decision traces (AGT-4): a readable record of why an agent decided what it did."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from collections.abc import Iterable


class TraceStep(BaseModel):
    """One tool call the agent made, what came back, and the reason it gave."""

    step: int = Field(ge=1, description="Which model turn produced this call.")
    tool: str
    args: dict[str, Any]
    result: str
    error: bool = False
    reason: str = Field(default="", description="The agent's own words before the call.")


class DecisionTrace(BaseModel):
    """Every step of one agent run, in order."""

    agent: str
    steps: list[TraceStep] = Field(default_factory=list)

    @classmethod
    def merged(cls, agent: str, traces: "Iterable[DecisionTrace]") -> "DecisionTrace":
        """Join several runs' traces into one, numbering their steps in order.

        Step numbers are model turns, so one turn can hold several calls and a turn
        with no call leaves a gap. Each run's turns continue after the last turn so
        far (not after the count of calls), so no two runs share a number.
        """
        out = cls(agent=agent)
        for trace in traces:
            offset = max((s.step for s in out.steps), default=0)
            out.steps += [s.model_copy(update={"step": s.step + offset}) for s in trace.steps]
        return out

    def write(self, directory: Path) -> Path:
        """Save the trace as ``<directory>/<agent>.trace.json`` and return the path."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.agent}.trace.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path
