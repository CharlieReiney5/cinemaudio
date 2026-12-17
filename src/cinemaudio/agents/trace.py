"""Decision traces (AGT-4): a readable record of why an agent decided what it did."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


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

    def write(self, directory: Path) -> Path:
        """Save the trace as ``<directory>/<agent>.trace.json`` and return the path."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.agent}.trace.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path
