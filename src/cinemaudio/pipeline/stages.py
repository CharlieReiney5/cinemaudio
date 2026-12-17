"""Stage functions: the logic behind each graph node (PIPE-8).

Each stage is a plain function ``ProjectState -> StateUpdate``, so it can be unit
tested without building the graph. In Phase 0 every stage is a placeholder that only
records that it ran; Phase 1 replaces them one at a time.
"""

from typing import Any, Protocol

from cinemaudio.pipeline.state import ProjectState, Stage

StateUpdate = dict[str, Any]
"""A partial update: only the ``ProjectState`` fields a stage changed."""


class StageFn(Protocol):
    """A stage: read the state, return only what changed."""

    def __call__(self, state: ProjectState) -> StateUpdate: ...  # noqa: D102


def placeholder(stage: Stage) -> StageFn:
    """Return a stage function that does nothing but mark ``stage`` complete."""

    def run(state: ProjectState) -> StateUpdate:
        return {"completed": [stage]}

    run.__name__ = stage.value
    run.__doc__ = f"Placeholder for the {stage.value} stage."
    return run


DEFAULT_STAGES: dict[Stage, StageFn] = {stage: placeholder(stage) for stage in Stage}
