from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from cinemaudio.pipeline import ProjectState, Stage, StateUpdate, compile_pipeline
from cinemaudio.pipeline.stages import placeholder
from cinemaudio.schemas import Mode

SHARED_TAIL = [
    Stage.SEGMENT_SCENES,
    Stage.TONE,
    Stage.CAST,
    Stage.RENDER,
    Stage.SCORE,
    Stage.MIX,
    Stage.REVIEW,
]


def _state(mode: Mode) -> ProjectState:
    return ProjectState(mode=mode, source_path=Path("book.txt"), project_dir=Path("out"))


@pytest.mark.parametrize(
    ("mode", "adapt"),
    [(Mode.FICTION, Stage.ADAPT_FICTION), (Mode.NONFICTION, Stage.ADAPT_NONFICTION)],
)
def test_graph_runs_every_stage_once_on_the_right_branch(mode: Mode, adapt: Stage) -> None:
    final = ProjectState.model_validate(compile_pipeline().invoke(_state(mode)))
    assert final.completed == [Stage.INGEST, adapt, *SHARED_TAIL]


def test_stage_functions_are_plain_and_testable_alone() -> None:
    ingest = placeholder(Stage.INGEST)
    assert ingest(_state(Mode.FICTION)) == {"completed": [Stage.INGEST]}


def test_stages_can_be_swapped_without_touching_the_wiring() -> None:
    def fake_cast(state: ProjectState) -> StateUpdate:
        return {"completed": [Stage.CAST], "project_dir": state.project_dir / "cast"}

    final = ProjectState.model_validate(
        compile_pipeline({Stage.CAST: fake_cast}).invoke(_state(Mode.FICTION))
    )
    assert final.project_dir == Path("out/cast")
    assert Stage.CAST in final.completed


def test_failed_run_resumes_from_checkpoint() -> None:
    attempts = {"mix": 0}

    def flaky_mix(state: ProjectState) -> StateUpdate:
        attempts["mix"] += 1
        if attempts["mix"] == 1:
            raise RuntimeError("ffmpeg crashed")
        return {"completed": [Stage.MIX]}

    pipeline = compile_pipeline({Stage.MIX: flaky_mix}, checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "run-1"}}

    with pytest.raises(RuntimeError, match="ffmpeg crashed"):
        pipeline.invoke(_state(Mode.FICTION), config)

    # Resuming with no new input picks up at the failed node; earlier stages don't rerun.
    final = ProjectState.model_validate(pipeline.invoke(None, config))
    assert final.completed == [Stage.INGEST, Stage.ADAPT_FICTION, *SHARED_TAIL]
    assert attempts["mix"] == 2
