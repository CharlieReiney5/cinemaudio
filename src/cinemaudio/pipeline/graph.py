"""Wire the stages into a LangGraph graph (PIPE-7).

The graph only decides order; all behavior lives in the stage functions. Fiction and
nonfiction share every stage except adaptation, which branches on ``state.mode``::

    ingest ─┬─ adapt_fiction ────┬─ segment_scenes ─ tone ─ cast ─ render ─ score ─ mix ─ review
            └─ adapt_nonfiction ─┘

The music follows three steps, each its own node: ``segment_scenes`` cuts chapters
into scenes, ``tone`` says what each scene (or turn inside one) should sound like,
and ``score`` picks the music for each tone under hard timing rules.

Rendering comes before scoring so the sound director works from real line timings:
it can put a door knock on the word "knock" rather than guess where it falls.
"""

import itertools
from collections.abc import Mapping

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from cinemaudio.pipeline.stages import DEFAULT_STAGES, StageFn
from cinemaudio.pipeline.state import ProjectState, Stage
from cinemaudio.schemas import Mode

ADAPT_BY_MODE: dict[Mode, Stage] = {
    Mode.FICTION: Stage.ADAPT_FICTION,
    Mode.NONFICTION: Stage.ADAPT_NONFICTION,
}

_SHARED_TAIL = (
    Stage.SEGMENT_SCENES,
    Stage.TONE,
    Stage.CAST,
    Stage.RENDER,
    Stage.SCORE,
    Stage.MIX,
    Stage.REVIEW,
)


def route_by_mode(state: ProjectState) -> Stage:
    """Pick the adaptation branch for the project's mode."""
    return ADAPT_BY_MODE[state.mode]


def build_graph(stages: Mapping[Stage, StageFn] | None = None) -> StateGraph[ProjectState]:
    """Build the uncompiled pipeline graph.

    ``stages`` overrides any of the default stage functions, which is how tests (and
    later phases) swap in real or fake behavior without touching the wiring.
    """
    funcs = {**DEFAULT_STAGES, **(stages or {})}
    graph = StateGraph(ProjectState)
    for stage in Stage:
        graph.add_node(stage.value, funcs[stage])

    graph.add_edge(START, Stage.INGEST)
    graph.add_conditional_edges(Stage.INGEST, route_by_mode, list(ADAPT_BY_MODE.values()))
    for adapt in ADAPT_BY_MODE.values():
        graph.add_edge(adapt, Stage.SEGMENT_SCENES)
    for current, following in itertools.pairwise(_SHARED_TAIL):
        graph.add_edge(current, following)
    graph.add_edge(Stage.REVIEW, END)
    return graph


def compile_pipeline(
    stages: Mapping[Stage, StageFn] | None = None,
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> CompiledStateGraph[ProjectState]:
    """Compile the graph, optionally with a checkpointer so failed runs can resume."""
    return build_graph(stages).compile(checkpointer=checkpointer)
