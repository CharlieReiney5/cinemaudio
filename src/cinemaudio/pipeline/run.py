"""Run a project end to end, resuming after a failure (PIPE-3).

LangGraph saves the state to SQLite after every stage. A run that fails leaves its
thread with stages still to go, so the next ``cinemaudio run`` resumes that thread
from the failed stage instead of starting over. A finished thread, a changed config
or file it names (source text, cue sheet, sound libraries and the audio files they
list), or ``fresh=True`` starts a new one. Expensive work (the script, each
spoken line, the mix) is also content-cached, so even a fresh run only redoes what
changed.
"""

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, get_args

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from cinemaudio.cache import content_key, write_atomic
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.graph import compile_pipeline
from cinemaudio.pipeline.stages import build_stages
from cinemaudio.pipeline.state import ProjectState
from cinemaudio.sound.library import LibraryError

CHECKPOINTS = "checkpoints.sqlite"
POINTER = "run.json"


@dataclass(frozen=True)
class RunOutcome:
    """How a run went: the final state, and whether it picked up an earlier run."""

    state: ProjectState
    thread_id: str
    resumed: bool


def checkpoint_types(model: type[BaseModel] = ProjectState) -> set[tuple[str, str]]:
    """List every model and enum the state can hold, as ``(module, name)`` pairs.

    LangGraph only rebuilds types on this allowlist when it reads a checkpoint back,
    so a tampered checkpoint file can't make it import arbitrary classes.
    """
    found: set[tuple[str, str]] = set()

    def visit(annotation: Any) -> None:
        for arg in (annotation, *get_args(annotation)):
            if isinstance(arg, type) and issubclass(arg, BaseModel | Enum):
                key = (arg.__module__, arg.__qualname__)
                if key in found:
                    continue
                found.add(key)
                if issubclass(arg, BaseModel):
                    for field in arg.model_fields.values():
                        visit(field.annotation)
            elif arg is not annotation:
                visit(arg)

    visit(model)
    return found


@contextmanager
def open_checkpointer(state_dir: Path) -> Iterator[SqliteSaver]:
    """Open a SQLite checkpointer in the project's state directory."""
    state_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(state_dir / CHECKPOINTS, check_same_thread=False)
    serde = JsonPlusSerializer(allowed_msgpack_modules=sorted(checkpoint_types()))
    try:
        yield SqliteSaver(conn, serde=serde)
    finally:
        conn.close()


def _thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def run_project(ctx: RunContext, *, fresh: bool = False) -> RunOutcome:
    """Run (or resume) the pipeline for ``ctx.project``."""
    project = ctx.project
    pointer = project.state_dir / POINTER
    config_key = _run_key(ctx)
    initial = ProjectState(
        mode=project.config.project.mode,
        source_path=project.source_path,
        project_dir=project.root,
    )
    with open_checkpointer(project.state_dir) as saver:
        graph = compile_pipeline(build_stages(ctx), checkpointer=saver)
        thread_id = None if fresh else _resumable(graph, pointer, config_key)
        resumed = thread_id is not None
        if thread_id is None:
            superseded = (_pointer(pointer) or (None, None))[0]
            thread_id = uuid.uuid4().hex
            write_atomic(
                pointer, json.dumps({"thread_id": thread_id, "config": config_key}).encode()
            )
            if superseded is not None:
                # Only the newest run can ever be resumed, and each run's checkpoints
                # hold the whole state (the book's text and script among it), so a run
                # left behind would only make the database grow with every rerun.
                saver.delete_thread(superseded)
        config = _thread_config(thread_id)
        if resumed:
            ctx.report(f"resuming the last run from {', '.join(graph.get_state(config).next)}")
        graph.invoke(None if resumed else initial, config)
        values = graph.get_state(config).values
    return RunOutcome(ProjectState.model_validate(values), thread_id, resumed)


def _run_key(ctx: RunContext) -> str:
    """Identify what a run was made from: the config, the sound style and its files.

    Earlier stages' outputs live in the checkpoint, so a run made from older input
    files must not be resumed: its script or cue sheet would be stale. That covers
    every file the config names, not just the source: after a mix fails on a sound
    from a hand-edited cue sheet or a user library, fixing that file has to take
    effect on the next run, even a recording replaced under the same name. That audio
    is stamped (size and modification time) rather than hashed, so a big library
    doesn't slow every start; the score stage copies a sound again on the same stamp,
    so the two agree. The style counts too, because ``run --sound`` overrides the
    config without changing it.
    """
    project = ctx.project
    sound = project.config.sound
    named = [
        project.source_path,
        *(project.root / path for path in sound.libraries),
        *([project.root / sound.cues] if sound.cues is not None else []),
    ]
    try:  # the audio a user library points at: a recording fixed in place counts too
        sounds = ctx.library.file_stamps()
    except LibraryError:  # the score stage reports the broken manifest
        sounds = []
    return content_key(project.config, [_digest(path) for path in named], sounds, ctx.style.name)


def _digest(path: Path) -> str | None:
    """SHA-256 of a file's bytes, or ``None`` if it can't be read.

    A missing file is reported clearly by the stage that reads it.
    """
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _pointer(pointer: Path) -> tuple[str, str] | None:
    """Return the last run's thread id and run key, or ``None`` if there is no usable one."""
    try:
        saved = json.loads(pointer.read_text(encoding="utf-8"))
        return str(saved["thread_id"]), str(saved["config"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _resumable(graph: Any, pointer: Path, config_key: str) -> str | None:
    """Return the last run's thread if it stopped partway and its run key still matches."""
    saved = _pointer(pointer)
    if saved is None:
        return None
    thread_id, saved_key = saved
    if saved_key != config_key:
        return None
    snapshot = graph.get_state(_thread_config(thread_id))
    return thread_id if snapshot.next else None
