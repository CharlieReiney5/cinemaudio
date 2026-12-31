"""Stage functions: the logic behind each graph node (PIPE-8).

Each stage is a plain function ``ProjectState -> StateUpdate``, so it can be unit
tested without building the graph. :func:`placeholder` stands in for stages a phase
hasn't built yet; :func:`build_stages` returns the real Phase 1 stages bound to a
:class:`~cinemaudio.pipeline.context.RunContext`.

The stages do the boring path in plain code (ingest, split, assemble, render, mix)
and hand judgment calls to a decision maker: rules by default, or an agent (the
scriptwriter for who speaks, the sound director for cues). Each stage also writes
its output to ``build/`` so a person can read it.
"""

from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from cinemaudio.agents.trace import DecisionTrace
from cinemaudio.cache import content_key
from cinemaudio.casting import fixed_cast
from cinemaudio.fiction.adapt import build_script, verbatim_problems
from cinemaudio.fiction.scenes import same_lines, split_script
from cinemaudio.fiction.segment import segment_chapter
from cinemaudio.ingest import ingest_txt
from cinemaudio.mix import LEAD_IN_MS, mix, pauses
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.state import ProjectState, Stage
from cinemaudio.render import render_script
from cinemaudio.review import review
from cinemaudio.schemas import CueSheet, GenerateRequest, MusicPlan, Script
from cinemaudio.sound.assets import resolve_assets
from cinemaudio.sound.credits import credits_markdown
from cinemaudio.sound.timeline import Timeline

StateUpdate = dict[str, Any]
"""A partial update: only the ``ProjectState`` fields a stage changed."""

ADAPT_VERSION = "1"
SCENES_VERSION = "1"
TONE_VERSION = "1"
SCORE_VERSION = "2"


FRESH_HINT = (
    "run with --fresh to ask the model again for those scenes "
    "(scenes right after them may be asked again too, if their new cues reach them)"
)


class ScoreNotes(BaseModel):
    """The sound director's notes for a cached score, such as scenes that fell back."""

    notes: list[str] = Field(default_factory=list)


class StageError(RuntimeError):
    """A stage could not finish."""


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


def _need[T](value: T | None, what: str) -> T:
    if value is None:
        raise StageError(f"{what} is missing; an earlier stage didn't run")
    return value


def _publish(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")


def build_stages(ctx: RunContext, *, retry_fallbacks: bool = False) -> dict[Stage, StageFn]:
    """Build the stages, bound to ``ctx``.

    ``retry_fallbacks`` (``run --fresh``) has the score stage ask the sound director
    again for scenes that fell back to the rules, instead of reusing them.
    """
    project, config = ctx.project, ctx.project.config
    build = project.build_dir

    def ingest(state: ProjectState) -> StateUpdate:
        """Read the source text and cut out the configured excerpt."""
        source = ingest_txt(state.source_path, start=config.source.start, end=config.source.end)
        _publish(build / "source.json", source)
        chapter = source.chapters[0]
        ctx.report(f"ingest: {len(chapter.paragraphs)} paragraphs, {len(chapter.text):,} chars")
        return {"source": source, "completed": [Stage.INGEST]}

    def adapt_fiction(state: ProjectState) -> StateUpdate:
        """Split, attribute and assemble the script; verify it is verbatim."""
        chapter = _need(state.source, "source").chapters[0]
        attributor = ctx.attributor
        key = content_key(
            ADAPT_VERSION, chapter, config.cast, attributor.fingerprint(), config.project.title
        )
        script = ctx.cache.load_model("script", key, Script)
        if script is None:
            segments = segment_chapter(chapter)
            result = attributor.attribute(segments, config.cast)
            script = build_script(config.project.title, chapter, segments, result, config.cast)
            if problems := verbatim_problems(script, chapter):
                raise StageError(f"script isn't verbatim: {'; '.join(problems)}")
            ctx.cache.save_model("script", key, script)
            if result.trace is not None:
                result.trace.write(build / "traces")
            ctx.report(
                f"adapt: {sum(1 for _ in script.lines())} lines ({attributor.fingerprint()})"
            )
        else:
            ctx.report("adapt: script unchanged, reused from cache")
        _publish(build / "script.json", script)
        return {"script": script, "completed": [Stage.ADAPT_FICTION]}

    def adapt_nonfiction(state: ProjectState) -> StateUpdate:
        """Nonfiction (Host + Expert) arrives in Phase 3."""
        raise StageError("nonfiction adaptation isn't built yet (Phase 3)")

    def segment_scenes(state: ProjectState) -> StateUpdate:
        """Cut each chapter into scenes. Lines are only regrouped, never changed."""
        script = _need(state.script, "script")
        sources = {c.id: c for c in _need(state.source, "source").chapters}
        splitter = ctx.splitter
        key = content_key(SCENES_VERSION, script, list(sources.values()), splitter.fingerprint())
        split = ctx.cache.load_model("scenes", key, Script)
        if split is None:
            split, results = split_script(script, sources, splitter)
            if not same_lines(script, split):
                raise StageError("the scene splitter changed the script's lines")
            ctx.cache.save_model("scenes", key, split)
            traces = [r.trace for r in results if r.trace is not None]
            if traces:  # one file for the whole book, not one per chapter overwriting the last
                DecisionTrace.merged(traces[0].agent, traces).write(build / "traces")
        scenes = list(split.scenes())
        _publish(build / "script.json", split)
        ctx.report(
            f"scenes: {len(scenes)} in {len(split.chapters)} chapter(s) ({splitter.fingerprint()})"
        )
        return {"script": split, "completed": [Stage.SEGMENT_SCENES]}

    def _no_music_plan_needed() -> str | None:
        """Say why the score won't read a music plan this run, or ``None`` if it will."""
        if config.sound.cues is not None:
            return "your cue sheet sets the music"
        if not ctx.style.beds:
            return f"the {ctx.style.name.value} style has no music beds"
        return None

    def tone(state: ProjectState) -> StateUpdate:
        """Write the music plan: what each scene, and each turn inside one, should sound like.

        Skipped when nothing would read the plan (a hand-edited cue sheet, or a style
        with no music beds), so ``run --sound off`` never needs, or pays for, an LLM toner.
        """
        if skip := _no_music_plan_needed():
            (build / "music-plan.json").unlink(missing_ok=True)  # not left from an older run
            ctx.report(f"tone: skipped, {skip}")
            return {"music_plan": None, "completed": [Stage.TONE]}
        script = _need(state.script, "script")
        toner = ctx.toner
        key = content_key(TONE_VERSION, script, toner.fingerprint())
        plan = ctx.cache.load_model("tone", key, MusicPlan)
        if plan is None:
            result = toner.tone(script)
            plan = result.plan
            plan.check_against(script)
            ctx.cache.save_model("tone", key, plan)
            result.trace.write(build / "traces")
            for note in result.notes:
                ctx.report(f"tone: {note}")
        _publish(build / "music-plan.json", plan)
        ctx.report(f"tone: {len(plan.segments)} music segments ({toner.fingerprint()})")
        return {"music_plan": plan, "completed": [Stage.TONE]}

    def cast(state: ProjectState) -> StateUpdate:
        """Give every character its fixed voice."""
        script = _need(state.script, "script")
        voice = ctx.voice
        casting = fixed_cast(script, config.cast, voice.name, voice.voices())
        _publish(build / "cast.json", casting)
        picks = ", ".join(f"{c}={a.voice}" for c, a in casting.voices.items())
        ctx.report(f"cast: {picks}")
        return {"casting": casting, "completed": [Stage.CAST]}

    def score(state: ProjectState) -> StateUpdate:
        """Place music and effects on the timed script, then find each cue's audio."""
        script = _need(state.script, "script")
        if not state.renders:
            raise StageError("there are no rendered lines; render must run before score")
        gaps = pauses(script, _need(state.source, "source").chapters[0], config.mix)
        style = ctx.style
        if config.sound.cues is not None:
            path = project.root / config.sound.cues
            try:
                cue_sheet = CueSheet.model_validate_json(path.read_text(encoding="utf-8"))
                cue_sheet.check_anchors(script)
            except (OSError, ValueError) as exc:
                raise StageError(f"can't use the cue sheet {path}: {exc}") from exc
            ctx.report(f"score: using your cue sheet {config.sound.cues}")
        else:
            director = ctx.director
            plan = _need(state.music_plan, "music plan") if style.beds else None
            key = content_key(
                SCORE_VERSION,
                script,
                plan,
                [(r.key, r.duration_ms) for r in state.renders],
                gaps,
                director.fingerprint(),
                style.name,
                ctx.library.fingerprint(),
            )
            cached = ctx.cache.load_model("score", key, CueSheet)
            held = ctx.cache.load_model("score-notes", key, ScoreNotes)
            notes = held.notes if held is not None else []
            if cached is not None and notes and retry_fallbacks:
                cached = None  # a fresh run asks the model again for scenes that fell back
            if cached is None:
                timeline = Timeline.build(
                    script, [r.duration_ms for r in state.renders], gaps, LEAD_IN_MS
                )
                result = director.score(
                    script, timeline, ctx.library, style, plan, retry_fallbacks=retry_fallbacks
                )
                cue_sheet, notes = result.cue_sheet, result.notes
                cue_sheet.check_anchors(script)
                ctx.cache.save_model("score-notes", key, ScoreNotes(notes=notes))
                ctx.cache.save_model("score", key, cue_sheet)
                result.trace.write(build / "traces")
            else:
                cue_sheet = cached
            for note in notes:  # reported on every run, not only the one that made them
                ctx.report(f"score: {note}")
            if notes and not retry_fallbacks:
                ctx.report(f"score: {FRESH_HINT}")
        needs_generator = any(isinstance(c.request, GenerateRequest) for c in cue_sheet.cues)
        cue_sheet = resolve_assets(
            cue_sheet,
            ctx.library,
            ctx.generators if needs_generator else {},
            project.root,
            ctx.cache,
            max_new=config.sound.max_new_generated,
        )
        _publish(build / "cues.json", cue_sheet)
        (build / "CREDITS.md").write_text(
            credits_markdown(config.project.title, cue_sheet), encoding="utf-8"
        )
        counts = {
            t: sum(1 for c in cue_sheet.cues if c.type is t)
            for t in {c.type for c in cue_sheet.cues}
        }
        summary = ", ".join(f"{n} {t.value}" for t, n in sorted(counts.items())) or "no cues"
        ctx.report(f"score: {summary} ({style.name.value})")
        return {"cue_sheet": cue_sheet, "completed": [Stage.SCORE]}

    def render(state: ProjectState) -> StateUpdate:
        """Speak every line, reusing cached audio."""
        script = _need(state.script, "script")

        def progress(index: int, total: int, reused: bool) -> None:
            if not reused and (index == total or index % 10 == 0):
                ctx.report(f"render: line {index}/{total}")

        renders, stats = render_script(
            script,
            _need(state.casting, "casting"),
            ctx.voice,
            ctx.cache,
            project.root,
            speed=config.render.speed,
            on_line=progress,
        )
        ctx.report(f"render: {stats.rendered} new, {stats.reused} from cache")
        return {"renders": renders, "completed": [Stage.RENDER]}

    def mix_stage(state: ProjectState) -> StateUpdate:
        """Join the lines with pauses and master the MP3."""
        script = _need(state.script, "script")
        chapter = _need(state.source, "source").chapters[0]
        result, reused = mix(
            state.renders,
            pauses(script, chapter, config.mix),
            config.mix,
            project.root,
            build,
            project.slug,
            script=script,
            cue_sheet=state.cue_sheet,
            sound_level_db=ctx.style.level_db,
        )
        ctx.report(f"mix: {result.mp3}" + (" (unchanged)" if reused else ""))
        return {"mix": result, "completed": [Stage.MIX]}

    def review_stage(state: ProjectState) -> StateUpdate:
        """Check the result and list what a person should listen to."""
        result = _need(state.mix, "mix")
        report = review(
            _need(state.script, "script"),
            _need(state.source, "source").chapters[0],
            _need(state.casting, "casting"),
            project.root / result.mp3,
            config.mix,
            mix=result,
            cue_sheet=state.cue_sheet,
        )
        _publish(build / "review.json", report)
        return {"review": report, "completed": [Stage.REVIEW]}

    return {
        Stage.INGEST: ingest,
        Stage.ADAPT_FICTION: adapt_fiction,
        Stage.ADAPT_NONFICTION: adapt_nonfiction,
        Stage.SEGMENT_SCENES: segment_scenes,
        Stage.TONE: tone,
        Stage.CAST: cast,
        Stage.RENDER: render,
        Stage.SCORE: score,
        Stage.MIX: mix_stage,
        Stage.REVIEW: review_stage,
    }
