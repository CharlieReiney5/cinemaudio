"""`audiobook` command-line interface."""

# NB: no `from __future__ import annotations` here - Typer inspects the
# annotations at runtime, so keep them plain (Optional, not `X | None`).

import shutil
from pathlib import Path

import typer

from audiobook import checks, config, pipeline, rights
from audiobook.tts import get_provider

app = typer.Typer(
    help="Agentic Audiobook Studio - turn a plain-text file into an audiobook (Phase 0: Kokoro, single voice).",
    no_args_is_help=True,
    add_completion=False,
)


def _load_book(file: Path) -> pipeline.Book:
    if not file.is_file():
        typer.echo(f"Error: {file} is not a file.", err=True)
        raise typer.Exit(2)
    try:
        return pipeline.prepare_book(file)
    except (UnicodeDecodeError, ValueError) as exc:
        typer.echo(f"Error: could not read {file}: {exc}", err=True)
        raise typer.Exit(2)


@app.command()
def init() -> None:
    """Check the environment (Python, uv, ffmpeg, espeak-ng, Kokoro, API key)."""
    typer.echo("Checking environment (importing Kokoro can take a few seconds)...\n")
    results = checks.run_checks()
    typer.echo(checks.format_report(results))
    if checks.all_required_ok(results):
        typer.echo("\nAll required checks passed.")
    else:
        typer.echo("\nSome required checks failed - apply the fixes above and re-run `audiobook init`.")
        raise typer.Exit(1)


@app.command()
def estimate(
    file: Path = typer.Argument(..., help="Plain-text (.txt) file."),
    speed: float = typer.Option(1.0, help="Speaking speed the estimate assumes."),
) -> None:
    """Parse, clean and chunk a file; print size, duration and cost. No TTS."""
    book = _load_book(file)
    typer.echo(pipeline.format_estimate(book, pipeline.estimate(book, speed)))


@app.command()
def produce(
    file: Path = typer.Argument(..., help="Plain-text (.txt) file."),
    voice: str = typer.Option(config.DEFAULT_VOICE, help="Kokoro voice ID (af_/am_ = American, bf_/bm_ = British)."),
    speed: float = typer.Option(1.0, min=0.5, max=2.0, help="Speaking speed."),
    out_dir: Path = typer.Option(Path("projects"), help="Parent folder for project directories."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the rights and proceed prompts (the rights confirmation is still logged)."),
) -> None:
    """Narrate a text file with Kokoro and write projects/<name>/out/<name>.mp3."""
    try:
        config.lang_code_for_voice(voice)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2)

    book = _load_book(file)
    project = pipeline.Project(out_dir / book.slug)
    project.create()
    pipeline.write_text_artifacts(book, project)

    # 1. Rights confirmation (once per document hash, always logged).
    digest = rights.sha256_file(file)
    if not rights.already_confirmed(project.rights_path, digest):
        if yes:
            method = "--yes flag"
        else:
            typer.echo(rights.RIGHTS_STATEMENT)
            answer = typer.prompt("Type 'yes' to confirm", default="", show_default=False)
            if answer.strip().lower() != "yes":
                typer.echo("Rights not confirmed - nothing was produced.", err=True)
                raise typer.Exit(1)
            method = "typed yes"
        rights.record_confirmation(project.rights_path, file, digest, method)
        typer.echo(f"Rights confirmation logged to {project.rights_path}")

    # 2. Estimate + proceed gate.
    typer.echo("")
    typer.echo(pipeline.format_estimate(book, pipeline.estimate(book, speed)))
    typer.echo(f"Voice:      {voice} @ {speed:g}x")
    typer.echo(f"Project:    {project.root}\n")
    if not yes and not typer.confirm("Proceed?", default=False):
        raise typer.Exit(1)

    # Fail before hours of synthesis rather than at the final encode.
    if not shutil.which("ffmpeg"):
        typer.echo("Error: ffmpeg not found. Fix: brew install ffmpeg", err=True)
        raise typer.Exit(1)

    # 3. Synthesize (resumable), 4. assemble + encode.
    provider = get_provider("kokoro")
    stats = pipeline.synthesize(book, project, provider, voice, speed, log=typer.echo)
    typer.echo("\nAssembling and encoding MP3 (loudness-normalized to "
               f"{config.LOUDNESS_LUFS} LUFS)...")
    try:
        result = pipeline.render(book, project, provider.sample_rate)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)

    typer.echo("\nDone.")
    typer.echo(f"  Characters synthesized: {stats.synthesized_chars:,} "
               f"({stats.synthesized_chunks} new clips, {stats.cached_chunks} reused)")
    typer.echo(f"  Total characters:       {book.char_count:,}")
    typer.echo(f"  Duration:               {pipeline.format_duration(result.duration_seconds)}")
    typer.echo(f"  Output:                 {result.mp3_path}")
    typer.echo(f"  Chapters:               ID3 chapter markers + {result.chapters_txt_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
