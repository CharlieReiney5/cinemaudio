"""Command-line entry point.

``cinemaudio init`` writes a project file, ``cinemaudio run`` turns it into audio,
``cinemaudio credits`` lists every sound used and its license (SND-6), and
``cinemaudio keys`` saves API keys in the OS keychain (PRV-4, PRV-8). Every error a
user can cause is printed as one line, with any API key scrubbed out (PRV-9). Any
other failure (a provider SDK's HTTP error, or a bug) prints its traceback, scrubbed
the same way, because an SDK error can echo request details.
"""

import argparse
import getpass
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from pydantic import ValidationError

from cinemaudio import __version__
from cinemaudio.agents.loop import AgentError
from cinemaudio.audio import AudioError
from cinemaudio.casting import CastingError
from cinemaudio.config import ConfigError, Project, write_template
from cinemaudio.ingest import IngestError
from cinemaudio.keys import KeyInputError, KeySource, KeyStore, MissingKeyError, env_var
from cinemaudio.pipeline.context import RunContext
from cinemaudio.pipeline.run import RunOutcome, run_project
from cinemaudio.pipeline.stages import StageError
from cinemaudio.providers import ProviderError
from cinemaudio.schemas import CueSheet
from cinemaudio.sound.credits import credits_markdown
from cinemaudio.sound.library import LibraryError
from cinemaudio.sound.style import StyleName

USER_ERRORS = (
    AgentError,
    AudioError,
    CastingError,
    ConfigError,
    IngestError,
    LibraryError,
    MissingKeyError,
    ProviderError,
    StageError,
    KeyInputError,
)
"""Errors that mean "fix your project or setup", not "cinemaudio has a bug"."""


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="cinemaudio",
        description="Turn text into cinematic, multi-voice audio.",
    )
    parser.add_argument("--version", action="version", version=f"cinemaudio {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    init = commands.add_parser("init", help="create a project file")
    init.add_argument("project", type=Path, help="project folder (created if missing)")
    init.add_argument("--source", type=Path, required=True, help="the text file to adapt")
    init.add_argument("--title", help="title for the script (default: the file name)")

    run = commands.add_parser("run", help="turn a project into audio, resuming a failed run")
    run.add_argument("project", type=Path, nargs="?", default=Path(), help="project folder")
    run.add_argument(
        "--fresh",
        action="store_true",
        help="start over instead of resuming, and ask the sound director model again "
        "for scenes that fell back to the rules",
    )
    run.add_argument("--voice", help="voice provider for this run, e.g. 'fake' for a dry run")
    run.add_argument(
        "--sound",
        choices=[s.value for s in StyleName],
        help="sound style for this run; 'off' gives plain narration to compare against",
    )

    credits = commands.add_parser("credits", help="list every sound used and its license")
    credits.add_argument("project", type=Path, nargs="?", default=Path(), help="project folder")

    keys = commands.add_parser("keys", help="manage API keys")
    key_commands = keys.add_subparsers(dest="keys_command", metavar="ACTION", required=True)
    key_set = key_commands.add_parser("set", help="save a key in the OS keychain")
    key_set.add_argument("provider", help="e.g. anthropic, openai, elevenlabs")
    key_set.add_argument("--stdin", action="store_true", help="read the key from stdin")
    key_commands.add_parser("list", help="show which providers have a key, and where from")
    key_remove = key_commands.add_parser("remove", help="delete a saved key")
    key_remove.add_argument("provider")
    return parser


def main(argv: Sequence[str] | None = None, *, keys: KeyStore | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    store = keys if keys is not None else KeyStore()
    commands: dict[str, Callable[[argparse.Namespace, KeyStore], int]] = {
        "init": _init,
        "run": _run,
        "credits": _credits,
        "keys": _keys,
    }
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return commands[args.command](args, store)
    except USER_ERRORS as exc:
        _error(store.redact(str(exc)))
        return 1
    except KeyboardInterrupt:
        _error("stopped; run the same command again to resume")
        return 130
    except Exception:
        print(store.redact(traceback.format_exc()), end="", file=sys.stderr)
        return 1


def _error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _progress(message: str) -> None:
    print(f"  {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- init


def _init(args: argparse.Namespace, keys: KeyStore) -> int:
    source: Path = args.source
    if not source.is_file():
        raise ConfigError(f"source file not found: {source}")
    title = args.title or source.stem.replace("-", " ").replace("_", " ").title()
    path = write_template(args.project, title=title, source=source)
    print(f"Created {path}. Add your characters to [cast], then run `cinemaudio run`.")
    return 0


# ---------------------------------------------------------------- run


def _run(args: argparse.Namespace, keys: KeyStore) -> int:
    project = Project.load(args.project)
    if args.voice:
        providers = project.config.providers.model_copy(update={"voice": args.voice})
        project = replace(
            project, config=project.config.model_copy(update={"providers": providers})
        )
    style = StyleName(args.sound) if args.sound else None
    ctx = RunContext(project, keys=keys, report=_progress, style_override=style)
    print(f"Adapting {project.config.project.title!r}", file=sys.stderr)
    try:
        outcome = run_project(ctx, fresh=args.fresh)
    except Exception:  # every finished stage is checkpointed, whatever went wrong
        _progress("progress is saved; fix the problem and run again to resume")
        raise
    _summarize(outcome, project)
    return 0 if outcome.state.review is None or outcome.state.review.passed else 2


def _summarize(outcome: RunOutcome, project: Project) -> None:
    state = outcome.state
    if state.mix is None or state.casting is None or state.review is None:
        return
    seconds = state.mix.duration_ms / 1000
    voices = sorted({a.voice for a in state.casting.voices.values()})
    report = state.review
    print(f"\n{project.root / state.mix.mp3}")
    print(f"  {seconds:.1f} s, {len(voices)} voices ({', '.join(voices)})")
    print(f"  {report.integrated_lufs:.1f} LUFS, true peak {report.true_peak_db:.1f} dBTP")
    if state.mix.cues:
        print(f"  {state.mix.cues} sound cues; credits in {project.build_dir / 'CREDITS.md'}")
    for check in report.checks:
        print(f"  {'ok ' if check.passed else 'FAIL'} {check.name}: {check.detail}")
    if report.needs_review:
        print(f"  listen to {len(report.needs_review)} line(s) whose speaker was a guess:")
        for line in report.needs_review:
            print(f"    {line}")


# ---------------------------------------------------------------- credits


def _credits(args: argparse.Namespace, keys: KeyStore) -> int:
    project = Project.load(args.project)
    path = project.build_dir / "cues.json"
    if not path.is_file():
        raise ConfigError(f"no cue sheet yet at {path}; run `cinemaudio run` first")
    try:
        cue_sheet = CueSheet.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ConfigError(
            f"{path} isn't a valid cue sheet ({exc.error_count()} problem(s)); "
            "fix it or run `cinemaudio run` again"
        ) from None
    print(credits_markdown(project.config.project.title, cue_sheet), end="")
    return 0


# ---------------------------------------------------------------- keys


def _keys(args: argparse.Namespace, keys: KeyStore) -> int:
    if args.keys_command == "set":
        if args.stdin:
            key = sys.stdin.readline()
        else:
            key = getpass.getpass(f"Paste your {args.provider} API key (input is hidden): ")
        result = keys.set(args.provider, key)
        where = "your OS keychain" if result.source is KeySource.KEYCHAIN else "the key file"
        print(f"Saved the {args.provider} key in {where}.")
        if result.warning:
            print(f"warning: {result.warning}", file=sys.stderr)
        return 0
    if args.keys_command == "list":
        for provider in keys.providers():
            source = keys.info(provider).source
            print(f"{provider:<12} {source.value if source else 'not set'}")
        return 0
    removed = keys.remove(args.provider)
    if removed:
        print(f"Removed the {args.provider} key from {' and '.join(s.value for s in removed)}.")
    else:
        print(f"No saved {args.provider} key.")
    still = keys.info(args.provider).source
    if still in (KeySource.ENV, KeySource.DOTENV):
        print(f"note: {env_var(args.provider)} is still set in your {still.value}.")
    return 0
