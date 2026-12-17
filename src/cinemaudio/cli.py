"""Command-line entry point.

Phase 0 only wires up the ``cinemaudio`` command so packaging is real and testable.
The pipeline commands (``init``, ``run``, ``keys`` and the rest) land in Phase 1.
"""

import argparse
from collections.abc import Sequence

from cinemaudio import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="cinemaudio",
        description="Turn text into cinematic, multi-voice audio.",
    )
    parser.add_argument("--version", action="version", version=f"cinemaudio {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
