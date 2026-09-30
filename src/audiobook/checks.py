"""Environment checks for `audiobook init`."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass

from audiobook import config


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    required: bool = True


def check_python() -> Check:
    v = sys.version_info[:3]
    lo, hi = config.MIN_PYTHON, config.MAX_PYTHON_EXCLUSIVE
    ok = lo <= v[:2] < hi
    return Check(
        "Python",
        ok,
        f"{v[0]}.{v[1]}.{v[2]} (need >={lo[0]}.{lo[1]},<{hi[0]}.{hi[1]})",
        fix="uv python install 3.12 && uv sync, then use `uv run audiobook ...`",
    )


def check_binary(name: str, brew_pkg: str) -> Check:
    path = shutil.which(name)
    return Check(name, bool(path), path or "not found on PATH", fix=f"brew install {brew_pkg}")


def check_kokoro() -> Check:
    try:
        import kokoro  # noqa: F401  (heavy: imports torch)
    except Exception as exc:  # ImportError, or a broken torch/espeak install
        return Check("kokoro", False, f"import failed: {exc.__class__.__name__}: {exc}", fix="uv sync")
    version = getattr(kokoro, "__version__", "installed")
    return Check("kokoro", True, str(version))


def check_api_key() -> Check:
    # Informational only: no LLM agents until Phase 2.
    is_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return Check(
        "ANTHROPIC_API_KEY",
        is_set,
        "set" if is_set else "not set (not needed until Phase 2)",
        fix="" if is_set else "export ANTHROPIC_API_KEY=... (or copy .env.example to .env) - optional for now",
        required=False,
    )


def run_checks() -> list[Check]:
    return [
        check_python(),
        check_binary("uv", "uv"),
        check_binary("ffmpeg", "ffmpeg"),
        check_binary("espeak-ng", "espeak-ng"),
        check_kokoro(),
        check_api_key(),
    ]


def format_report(checks: list[Check]) -> str:
    rows = []
    for c in checks:
        status = "PASS" if c.ok else ("FAIL" if c.required else "INFO")
        rows.append(f"  {status:<5} {c.name:<18} {c.detail}")
    fixes = [c for c in checks if not c.ok and c.fix]
    if fixes:
        rows.append("")
        rows.append("Fixes:")
        for c in fixes:
            rows.append(f"  {c.name:<18} {c.fix}")
        if any(c.fix.startswith("brew ") for c in fixes) and not shutil.which("brew"):
            rows.append(f"  {'(Homebrew)':<18} brew not found - install it first: https://brew.sh")
    return "\n".join(rows)


def all_required_ok(checks: list[Check]) -> bool:
    return all(c.ok for c in checks if c.required)
