"""Automated review (OUT-2): checks the finished render and lists what needs a human.

Phase 1 checks that the script is verbatim, that the MP3 hits the loudness target
and stays under the true-peak ceiling, and that each character kept one voice. It
also lists low-confidence speaker attributions for a person to listen to (FIC-3).
"""

from pathlib import Path

from pydantic import Field

from cinemaudio.audio import Loudness, measure
from cinemaudio.casting import Casting
from cinemaudio.config import MixSection
from cinemaudio.fiction.adapt import needs_review, verbatim_problems
from cinemaudio.ingest import SourceChapter
from cinemaudio.schemas import Script
from cinemaudio.schemas._base import StrictModel

LOUDNESS_TOLERANCE_LU = 1.0
PEAK_TOLERANCE_DB = 0.1


class Check(StrictModel):
    """One pass/fail check with a short explanation."""

    name: str
    passed: bool
    detail: str


class ReviewReport(StrictModel):
    """Every check, plus lines worth a listen."""

    checks: list[Check]
    needs_review: list[str] = Field(default_factory=list)
    integrated_lufs: float | None = None
    true_peak_db: float | None = None

    @property
    def passed(self) -> bool:
        """True when every check passed."""
        return all(check.passed for check in self.checks)


def review(
    script: Script, chapter: SourceChapter, casting: Casting, mp3: Path, settings: MixSection
) -> ReviewReport:
    """Run the Phase 1 checks on a finished render."""
    problems = verbatim_problems(script, chapter)
    loudness = measure(mp3, target_lufs=settings.target_lufs, true_peak_db=settings.true_peak_db)
    checks = [
        Check(
            name="verbatim",
            passed=not problems,
            detail="every word of the source, in order" if not problems else "; ".join(problems),
        ),
        _loudness_check(loudness, settings),
        _peak_check(loudness, settings),
        _voice_check(script, casting),
    ]
    return ReviewReport(
        checks=checks,
        needs_review=needs_review(script),
        integrated_lufs=loudness.integrated_lufs,
        true_peak_db=loudness.true_peak_db,
    )


def _loudness_check(loudness: Loudness, settings: MixSection) -> Check:
    off_by = loudness.integrated_lufs - settings.target_lufs
    return Check(
        name="loudness",
        passed=abs(off_by) <= LOUDNESS_TOLERANCE_LU,
        detail=f"{loudness.integrated_lufs:.1f} LUFS (target {settings.target_lufs:.1f})",
    )


def _peak_check(loudness: Loudness, settings: MixSection) -> Check:
    return Check(
        name="true peak",
        passed=loudness.true_peak_db <= settings.true_peak_db + PEAK_TOLERANCE_DB,
        detail=f"{loudness.true_peak_db:.1f} dBTP (ceiling {settings.true_peak_db:.1f})",
    )


def _voice_check(script: Script, casting: Casting) -> Check:
    missing = sorted({line.speaker for line in script.lines()} - set(casting.voices))
    return Check(
        name="voice consistency",
        passed=not missing,
        detail="one fixed voice per character" if not missing else f"no voice for {missing}",
    )
