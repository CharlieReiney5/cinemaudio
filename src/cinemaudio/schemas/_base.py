from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Id = Annotated[
    str,
    Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
        max_length=64,
        description="Stable identifier: letters, digits, '_', '.', '-'.",
    ),
]
"""Ids end up in file names, logs and cue anchors, so they stay plain."""

Tag = Annotated[str, Field(min_length=1, max_length=40)]


class StrictModel(BaseModel):
    """Base for every contract model.

    ``extra="forbid"`` turns a typo in a hand-edited JSON file into a clear error
    instead of a silently ignored field. ``frozen=True`` means stages hand each
    other values, never shared mutable objects; use ``model_copy(update=...)``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


def duplicates(ids: list[str]) -> list[str]:
    """Return ids that appear more than once, in first-seen order."""
    seen: set[str] = set()
    dupes: dict[str, None] = {}
    for item in ids:
        if item in seen:
            dupes[item] = None
        seen.add(item)
    return list(dupes)
