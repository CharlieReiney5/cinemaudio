"""Content-hash caching (PIPE-3).

A stage's output is stored under the SHA-256 of everything that produced it: the
inputs, the settings and a version string for the code. A rerun that hashes to the
same key reuses the file; change any input and the key changes, so only that piece
is redone. Nothing is ever invalidated by hand, and nothing secret goes into a key.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python


def content_key(*parts: Any) -> str:
    """Return a stable hex digest of ``parts`` (models, dicts, strings, numbers, paths)."""
    payload = json.dumps(
        to_jsonable_python(list(parts)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so readers never see a half-written file.

    A crash mid-write leaves the old file (or nothing), which is what lets a failed
    run resume and trust whatever it finds in the cache.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class ContentCache:
    """A folder of files named by content key, one subfolder per kind of output."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, kind: str, key: str, suffix: str) -> Path:
        """Where the output for ``key`` lives (it may not exist yet)."""
        return self.root / kind / f"{key}{suffix}"

    def load_model[M: BaseModel](self, kind: str, key: str, model: type[M]) -> M | None:
        """Return the cached model for ``key``, or ``None`` on a miss.

        An entry that no longer validates (written by an older cinemaudio whose
        format has since changed, or damaged on disk) is a miss too: it is rebuilt
        and overwritten, instead of failing every run until someone deletes it.
        """
        path = self.path(kind, key, ".json")
        try:
            return model.model_validate_json(path.read_bytes())
        except (OSError, ValidationError):
            return None

    def save_model(self, kind: str, key: str, value: BaseModel) -> Path:
        """Store ``value`` under ``key`` and return its path."""
        path = self.path(kind, key, ".json")
        write_atomic(path, value.model_dump_json(indent=2).encode("utf-8"))
        return path
