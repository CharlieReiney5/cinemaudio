"""One-time rights confirmation, logged per project with the document hash."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

RIGHTS_STATEMENT = (
    "I confirm that I have the legal right to convert this text into an "
    "audiobook - because I am the copyright holder, I have the copyright "
    "holder's permission, or the work is in the public domain / licensed for "
    "this use."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def already_confirmed(rights_path: Path, file_sha256: str) -> bool:
    """True if this exact document (by hash) was confirmed before."""
    if not rights_path.exists():
        return False
    try:
        record = json.loads(rights_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return record.get("sha256") == file_sha256


def record_confirmation(rights_path: Path, source: Path, file_sha256: str, method: str) -> None:
    record = {
        "confirmed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": str(source.resolve()),
        "sha256": file_sha256,
        "method": method,  # "typed yes" or "--yes flag"
        "statement": RIGHTS_STATEMENT,
    }
    rights_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
