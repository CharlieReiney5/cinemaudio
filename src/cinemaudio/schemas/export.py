"""Write the JSON Schemas for the on-disk formats.

The generated files in ``docs/schemas/`` are the reviewable contract; a test fails if
they drift from the models. Regenerate with ``python -m cinemaudio.schemas.export``.
"""

import json
import sys
from pathlib import Path

from pydantic import BaseModel

from cinemaudio.schemas.cues import CueSheet
from cinemaudio.schemas.music import MusicPlan
from cinemaudio.schemas.script import Script

SCHEMAS: dict[str, type[BaseModel]] = {
    "script.schema.json": Script,
    "cue-sheet.schema.json": CueSheet,
    "music-plan.schema.json": MusicPlan,
}


def render(model: type[BaseModel]) -> str:
    """Return the model's JSON Schema as stable, pretty-printed text."""
    return json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"


def write_all(directory: Path) -> list[Path]:
    """Write every schema file into ``directory`` and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, model in SCHEMAS.items():
        path = directory / filename
        path.write_text(render(model), encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/schemas")
    for path in write_all(target):
        print(path)
