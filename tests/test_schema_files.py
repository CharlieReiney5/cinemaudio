from pathlib import Path

import pytest

from cinemaudio.schemas.export import SCHEMAS, render, write_all

SCHEMA_DIR = Path(__file__).parents[1] / "docs" / "schemas"


@pytest.mark.parametrize(("filename", "model"), SCHEMAS.items())
def test_committed_schema_matches_models(filename: str, model: type) -> None:
    committed = (SCHEMA_DIR / filename).read_text(encoding="utf-8")
    assert committed == render(model), (
        f"docs/schemas/{filename} is out of date; run python -m cinemaudio.schemas.export"
    )


def test_write_all(tmp_path: Path) -> None:
    written = write_all(tmp_path / "out")
    assert sorted(p.name for p in written) == sorted(SCHEMAS)
