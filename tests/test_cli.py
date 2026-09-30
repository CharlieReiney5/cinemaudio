from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from audiobook.cli import app

runner = CliRunner()


def test_estimate_command(tmp_path: Path, scandal_snippet: str) -> None:
    src = tmp_path / "snippet.txt"
    src.write_text(scandal_snippet, encoding="utf-8")
    result = runner.invoke(app, ["estimate", str(src)])
    assert result.exit_code == 0, result.output
    assert "Chapters:   2" in result.output
    assert "Kokoro 82M (local)" in result.output and "$0.00" in result.output


def test_produce_refuses_without_rights_confirmation(tmp_path: Path, scandal_snippet: str) -> None:
    src = tmp_path / "snippet.txt"
    src.write_text(scandal_snippet, encoding="utf-8")
    out = tmp_path / "projects"
    result = runner.invoke(app, ["produce", str(src), "--out-dir", str(out)], input="no\n")
    assert result.exit_code == 1
    assert not (out / "snippet" / "rights.json").exists()
    assert not any((out / "snippet" / "clips").iterdir())


def test_produce_rejects_unknown_voice(tmp_path: Path) -> None:
    src = tmp_path / "snippet.txt"
    src.write_text("Hello.", encoding="utf-8")
    result = runner.invoke(app, ["produce", str(src), "--voice", "zz_nobody"])
    assert result.exit_code == 2
