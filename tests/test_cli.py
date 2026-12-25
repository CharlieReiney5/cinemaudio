import getpass
import io
import subprocess
import sys
from pathlib import Path

import pytest

from cinemaudio import __version__
from cinemaudio.cli import main
from cinemaudio.config import Project
from cinemaudio.keys import KeyStore

type CaptureFixture = pytest.CaptureFixture[str]


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"cinemaudio {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str], keys: KeyStore) -> None:
    assert main([], keys=keys) == 0
    assert "usage: cinemaudio" in capsys.readouterr().out


def test_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cinemaudio", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.startswith("cinemaudio ")


# ---------------------------------------------------------------- init


def test_init_writes_a_project(tmp_path: Path, keys: KeyStore, capsys: CaptureFixture) -> None:
    source = tmp_path / "my-short_story.txt"
    source.write_text("Once upon a time.")
    assert main(["init", str(tmp_path / "proj"), "--source", str(source)], keys=keys) == 0
    assert Project.load(tmp_path / "proj").config.project.title == "My Short Story"
    assert "cinemaudio run" in capsys.readouterr().out
    assert main(["init", str(tmp_path / "proj"), "--source", str(source)], keys=keys) == 1
    assert "already exists" in capsys.readouterr().err


def test_init_needs_a_real_source(tmp_path: Path, keys: KeyStore, capsys: CaptureFixture) -> None:
    assert main(["init", str(tmp_path), "--source", "nope.txt"], keys=keys) == 1
    assert "source file not found" in capsys.readouterr().err


# ---------------------------------------------------------------- run


@pytest.mark.usefixtures("needs_ffmpeg")
def test_run_prints_the_result(project_dir: Path, keys: KeyStore, capsys: CaptureFixture) -> None:
    assert main(["run", str(project_dir)], keys=keys) == 0
    out = capsys.readouterr()
    assert "a-scandal-in-bohemia.mp3" in out.out
    assert "3 voices (bm_daniel, bm_george, bm_lewis)" in out.out
    assert "listen to 8 line(s)" in out.out
    assert "render: 33 new" in out.err
    assert "4 sound cues; credits in" in out.out

    assert main(["credits", str(project_dir)], keys=keys) == 0
    credits = capsys.readouterr().out
    assert credits.startswith("# Sound credits: A Scandal in Bohemia")
    assert "License: CC0-1.0" in credits


@pytest.mark.usefixtures("needs_ffmpeg")
def test_run_without_sound(project_dir: Path, keys: KeyStore, capsys: CaptureFixture) -> None:
    assert main(["credits", str(project_dir)], keys=keys) == 1
    assert "run `cinemaudio run` first" in capsys.readouterr().err
    assert main(["run", str(project_dir), "--sound", "off"], keys=keys) == 0
    assert "sound cues" not in capsys.readouterr().out
    assert main(["credits", str(project_dir)], keys=keys) == 0
    assert "No music or sound effects are used." in capsys.readouterr().out
    (project_dir / "build" / "cues.json").write_text('{"cues": [{"id": 1}]}', encoding="utf-8")
    assert main(["credits", str(project_dir)], keys=keys) == 1
    assert "isn't a valid cue sheet" in capsys.readouterr().err


def test_run_override_and_errors(project_dir: Path, keys: KeyStore, capsys: CaptureFixture) -> None:
    assert main(["run", str(project_dir), "--voice", "nope"], keys=keys) == 1
    err = capsys.readouterr().err
    assert "error: unknown voice provider 'nope'" in err
    assert "run again to resume" in err
    assert main(["run", str(project_dir.parent / "missing")], keys=keys) == 1
    assert "cinemaudio init" in capsys.readouterr().err


def test_errors_never_print_keys(project_dir: Path, keys: KeyStore, capsys: CaptureFixture) -> None:
    keys.set("anthropic", "sk-ant-LEAKY")
    keys.require("anthropic")
    config = project_dir / "cinemaudio.toml"
    config.write_text(config.read_text().replace("[source]", "[source]\n# sk-ant-LEAKY"))
    config.write_text(config.read_text().replace('path = "', 'path = "sk-ant-LEAKY/'))
    assert main(["run", str(project_dir)], keys=keys) == 1
    err = capsys.readouterr().err
    assert "sk-ant-LEAKY" not in err
    assert "[redacted]" in err


# ---------------------------------------------------------------- keys


def test_keys_set_list_remove(
    keys: KeyStore, capsys: CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-from-stdin\n"))
    assert main(["keys", "set", "openai", "--stdin"], keys=keys) == 0
    assert "Saved the openai key in your OS keychain." in capsys.readouterr().out

    monkeypatch.setattr(getpass, "getpass", lambda prompt: "sk-typed")
    assert main(["keys", "set", "anthropic"], keys=keys) == 0
    assert keys.get("anthropic") == "sk-typed"

    assert main(["keys", "list"], keys=keys) == 0
    listing = capsys.readouterr().out
    assert "openai       keychain" in listing
    assert "elevenlabs   not set" in listing
    assert "sk-" not in listing

    assert main(["keys", "remove", "openai"], keys=keys) == 0
    assert "Removed the openai key from keychain." in capsys.readouterr().out
    assert main(["keys", "remove", "openai"], keys=keys) == 0
    assert "No saved openai key." in capsys.readouterr().out


def test_keys_file_fallback_and_env_note(
    keys: KeyStore, capsys: CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys.keyring = None
    keys.environ = {"OPENAI_API_KEY": "from-env"}
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-file\n"))
    assert main(["keys", "set", "openai", "--stdin"], keys=keys) == 0
    out = capsys.readouterr()
    assert "the key file" in out.out
    assert "warning: no system keychain" in out.err
    assert main(["keys", "remove", "openai"], keys=keys) == 0
    assert "OPENAI_API_KEY is still set in your environment" in capsys.readouterr().out


def test_keys_rejects_bad_input(
    keys: KeyStore, capsys: CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert main(["keys", "set", "openai", "--stdin"], keys=keys) == 1
    assert capsys.readouterr().err == "error: the key is empty\n"
    assert main(["keys", "remove", "OpenAI"], keys=keys) == 1
    assert "error: invalid provider name 'OpenAI'" in capsys.readouterr().err


def test_unexpected_errors_are_scrubbed_too(
    project_dir: Path, keys: KeyStore, capsys: CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRV-9: a provider SDK's own error (not one of ours) can echo the key it was given."""
    keys.set("anthropic", "sk-ant-LEAKY")

    def provider_failure(ctx: object, *, fresh: bool) -> None:
        key = keys.require("anthropic")
        raise RuntimeError(f"401 Unauthorized: invalid x-api-key {key}")

    monkeypatch.setattr("cinemaudio.cli.run_project", provider_failure)
    assert main(["run", str(project_dir)], keys=keys) == 1
    err = capsys.readouterr().err
    assert "sk-ant-LEAKY" not in err
    assert "RuntimeError: 401 Unauthorized: invalid x-api-key [redacted]" in err
    assert "run again to resume" in err
