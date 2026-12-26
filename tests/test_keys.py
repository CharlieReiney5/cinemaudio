import os
import stat
from io import TextIOWrapper
from pathlib import Path
from typing import IO, Any

import pytest

from cinemaudio.keys import (
    REDACTED,
    KeySource,
    KeyStore,
    MissingKeyError,
    env_var,
    parse_dotenv,
)
from cinemaudio.testing import MemoryKeyring


def test_env_var_names() -> None:
    assert env_var("elevenlabs") == "ELEVENLABS_API_KEY"
    assert env_var("my-tts") == "MY_TTS_API_KEY"


def test_parse_dotenv() -> None:
    text = "# comment\nexport A_API_KEY='one'\nB_API_KEY = \"two\"\n\nbroken\nC=three"
    assert parse_dotenv(text) == {"A_API_KEY": "one", "B_API_KEY": "two", "C": "three"}


def test_parse_dotenv_drops_trailing_comments() -> None:
    text = (
        "A_API_KEY=sk-a  # work account\n"
        "B_API_KEY='sk-b' # personal\n"
        'C_API_KEY="sk-c#not-a-comment"\n'
        "D_API_KEY=sk-d#part-of-the-key\n"
        "E_API_KEY=\n"
    )
    assert parse_dotenv(text) == {
        "A_API_KEY": "sk-a",
        "B_API_KEY": "sk-b",
        "C_API_KEY": "sk-c#not-a-comment",
        "D_API_KEY": "sk-d#part-of-the-key",
        "E_API_KEY": "",
    }


def test_lookup_order(tmp_path: Path, keyring: MemoryKeyring) -> None:
    file_store = KeyStore(
        environ={}, dotenv_path=None, keyring=None, credentials_path=tmp_path / "c.toml"
    )
    file_store.set("openai", "from-file")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-dotenv\n")
    keyring.set_password("cinemaudio", "openai", "from-keychain")

    def store(environ: dict[str, str], dotenv: bool) -> KeyStore:
        return KeyStore(
            environ=environ,
            dotenv_path=tmp_path / ".env" if dotenv else None,
            keyring=keyring,
            credentials_path=tmp_path / "c.toml",
        )

    assert store({"OPENAI_API_KEY": "from-env"}, True).info("openai").source is KeySource.ENV
    assert store({}, True).get("openai") == "from-dotenv"
    assert store({}, False).get("openai") == "from-keychain"
    del keyring.saved[("cinemaudio", "openai")]
    assert store({}, False).info("openai").source is KeySource.FILE


def test_set_uses_keychain_and_clears_file_copy(keys: KeyStore, keyring: MemoryKeyring) -> None:
    keys.keyring = None
    assert keys.set("anthropic", "old").source is KeySource.FILE
    keys.keyring = keyring
    result = keys.set("anthropic", "  sk-new  ")
    assert result == type(result)(KeySource.KEYCHAIN)
    assert keyring.saved[("cinemaudio", "anthropic")] == "sk-new"
    assert "anthropic" not in keys.credentials_path.read_text()


def test_file_fallback_is_owner_only(keys: KeyStore) -> None:
    keys.keyring = None
    result = keys.set("elevenlabs", 'tricky"key\\with=stuff')
    assert result.source is KeySource.FILE
    assert result.warning is not None
    assert "no system keychain" in result.warning
    mode = stat.S_IMODE(keys.credentials_path.stat().st_mode)
    assert mode == 0o600
    assert keys.get("elevenlabs") == 'tricky"key\\with=stuff'


def test_keychain_error_falls_back_to_file(keys: KeyStore) -> None:
    class Locked(MemoryKeyring):
        def set_password(self, service: str, username: str, password: str) -> None:
            raise RuntimeError("locked")

        def get_password(self, service: str, username: str) -> str | None:
            raise RuntimeError("locked")

    keys.keyring = Locked()
    result = keys.set("openai", "sk-1")
    assert result.source is KeySource.FILE
    assert result.warning is not None
    assert "RuntimeError" in result.warning
    assert keys.get("openai") == "sk-1"


def test_remove_everywhere_but_env(keys: KeyStore, keyring: MemoryKeyring) -> None:
    keyring.set_password("cinemaudio", "openai", "a")
    keys.keyring = None
    keys.set("openai", "b")
    keys.keyring = keyring
    assert keys.remove("openai") == [KeySource.KEYCHAIN, KeySource.FILE]
    assert keys.remove("openai") == []
    assert keys.get("openai") is None


def test_require_and_redact(keys: KeyStore) -> None:
    with pytest.raises(MissingKeyError, match="cinemaudio keys set anthropic"):
        keys.require("anthropic")
    keys.set("anthropic", "sk-ant-secret")
    secret = keys.require("anthropic")
    assert keys.redact(f"bad key {secret}!") == f"bad key {REDACTED}!"
    assert keys.redact("nothing to hide") == "nothing to hide"


def test_bad_names_and_empty_keys(keys: KeyStore) -> None:
    with pytest.raises(ValueError, match="invalid provider name"):
        keys.get("../etc")
    with pytest.raises(ValueError, match="empty"):
        keys.set("openai", "   ")


def test_providers_lists_known_and_saved(keys: KeyStore) -> None:
    keys.keyring = None
    keys.set("custom-tts", "k")
    assert keys.providers() == [
        "anthropic", "custom-tts", "deepseek", "elevenlabs", "kimi", "openai",
        "openai_compatible", "openrouter", "qwen",
    ]  # fmt: skip


def test_repr_never_shows_environment_keys(tmp_path: Path) -> None:
    """PRV-9: a store (or a run context holding one) in a traceback or log hides env keys."""
    secret = "sk-env-SECRET-0123456789"
    store = KeyStore(
        environ={"OPENAI_API_KEY": secret},
        dotenv_path=None,
        keyring=None,
        credentials_path=tmp_path / "c.toml",
    )
    assert store.get("openai") == secret
    assert secret not in repr(store)
    assert secret not in str(store)


def test_key_file_is_never_world_readable_while_written(
    keys: KeyStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loose, pre-existing file must not hold the new key even for a moment (PRV-4)."""
    keys.keyring = None
    keys.credentials_path.parent.mkdir(parents=True)
    keys.credentials_path.write_text("[keys]\n")
    keys.credentials_path.chmod(0o644)
    modes: list[int] = []
    real_fdopen = os.fdopen

    def spy(fd: int, mode: str, encoding: str) -> IO[Any]:
        modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return real_fdopen(fd, mode, encoding=encoding)

    monkeypatch.setattr(os, "fdopen", spy)
    keys.set("openai", "sk-1")
    assert modes == [0o600]
    assert stat.S_IMODE(keys.credentials_path.stat().st_mode) == 0o600


def test_failed_key_file_write_keeps_the_saved_keys(
    keys: KeyStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys.keyring = None
    keys.set("openai", "sk-1")
    real_fdopen = os.fdopen

    class DiskFull(OSError):
        pass

    class FullDisk(TextIOWrapper):
        def write(self, _: str) -> int:
            raise DiskFull("no space left")

    def failing(fd: int, mode: str, encoding: str) -> TextIOWrapper:
        return FullDisk(real_fdopen(fd, mode.replace("w", "wb")), encoding=encoding)

    monkeypatch.setattr(os, "fdopen", failing)
    with pytest.raises(DiskFull):
        keys.set("anthropic", "sk-2")
    monkeypatch.undo()
    assert keys.get("openai") == "sk-1"
    assert [p.name for p in keys.credentials_path.parent.iterdir()] == ["credentials.toml"]
