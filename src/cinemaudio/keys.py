"""Bring-your-own API keys (PRV-4, PRV-8, PRV-9).

Lookup order for a provider such as ``elevenlabs``:

1. the environment variable ``ELEVENLABS_API_KEY``,
2. the same name in a ``.env`` file (a real environment variable wins),
3. the operating system keychain, through ``keyring``,
4. the fallback file ``~/.config/cinemaudio/credentials.toml`` (owner-only, 0600).

Env vars come first so CI and power users always have the last word. Keys are only
ever returned to the provider that asked; every key this store hands out is
remembered so :meth:`KeyStore.redact` can scrub it from error messages.
"""

import os
import re
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic_core import to_json

SERVICE = "cinemaudio"
REDACTED = "[redacted]"
KNOWN_PROVIDERS = (
    "anthropic", "openai", "elevenlabs", "kimi", "deepseek", "openrouter", "qwen",
    "openai_compatible",
)  # fmt: skip
"""Providers with planned paid adapters, always shown by ``cinemaudio keys list``."""

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


class KeySource(StrEnum):
    """Where a key was found."""

    ENV = "environment"
    DOTENV = ".env file"
    KEYCHAIN = "keychain"
    FILE = "credentials file"


class KeyringLike(Protocol):
    """The three ``keyring`` calls we use, so tests can pass an in-memory fake."""

    def get_password(self, service: str, username: str) -> str | None: ...  # noqa: D102
    def set_password(self, service: str, username: str, password: str) -> None: ...  # noqa: D102
    def delete_password(self, service: str, username: str) -> None: ...  # noqa: D102


class MissingKeyError(LookupError):
    """A provider needs a key and none was found anywhere."""


class KeyInputError(ValueError):
    """A provider name or key the user typed can't be used."""


@dataclass(frozen=True, slots=True)
class KeyInfo:
    """Where a provider's key comes from. Never holds the key itself."""

    provider: str
    source: KeySource | None


@dataclass(frozen=True, slots=True)
class SaveResult:
    """Where ``set`` stored a key, plus a warning when it had to use the file."""

    source: KeySource
    warning: str | None = None


def env_var(provider: str) -> str:
    """Name ``provider``'s environment variable: ``elevenlabs`` -> ``ELEVENLABS_API_KEY``."""
    return f"{provider.upper().replace('-', '_')}_API_KEY"


def default_credentials_path() -> Path:
    """``$XDG_CONFIG_HOME/cinemaudio/credentials.toml``, defaulting to ``~/.config``."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "cinemaudio" / "credentials.toml"


def system_keyring() -> KeyringLike | None:
    """Return the OS keychain, or ``None`` when this machine has no usable backend."""
    try:
        import keyring
        from keyring.backends import fail
    except ImportError:  # pragma: no cover - keyring is a core dependency
        return None
    backend = keyring.get_keyring()
    return None if isinstance(backend, fail.Keyring) else backend


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``KEY=value`` lines; ignores blanks, comments and an ``export`` prefix.

    As in python-dotenv, a value may be quoted, and a ``#`` after whitespace starts
    a comment, so ``KEY=sk-123  # work account`` gives ``sk-123``, not a key with
    the comment glued on (which the provider would only reject as invalid).
    """
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.removeprefix("export ").partition("=")
        values[name.strip()] = _dotenv_value(value.strip())
    return values


def _dotenv_value(value: str) -> str:
    if value[:1] in ("'", '"') and (end := value.find(value[0], 1)) > 0:
        return value[1:end]  # anything after the closing quote is a comment
    return re.split(r"\s#", value, maxsplit=1)[0].rstrip()


@dataclass
class KeyStore:
    """Find, save and remove API keys, and scrub them from text."""

    # repr=False: the environment holds every *_API_KEY, and a store's repr can end up
    # in a traceback or log through any object that holds it (PRV-9).
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ, repr=False)
    dotenv_path: Path | None = field(default_factory=lambda: Path(".env"))
    keyring: KeyringLike | None = field(default_factory=system_keyring)
    credentials_path: Path = field(default_factory=default_credentials_path)
    _revealed: set[str] = field(default_factory=set, init=False, repr=False)

    # ---------------------------------------------------------------- lookup

    def get(self, provider: str) -> str | None:
        """Return ``provider``'s key from the first source that has one."""
        found = self._find(_check_name(provider))
        if found is None:
            return None
        key, _ = found
        self._revealed.add(key)
        return key

    def require(self, provider: str) -> str:
        """Like :meth:`get`, but raise a helpful error when there is no key."""
        key = self.get(provider)
        if key is None:
            raise MissingKeyError(
                f"No API key for {provider!r}. Run `cinemaudio keys set {provider}` "
                f"or set {env_var(provider)}."
            )
        return key

    def info(self, provider: str) -> KeyInfo:
        """Say where ``provider``'s key would come from, without returning it."""
        found = self._find(_check_name(provider))
        return KeyInfo(provider, found[1] if found else None)

    def providers(self) -> list[str]:
        """Known providers plus any with a key in the credentials file, sorted."""
        return sorted({*KNOWN_PROVIDERS, *self._read_file()})

    def _find(self, provider: str) -> tuple[str, KeySource] | None:
        name = env_var(provider)
        if value := self.environ.get(name, "").strip():
            return value, KeySource.ENV
        if value := self._read_dotenv().get(name, "").strip():
            return value, KeySource.DOTENV
        if value := (self._keyring_get(provider) or "").strip():
            return value, KeySource.KEYCHAIN
        if value := self._read_file().get(provider, "").strip():
            return value, KeySource.FILE
        return None

    # ---------------------------------------------------------------- changes

    def set(self, provider: str, key: str) -> SaveResult:
        """Save ``key`` in the keychain, or in the owner-only file if there's none."""
        provider, key = _check_name(provider), key.strip()
        if not key:
            raise KeyInputError("the key is empty")
        if self.keyring is not None:
            try:
                self.keyring.set_password(SERVICE, provider, key)
            except Exception as exc:  # keyring backends raise a variety of errors
                warning = f"keychain refused the key ({type(exc).__name__}); saved to file"
            else:
                self._remove_from_file(provider)
                return SaveResult(KeySource.KEYCHAIN)
        else:
            warning = "no system keychain found; saved to file"
        keys = self._read_file()
        keys[provider] = key
        self._write_file(keys)
        return SaveResult(KeySource.FILE, f"{warning} {self.credentials_path} (mode 600)")

    def remove(self, provider: str) -> list[KeySource]:
        """Delete ``provider``'s saved key everywhere we store keys; return where from.

        Environment variables and ``.env`` files are the user's, so they're left alone.
        """
        provider = _check_name(provider)
        removed = []
        if self._keyring_get(provider) is not None and self.keyring is not None:
            self.keyring.delete_password(SERVICE, provider)
            removed.append(KeySource.KEYCHAIN)
        if self._remove_from_file(provider):
            removed.append(KeySource.FILE)
        return removed

    # ---------------------------------------------------------------- hygiene

    def redact(self, text: str) -> str:
        """Replace every key this store has handed out with ``[redacted]`` (PRV-9)."""
        for secret in sorted(self._revealed, key=len, reverse=True):
            text = text.replace(secret, REDACTED)
        return text

    # ---------------------------------------------------------------- storage

    def _keyring_get(self, provider: str) -> str | None:
        if self.keyring is None:
            return None
        try:
            return self.keyring.get_password(SERVICE, provider)
        except Exception:  # a locked or broken keychain shouldn't stop env/file lookup
            return None

    def _read_dotenv(self) -> dict[str, str]:
        if self.dotenv_path is None or not self.dotenv_path.is_file():
            return {}
        return parse_dotenv(self.dotenv_path.read_text(encoding="utf-8"))

    def _read_file(self) -> dict[str, str]:
        path = self.credentials_path
        if not path.is_file():
            return {}
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        keys = data.get("keys", {})
        return {str(k): str(v) for k, v in keys.items()} if isinstance(keys, dict) else {}

    def _write_file(self, keys: Mapping[str, str]) -> None:
        path = self.credentials_path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lines = ["# cinemaudio API keys. Keep this file private (mode 600).", "[keys]"]
        # A JSON string is a valid TOML basic string, escapes included.
        lines += [f"{name} = {to_json(value).decode()}" for name, value in sorted(keys.items())]
        # mkstemp creates the file owner-only (0600) before a byte is written, and the
        # rename swaps it in whole: a key never sits in a looser file that existed
        # already, and a failed write leaves the saved keys as they were.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _remove_from_file(self, provider: str) -> bool:
        keys = self._read_file()
        if keys.pop(provider, None) is None:
            return False
        self._write_file(keys)
        return True


def _check_name(provider: str) -> str:
    if not _NAME.match(provider):
        raise KeyInputError(
            f"invalid provider name {provider!r}: use lowercase letters, digits, - or _"
        )
    return provider
