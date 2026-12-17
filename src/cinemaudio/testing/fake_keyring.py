"""An in-memory keychain, so key-store tests never touch the real OS keychain."""


class MemoryKeyring:
    """Implements :class:`~cinemaudio.keys.KeyringLike` with a dict."""

    def __init__(self) -> None:
        self.saved: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        """Return the saved password, or ``None``."""
        return self.saved.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        """Save a password."""
        self.saved[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        """Delete a saved password."""
        del self.saved[(service, username)]
