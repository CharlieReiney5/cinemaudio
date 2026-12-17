"""Script LLMs through LangChain's ``init_chat_model``.

One small adapter covers every chat provider LangChain supports: the spec
``anthropic:claude-sonnet-5-5`` picks the provider and model, and the key comes from
the key store. Install the matching integration with an extra, for example
``uv sync --extra anthropic``. Ollama runs locally and needs no key.
"""

from typing import TYPE_CHECKING, Any

from cinemaudio.keys import KeyStore
from cinemaudio.providers.base import SCRIPT_LLMS, ProviderContext, ProviderError

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4.1",
    "ollama": "llama3.1",
}
KEYLESS = frozenset({"ollama"})


class LangChainScriptLLM:
    """A chat model built on demand from a provider name, model and key store."""

    def __init__(self, provider: str, model: str, keys: KeyStore) -> None:
        self.name = provider
        self.model = model
        self._keys = keys

    def fingerprint(self) -> str:
        """Identify provider and model; switching either redoes adaptation."""
        return f"{self.name}:{self.model}"

    def chat_model(self) -> "BaseChatModel":
        """Build the model. The key goes straight to the client, never into state."""
        from langchain.chat_models import init_chat_model

        kwargs: dict[str, Any] = {"temperature": 0}
        if self.name not in KEYLESS:
            kwargs["api_key"] = self._keys.require(self.name)
        try:
            model: BaseChatModel = init_chat_model(self.model, model_provider=self.name, **kwargs)
        except ImportError as exc:
            raise ProviderError(
                f"The {self.name} script provider needs its extra: `uv sync --extra {self.name}`."
            ) from exc
        return model


def _factory(provider: str) -> None:
    @SCRIPT_LLMS.register(provider)
    def create(context: ProviderContext) -> LangChainScriptLLM:
        return LangChainScriptLLM(provider, context.model or DEFAULT_MODELS[provider], context.keys)


for _provider in DEFAULT_MODELS:
    _factory(_provider)
