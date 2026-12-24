"""Script LLMs through LangChain's ``init_chat_model``.

One small adapter covers every chat provider LangChain supports: the spec
``anthropic:claude-sonnet-5-5`` picks the provider and model, and the key comes from
the key store. Install the matching integration with an extra, for example
``uv sync --extra anthropic``. Ollama runs locally and needs no key.

Most low-cost model hosts speak the OpenAI chat API, so one more adapter covers them
all through ``langchain-openai`` (``uv sync --extra openai``) with a ``base_url``:

* ``kimi:<model>``, ``deepseek:<model>`` and ``openrouter:<vendor/model>`` know their
  address; set ``base_url`` under ``[settings.<name>]`` to use another region.
* ``qwen:<model>`` and ``openai_compatible:<model>`` need ``base_url`` set, because
  Qwen's address names your own Model Studio workspace, and the generic one can be
  anything (a vLLM or LM Studio server, a gateway, another host).

Each keeps its own key (``cinemaudio keys set kimi``). Model names change often on
these hosts, so their specs must name one: there is no default to go stale.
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
OPENAI_COMPATIBLE: dict[str, str | None] = {
    "kimi": "https://api.moonshot.ai/v1",
    "deepseek": "https://api.deepseek.com",
    "openrouter": "https://openrouter.ai/api/v1",
    "qwen": None,
    "openai_compatible": None,
}
"""Hosts that speak the OpenAI chat API, with their address (``None``: set ``base_url``)."""


class LangChainScriptLLM:
    """A chat model built on demand from a provider name, model and key store.

    ``base_url`` sends an OpenAI-style client to another host; ``client`` is the
    LangChain integration that talks to it (``openai`` for every compatible host).
    """

    def __init__(
        self,
        provider: str,
        model: str,
        keys: KeyStore,
        *,
        base_url: str | None = None,
        client: str | None = None,
    ) -> None:
        self.name = provider
        self.model = model
        self.base_url = base_url
        self.client = client or provider
        self._keys = keys

    def fingerprint(self) -> str:
        """Identify provider and model; switching either redoes adaptation.

        The host's address isn't part of it: the same model at another region is the
        same model, and an address can carry a private workspace id.
        """
        return f"{self.name}:{self.model}"

    def chat_model(self) -> "BaseChatModel":
        """Build the model. The key goes straight to the client, never into state."""
        from langchain.chat_models import init_chat_model

        kwargs: dict[str, Any] = {"temperature": 0}
        if self.name not in KEYLESS:
            kwargs["api_key"] = self._keys.require(self.name)
        if self.base_url is not None:
            kwargs["base_url"] = self.base_url
        try:
            model: BaseChatModel = init_chat_model(self.model, model_provider=self.client, **kwargs)
        except ImportError as exc:
            raise ProviderError(
                f"The {self.name} script provider needs its extra: `uv sync --extra {self.client}`."
            ) from exc
        return model


def _factory(provider: str) -> None:
    @SCRIPT_LLMS.register(provider)
    def create(context: ProviderContext) -> LangChainScriptLLM:
        return LangChainScriptLLM(provider, context.model or DEFAULT_MODELS[provider], context.keys)


def _compatible_factory(provider: str, default_url: str | None) -> None:
    @SCRIPT_LLMS.register(provider)
    def create(context: ProviderContext) -> LangChainScriptLLM:
        if not context.model:
            raise ProviderError(
                f"name a model for {provider}, like `{provider}:<model>`; "
                "see the host's model list for current names"
            )
        url = context.settings.get("base_url", default_url)
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            raise ProviderError(
                f"{provider} needs its address: set base_url under [settings.{provider}] "
                "in cinemaudio.toml (an https:// URL ending in /v1 for most hosts)"
            )
        return LangChainScriptLLM(
            provider, context.model, context.keys, base_url=url, client="openai"
        )


for _provider in DEFAULT_MODELS:
    _factory(_provider)
for _provider, _url in OPENAI_COMPATIBLE.items():
    _compatible_factory(_provider, _url)
