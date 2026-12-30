"""Script LLMs through LangChain's ``init_chat_model``.

One small adapter covers every chat provider LangChain supports: the spec
``anthropic:claude-sonnet-5-5`` picks the provider and model, and the key comes from
the key store. Install the matching integration with an extra, for example
``uv sync --extra anthropic``. Ollama runs locally and needs no key.

Most low-cost model hosts speak the OpenAI chat API, so one more adapter covers them
all through ``langchain-openai`` (``uv sync --extra openai``) with a ``base_url``:

* ``kimi:<model>``, ``deepseek:<model>`` and ``openrouter:<vendor/model>`` know their
  address. A ``base_url`` under ``[settings.<name>]`` may only pick another of the
  host's own addresses (Kimi's China region, ``api.moonshot.cn``).
* ``qwen:<model>`` needs ``base_url`` set, because Qwen's address names your own
  Model Studio workspace; it must be an ``https://`` DashScope address or your
  workspace's ``<id>.<region>.maas.aliyuncs.com``, never any other Alibaba Cloud host,
  since anyone can host a site somewhere on ``aliyuncs.com``.
* ``openai_compatible:<model>`` takes any ``base_url`` (a vLLM or LM Studio server, a
  gateway, another host).

The named hosts are pinned on purpose: a project's ``cinemaudio.toml`` travels with
the project, and a cloned one must not be able to send your stored Kimi key to some
other server. Anything else goes through ``openai_compatible``, whose key is its own
entry. Each keeps its own key (``cinemaudio keys set kimi``). Model names change often on
these hosts, so their specs must name one: there is no default to go stale.

The OpenAI client also reads ``OPENAI_ORG_ID`` (or ``OPENAI_ORGANIZATION``) and
``OPENAI_PROJECT_ID`` from the environment and sends them as headers with every
request. Those name your OpenAI account, so they go only to OpenAI itself: a model on
any other host is built without them.
"""

import ipaddress
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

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


@dataclass(frozen=True, slots=True)
class Host:
    """Where an OpenAI-compatible provider may send its key."""

    default: str | None
    """The address used when the project sets none."""
    names: tuple[str, ...] = ()
    """Host names a ``base_url`` may use; with no ``pattern`` either, any host."""
    pattern: re.Pattern[str] | None = None
    """Or host names that match this (Qwen's per-workspace Model Studio addresses)."""
    describe: str = ""
    """How to name the allowed hosts in an error."""

    @property
    def pinned(self) -> bool:
        """Whether the key may only go to this provider's own hosts."""
        return bool(self.names or self.pattern)

    def allows(self, hostname: str) -> bool:
        """Whether ``hostname`` is one of this provider's own hosts."""
        if not self.pinned:
            return True
        if hostname in self.names:
            return True
        return self.pattern is not None and bool(self.pattern.fullmatch(hostname))


OPENAI_COMPATIBLE: dict[str, Host] = {
    "kimi": Host("https://api.moonshot.ai/v1", ("api.moonshot.ai", "api.moonshot.cn")),
    "deepseek": Host("https://api.deepseek.com", ("api.deepseek.com",)),
    "openrouter": Host("https://openrouter.ai/api/v1", ("openrouter.ai",)),
    "qwen": Host(
        None,
        ("dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com"),
        pattern=re.compile(r"[a-z0-9-]+\.[a-z0-9-]+\.maas\.aliyuncs\.com"),
        describe="DashScope, or your Model Studio workspace on <region>.maas.aliyuncs.com",
    ),
    "openai_compatible": Host(None),
}
"""Hosts that speak the OpenAI chat API, and where each may send its key."""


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
        if self.client == "openai" and self.name != "openai":
            _forget_openai_account(model)
        return model


def _forget_openai_account(model: object) -> None:
    """Stop ``model`` sending your OpenAI organization and project ids to another host.

    ``ChatOpenAI`` builds its OpenAI clients as it is made, and each client fills in
    the ids from ``OPENAI_ORG_ID`` and ``OPENAI_PROJECT_ID`` unless given them. The
    ``OpenAI-Organization`` and ``OpenAI-Project`` headers are worked out from these
    attributes on every request, so clearing them here is enough.
    """
    if hasattr(model, "openai_organization"):
        model.openai_organization = None
    for name in ("root_client", "root_async_client"):
        client = getattr(model, name, None)
        if client is not None:
            client.organization = None
            client.project = None


def _factory(provider: str) -> None:
    @SCRIPT_LLMS.register(provider)
    def create(context: ProviderContext) -> LangChainScriptLLM:
        return LangChainScriptLLM(provider, context.model or DEFAULT_MODELS[provider], context.keys)


def url_problem(url: str) -> str | None:
    """Say why ``url`` can't carry an API key, or return ``None`` if it can.

    The key travels in a header, so it needs ``https://``. Plain ``http://`` is fine
    only for a server on this machine (``localhost`` or a loopback address), like a
    local vLLM or LM Studio, where nothing crosses the network.
    """
    try:
        parts = urlsplit(url)
        hostname = parts.hostname
    except ValueError:  # a malformed address, like an unclosed [ for an IPv6 host
        return f"{url!r} isn't a valid address"
    if parts.scheme == "https" and hostname:
        return None
    if parts.scheme != "http" or not hostname:
        return f"{url!r} isn't an https:// address"
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return None
    try:
        if ipaddress.ip_address(hostname).is_loopback:
            return None
    except ValueError:
        pass
    return (
        f"{url!r} would send your key unencrypted; use https://, "
        "or http:// only for a server on this machine (localhost)"
    )


def _compatible_factory(provider: str, host: Host) -> None:
    @SCRIPT_LLMS.register(provider)
    def create(context: ProviderContext) -> LangChainScriptLLM:
        if not context.model:
            raise ProviderError(
                f"name a model for {provider}, like `{provider}:<model>`; "
                "see the host's model list for current names"
            )
        url = context.settings.get("base_url", host.default)
        if not isinstance(url, str) or not url:
            raise ProviderError(
                f"{provider} needs its address: set base_url under [settings.{provider}] "
                "in cinemaudio.toml (an https:// URL ending in /v1 for most hosts)"
            )
        if problem := url_problem(url):
            raise ProviderError(f"base_url for {provider}: {problem}")
        hostname = urlsplit(url).hostname or ""
        if not host.allows(hostname) or (host.pinned and urlsplit(url).scheme != "https"):
            own = host.describe or ", ".join(host.names)
            raise ProviderError(
                f"base_url for {provider} must be one of its own hosts ({own}), so a project "
                f"file can't send your {provider} key elsewhere; for any other server use "
                "openai_compatible, which has a key of its own"
            )
        return LangChainScriptLLM(
            provider, context.model, context.keys, base_url=url, client="openai"
        )


for _provider in DEFAULT_MODELS:
    _factory(_provider)
for _provider, _host in OPENAI_COMPATIBLE.items():
    _compatible_factory(_provider, _host)
