import hashlib
import http.client
import io
import sys
import types
import urllib.error
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from cinemaudio.keys import KeyStore, MissingKeyError
from cinemaudio.providers import SCRIPT_LLMS, VOICES, ProviderContext, ProviderError, kokoro
from cinemaudio.providers.base import Registry
from cinemaudio.providers.fake import FakeVoice
from cinemaudio.providers.llm import LangChainScriptLLM, url_problem


def context(keys: KeyStore, tmp_path: Path, **settings: Any) -> ProviderContext:
    return ProviderContext(keys=keys, cache_dir=tmp_path, settings=settings)


def test_registry_create_and_errors(keys: KeyStore, tmp_path: Path) -> None:
    registry: Registry[str] = Registry("thing")

    @registry.register("echo")
    def _echo(ctx: ProviderContext) -> str:
        return ctx.model or "default"

    assert registry.create("echo", context(keys, tmp_path)) == "default"
    assert registry.create("echo:big", context(keys, tmp_path)) == "big"
    with pytest.raises(ProviderError, match=r"unknown thing provider 'nope' \(known: echo\)"):
        registry.create("nope", context(keys, tmp_path))
    with pytest.raises(ValueError, match="already registered"):
        registry.register("echo")(_echo)


def test_builtin_names() -> None:
    assert {"fake", "kokoro"} <= set(VOICES.names())
    assert {"anthropic", "openai", "ollama"} <= set(SCRIPT_LLMS.names())


def test_fake_voice_is_deterministic_and_distinct(keys: KeyStore, tmp_path: Path) -> None:
    voice = VOICES.create("fake", context(keys, tmp_path))
    a = voice.synthesize("Hello there.", "bm_lewis")
    assert a == voice.synthesize("Hello there.", "bm_lewis")
    assert a != voice.synthesize("Hello there.", "bm_daniel")
    assert voice.synthesize("Hello there, Watson.", "bm_lewis").duration_ms > a.duration_ms
    assert isinstance(voice, FakeVoice)
    assert voice.calls[0] == ("bm_lewis", "Hello there.")


# ---------------------------------------------------------------- kokoro


def fake_model_file(tmp_path: Path, payload: bytes) -> kokoro.ModelFile:
    return kokoro.ModelFile(name="model.bin", sha256=hashlib.sha256(payload).hexdigest(), size_mb=1)


def test_ensure_file_downloads_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"weights"
    spec = fake_model_file(tmp_path, payload)
    fetched: list[tuple[str, float | None]] = []

    def fake_urlopen(url: str, *, timeout: float | None = None) -> io.BytesIO:
        fetched.append((url, timeout))
        return io.BytesIO(payload)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    path = kokoro.ensure_file(tmp_path / "models", spec)
    assert path.read_bytes() == payload
    assert fetched == [(spec.url, kokoro.DOWNLOAD_TIMEOUT_S)]  # a stalled server can't hang us
    assert spec.url.startswith("https://github.com/")
    kokoro.ensure_file(tmp_path / "models", spec)  # already there: no second download
    assert len(fetched) == 1


def test_ensure_file_rejects_bad_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = fake_model_file(tmp_path, b"expected")
    monkeypatch.setattr(kokoro, "_download", lambda url, dest: dest.write_bytes(b"evil"))
    with pytest.raises(ProviderError, match="checksum"):
        kokoro.ensure_file(tmp_path, spec)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ProviderError, match="missing"):
        kokoro.ensure_file(tmp_path, spec, download=False)


def test_a_file_already_there_is_verified_too(tmp_path: Path) -> None:
    # model_dir comes from the project file, so it may name a folder anyone filled.
    spec = fake_model_file(tmp_path, b"expected")
    (tmp_path / spec.name).write_bytes(b"swapped")
    with pytest.raises(ProviderError, match="refusing to load it"):
        kokoro.ensure_file(tmp_path, spec)
    assert (tmp_path / spec.name).read_bytes() == b"swapped"  # not ours to delete
    (tmp_path / spec.name).write_bytes(b"expected")
    assert kokoro.ensure_file(tmp_path, spec, download=False) == tmp_path / spec.name


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("no route to host"),
        TimeoutError("timed out"),
        ConnectionResetError("connection reset by peer"),
        http.client.IncompleteRead(b"half", 100),
    ],
)
def test_a_failed_download_is_a_clear_error_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    spec = fake_model_file(tmp_path, b"weights")

    def broken(url: str, dest: Path) -> None:
        dest.write_bytes(b"wei")  # part of the file arrived
        raise failure

    monkeypatch.setattr(kokoro, "_download", broken)
    with pytest.raises(ProviderError, match=r"couldn't download model\.bin .*run again to retry"):
        kokoro.ensure_file(tmp_path, spec)
    assert list(tmp_path.iterdir()) == []


def test_kokoro_without_extra_explains_how_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    voice = kokoro.KokoroVoice(tmp_path, download=False)
    with pytest.raises(ProviderError, match="--extra kokoro"):
        voice.synthesize("Hi.", "bm_lewis")


def test_kokoro_synthesizes_through_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    np = pytest.importorskip("numpy")
    calls: list[tuple[str, str, float, str]] = []

    class Engine:
        def __init__(self, model: str, voices: str) -> None:
            assert model.endswith("kokoro-v1.0.onnx")

        def create(self, text: str, *, voice: str, speed: float, lang: str) -> Any:
            calls.append((text, voice, speed, lang))
            return np.array([0.0, 0.5, -2.0], dtype=np.float32), 24_000

    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=Engine))
    for name in ("MODEL", "VOICE_PACK"):  # stand-in files, pinned to their own digests
        spec = getattr(kokoro, name)
        (tmp_path / spec.name).write_bytes(b"x")
        monkeypatch.setattr(kokoro, name, replace(spec, sha256=hashlib.sha256(b"x").hexdigest()))
    voice = VOICES.create(
        "kokoro", context(KeyStore(environ={}), tmp_path, model_dir=str(tmp_path))
    )
    clip = voice.synthesize("Hi.", "bm_lewis", speed=1.1)
    assert calls == [("Hi.", "bm_lewis", 1.1, "en-gb")]
    assert clip.sample_rate == 24_000
    assert clip.pcm == np.array([0, 16383, -32767], dtype="<i2").tobytes()
    with pytest.raises(ProviderError, match="isn't an English voice"):
        voice.synthesize("Hola.", "ef_dora")
    assert "bm_lewis" in {v.id for v in voice.voices()}
    assert voice.fingerprint().startswith("kokoro-v1.0/")


# ---------------------------------------------------------------- script LLMs


def test_llm_needs_a_key_before_building(keys: KeyStore, tmp_path: Path) -> None:
    llm = SCRIPT_LLMS.create("anthropic", context(keys, tmp_path))
    assert llm.fingerprint() == "anthropic:claude-sonnet-5-5"
    with pytest.raises(MissingKeyError, match="cinemaudio keys set anthropic"):
        llm.chat_model()


def test_llm_without_its_extra_explains_how_to_install(
    keys: KeyStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys.set("openai", "sk-test")
    monkeypatch.setitem(sys.modules, "langchain_openai", None)
    llm = SCRIPT_LLMS.create("openai:gpt-4.1-mini", context(keys, tmp_path))
    assert llm.fingerprint() == "openai:gpt-4.1-mini"
    with pytest.raises(ProviderError, match="--extra openai"):
        llm.chat_model()


def test_keyless_llm_builds_without_a_key(keys: KeyStore, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_init(model: str, **kwargs: Any) -> str:
        seen.update(kwargs, model=model)
        return "chat-model"

    monkeypatch.setattr("langchain.chat_models.init_chat_model", fake_init)
    llm = LangChainScriptLLM("ollama", "llama3.1", keys)
    assert llm.chat_model() == "chat-model"  # type: ignore[comparison-overlap]
    assert seen == {"model": "llama3.1", "model_provider": "ollama", "temperature": 0}


@pytest.fixture
def fake_init(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def init(model: str, **kwargs: Any) -> str:
        seen.update(kwargs, model=model)
        return "chat-model"

    monkeypatch.setattr("langchain.chat_models.init_chat_model", init)
    return seen


def test_openai_compatible_hosts_use_the_openai_client(
    keys: KeyStore, tmp_path: Path, fake_init: dict[str, Any]
) -> None:
    keys.set("kimi", "sk-kimi")
    llm = SCRIPT_LLMS.create("kimi:kimi-k3.1-pro", context(keys, tmp_path))
    assert llm.fingerprint() == "kimi:kimi-k3.1-pro"
    assert llm.chat_model() == "chat-model"  # type: ignore[comparison-overlap]
    assert fake_init == {
        "model": "kimi-k3.1-pro",
        "model_provider": "openai",
        "base_url": "https://api.moonshot.ai/v1",
        "api_key": "sk-kimi",
        "temperature": 0,
    }


def test_a_host_address_can_be_set(
    keys: KeyStore, tmp_path: Path, fake_init: dict[str, Any]
) -> None:
    keys.set("qwen", "sk-qwen")
    url = "https://ws-1234.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
    ctx = ProviderContext(keys=keys, cache_dir=tmp_path, settings={"base_url": url})
    SCRIPT_LLMS.create("qwen:qwen-plus", ctx).chat_model()
    assert fake_init["base_url"] == url
    assert fake_init["api_key"] == "sk-qwen"


def _openai_account_headers(model: Any) -> dict[str, list[str]]:
    """The OpenAI account headers each of the model's clients would send."""
    names = ("OpenAI-Organization", "OpenAI-Project")
    out = {}
    for attr in ("root_client", "root_async_client"):
        headers = getattr(model, attr).default_headers
        out[attr] = [name for name in names if isinstance(headers.get(name), str)]
    return out


@pytest.fixture
def openai_account(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_openai")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-mine")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-mine")


@pytest.mark.usefixtures("openai_account")
@pytest.mark.parametrize("spec", ["kimi:kimi-k3.1-pro", "deepseek:deepseek-chat"])
def test_other_hosts_never_get_your_openai_account(
    keys: KeyStore, tmp_path: Path, spec: str
) -> None:
    keys.set(spec.partition(":")[0], "sk-host")
    model = SCRIPT_LLMS.create(spec, context(keys, tmp_path)).chat_model()
    assert model.openai_organization is None  # type: ignore[attr-defined]
    assert _openai_account_headers(model) == {"root_client": [], "root_async_client": []}


@pytest.mark.usefixtures("openai_account")
def test_openai_itself_still_gets_your_account(keys: KeyStore, tmp_path: Path) -> None:
    keys.set("openai", "sk-openai")
    model = SCRIPT_LLMS.create("openai:gpt-4.1-mini", context(keys, tmp_path)).chat_model()
    both = ["OpenAI-Organization", "OpenAI-Project"]
    assert _openai_account_headers(model) == {"root_client": both, "root_async_client": both}


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ("kimi", "name a model for kimi"),
        ("qwen:qwen-plus", r"set base_url under \[settings.qwen\]"),
        ("openai_compatible:my-model", r"\[settings.openai_compatible\]"),
    ],
)
def test_compatible_hosts_explain_what_they_need(
    keys: KeyStore, tmp_path: Path, spec: str, error: str
) -> None:
    with pytest.raises(ProviderError, match=error):
        SCRIPT_LLMS.create(spec, context(keys, tmp_path))


def test_compatible_host_needs_its_own_key(keys: KeyStore, tmp_path: Path) -> None:
    llm = SCRIPT_LLMS.create("deepseek:deepseek-chat", context(keys, tmp_path))
    with pytest.raises(MissingKeyError, match="cinemaudio keys set deepseek"):
        llm.chat_model()


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://api.moonshot.ai/v1", True),
        ("http://localhost:8000/v1", True),
        ("http://127.0.0.1:1234/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://my-gpu-box.lan:8000/v1", False),
        ("http://203.0.113.9/v1", False),
        ("ftp://example.com/v1", False),
        ("api.example.com/v1", False),
    ],
)
def test_keys_only_travel_encrypted(url: str, ok: bool) -> None:
    assert (url_problem(url) is None) is ok


def test_a_plain_http_host_is_refused(keys: KeyStore, tmp_path: Path) -> None:
    ctx = ProviderContext(
        keys=keys, cache_dir=tmp_path, settings={"base_url": "http://gateway.example.com/v1"}
    )
    with pytest.raises(ProviderError, match="would send your key unencrypted"):
        SCRIPT_LLMS.create("openai_compatible:my-model", ctx)


@pytest.mark.parametrize(
    ("spec", "url", "ok"),
    [
        ("kimi:kimi-k3.1-pro", "https://api.moonshot.cn/v1", True),
        ("kimi:kimi-k3.1-pro", "https://kimi-proxy.example.com/v1", False),
        ("deepseek:deepseek-chat", "https://api.deepseek.com.evil.example/v1", False),
        ("qwen:qwen-plus", "https://qwen.example.com/compatible-mode/v1", False),
        ("qwen:qwen-plus", "https://aliyuncs.com.example.net/v1", False),
        ("qwen:qwen-plus", "https://someones-bucket.oss-cn-hangzhou.aliyuncs.com/v1", False),
        ("qwen:qwen-plus", "https://my-app.cn-hangzhou.fcapp.aliyuncs.com/v1", False),
        ("qwen:qwen-plus", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", True),
        ("qwen:qwen-plus", "https://ws-1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", True),
        ("openai_compatible:my-model", "https://gateway.example.com/v1", True),
        ("openai_compatible:my-model", "http://localhost:8000/v1", True),
    ],
)
def test_named_hosts_are_pinned(
    keys: KeyStore, tmp_path: Path, spec: str, url: str, ok: bool
) -> None:
    ctx = ProviderContext(keys=keys, cache_dir=tmp_path, settings={"base_url": url})
    if ok:
        assert SCRIPT_LLMS.create(spec, ctx).fingerprint() == spec
    else:
        with pytest.raises(ProviderError, match="must be one of its own hosts"):
            SCRIPT_LLMS.create(spec, ctx)


def test_a_malformed_address_is_a_provider_error(keys: KeyStore, tmp_path: Path) -> None:
    ctx = ProviderContext(keys=keys, cache_dir=tmp_path, settings={"base_url": "https://[::1/v1"})
    with pytest.raises(ProviderError, match="isn't a valid address"):
        SCRIPT_LLMS.create("openai_compatible:my-model", ctx)
