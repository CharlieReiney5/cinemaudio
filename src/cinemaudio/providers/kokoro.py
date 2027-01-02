"""Kokoro: the free, local default voice (PRV-2), via ``kokoro-onnx``.

Kokoro is an 82M-parameter open-weight TTS model (Apache-2.0) that runs on a laptop
CPU. ``kokoro-onnx`` runs it with ONNX Runtime, so there is no PyTorch to install.
It is an optional extra (``uv sync --extra kokoro``) to keep the core install and CI
light. The model files (about 350 MB) download once into the user cache and are
checked against pinned SHA-256 digests.
"""

import hashlib
import http.client
import logging
import os
import shutil
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cinemaudio.audio import AudioClip
from cinemaudio.providers.base import VOICES, ProviderContext, ProviderError, VoiceInfo

if TYPE_CHECKING:
    from kokoro_onnx import Kokoro

log = logging.getLogger(__name__)

_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
DOWNLOAD_TIMEOUT_S = 60
"""Longest wait for the server to answer or send the next chunk; a stalled
connection fails with a clear error instead of hanging the run."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """A file to download, with the digest it must match."""

    name: str
    sha256: str
    size_mb: int

    @property
    def url(self) -> str:
        """Where the file is published."""
        return f"{_RELEASE}/{self.name}"


MODEL = ModelFile(
    "kokoro-v1.0.onnx", "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5", 326
)
VOICE_PACK = ModelFile(
    "voices-v1.0.bin", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d", 28
)

_LANGUAGES = {"a": "en-us", "b": "en-gb"}
ENGLISH_VOICES: tuple[VoiceInfo, ...] = tuple(
    VoiceInfo(voice_id, _LANGUAGES[voice_id[0]], description)
    for voice_id, description in (
        *((v, "American English, female") for v in (
            "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
            "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
        )),
        *((v, "American English, male") for v in (
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
            "am_onyx", "am_puck", "am_santa",
        )),
        *((v, "British English, female") for v in (
            "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
        )),
        *((v, "British English, male") for v in (
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
        )),
    )
)  # fmt: skip
"""Kokoro v1.0's English voices. The language comes from the id's first letter."""


def default_model_dir() -> Path:
    """``$XDG_CACHE_HOME/cinemaudio/kokoro``, defaulting to ``~/.cache``."""
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "cinemaudio" / "kokoro"


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_file(directory: Path, spec: ModelFile, *, download: bool = True) -> Path:
    """Return ``spec``'s path in ``directory``, downloading it if needed; always verified.

    A file already there is checked against the pinned digest too (about a third of a
    second for the model), not only a fresh download: ``[settings.kokoro] model_dir``
    comes from the project file, which travels with a project, so it can name any
    folder, and the render cache trusts the digest in the voice's fingerprint.
    """
    path = directory / spec.name
    if path.exists():
        if (actual := sha256_of(path)) != spec.sha256:
            raise ProviderError(
                f"{path} isn't the {spec.name} cinemaudio expects (SHA-256 {actual}); "
                "refusing to load it. Delete it to download the right file, or point "
                "model_dir at a folder with the Kokoro v1.0 files"
            )
        return path
    if not download:
        raise ProviderError(f"Kokoro model file missing: {path}")
    directory.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    log.info("Downloading %s (%d MB, one time) to %s", spec.name, spec.size_mb, directory)
    try:
        _download(spec.url, tmp)
    except (OSError, http.client.HTTPException) as exc:  # URLError, timeouts, resets
        tmp.unlink(missing_ok=True)
        raise ProviderError(
            f"couldn't download {spec.name} from {spec.url} ({exc}); run again to retry"
        ) from exc
    if (actual := sha256_of(tmp)) != spec.sha256:
        tmp.unlink()
        raise ProviderError(f"{spec.name} failed its checksum ({actual}); download refused")
    tmp.replace(path)
    return path


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest``, giving up if the server stalls."""
    with (
        urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response,
        dest.open("wb") as out,
    ):
        shutil.copyfileobj(response, out, 1 << 20)


class KokoroVoice:
    """Kokoro v1.0 through ONNX Runtime."""

    name = "kokoro"

    def __init__(self, model_dir: Path | None = None, *, download: bool = True) -> None:
        self.model_dir = model_dir or default_model_dir()
        self.download = download

    def fingerprint(self) -> str:
        """Model release and runtime version; changing either re-renders."""
        try:
            runtime = version("kokoro-onnx")
        except PackageNotFoundError:
            runtime = "missing"
        return f"kokoro-v1.0/{MODEL.sha256[:12]}/kokoro-onnx-{runtime}"

    def voices(self) -> Sequence[VoiceInfo]:
        """Kokoro's English voices."""
        return ENGLISH_VOICES

    @cached_property
    def _engine(self) -> "Kokoro":
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise ProviderError(
                "The kokoro voice needs the optional extra: `uv sync --extra kokoro` "
                "(or `pip install 'cinemaudio[kokoro]'`)."
            ) from exc
        model = ensure_file(self.model_dir, MODEL, download=self.download)
        voices = ensure_file(self.model_dir, VOICE_PACK, download=self.download)
        return Kokoro(str(model), str(voices))

    def synthesize(self, text: str, voice: str, *, speed: float = 1.0) -> AudioClip:
        """Speak ``text`` and convert Kokoro's float samples to 16-bit PCM."""
        language = _LANGUAGES.get(voice[:1])
        if language is None:
            raise ProviderError(f"Kokoro voice {voice!r} isn't an English voice")
        samples, sample_rate = self._engine.create(text, voice=voice, speed=speed, lang=language)
        return AudioClip(to_pcm16(samples), int(sample_rate))


def to_pcm16(samples: Any) -> bytes:
    """Clip float samples to [-1, 1] and pack them as little-endian 16-bit PCM."""
    import numpy as np

    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return bytes((clipped * 32767).astype("<i2").tobytes())


@VOICES.register("kokoro")
def _create(context: ProviderContext) -> KokoroVoice:
    model_dir = context.settings.get("model_dir")
    return KokoroVoice(Path(str(model_dir)).expanduser() if model_dir else None)
