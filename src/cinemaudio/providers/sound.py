"""Sound generators: a free fake for tests, and ElevenLabs sound effects (SND-1).

The library covers most cues for free. A generator only runs for a cue whose
request says ``kind = "generate"``, and only when the project names one, for
example ``sfx = "elevenlabs"``. Generated audio is cached by prompt and settings,
so a rerun never pays twice.

The ElevenLabs adapter talks to the documented REST endpoint with the standard
library (no SDK dependency). The key comes from the key store and goes only into
the request header; it never reaches a log, an error message, or the cache key.
"""

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from cinemaudio.cache import content_key
from cinemaudio.keys import KeyStore
from cinemaudio.providers.base import MUSIC, SFX, GeneratedSound, ProviderContext, ProviderError
from cinemaudio.sound import synth


class FakeSound:
    """Deterministic noise-and-tone sounds from a prompt; no network, no cost."""

    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int | None, bool]] = []

    def fingerprint(self) -> str:
        """Identity for cache keys."""
        return "fake-sound/1"

    def generate(self, prompt: str, *, duration_ms: int | None, loop: bool) -> GeneratedSound:
        """Make a short filtered-noise swell whose pitch depends on the prompt."""
        self.calls.append((prompt, duration_ms, loop))
        s = synth.Synth(prompt)
        seconds = min(30.0, (duration_ms or 2000) / 1000)
        pitch = 110 * 2 ** (int(content_key(prompt)[:2], 16) / 64)
        body = s.filtered(s.white(seconds), 200, 4000) * 0.2 + s.tone(pitch, seconds) * 0.3
        audio = synth.finish(body * s.envelope(seconds, 0.05, 0.3), peak=0.7)
        return GeneratedSound(
            data=synth.wav_bytes(audio),
            suffix=".wav",
            source="fake sound generator",
            license="CC0-1.0",
            attribution=f"generated: {prompt}",
        )


# ------------------------------------------------------------------ ElevenLabs

ELEVENLABS_URL = "https://api.elevenlabs.io/v1/sound-generation"
ELEVENLABS_MODEL = "eleven_text_to_sound_v2"
MIN_SECONDS, MAX_SECONDS = 0.5, 30.0

Transport = Callable[[urllib.request.Request], bytes]


def _urlopen(request: urllib.request.Request) -> bytes:  # pragma: no cover - real network
    with urllib.request.urlopen(request, timeout=120) as response:
        body: bytes = response.read()
        return body


class ElevenLabsSfx:
    """ElevenLabs text-to-sound-effects, bring your own key (``cinemaudio keys set``).

    Settings (``[settings.elevenlabs]``): ``model_id``, ``prompt_influence`` (0..1)
    and ``output_format``, one of ElevenLabs' MP3 formats (``mp3_44100_128`` by
    default). Other formats, such as raw PCM, come back without a file header, so
    they are refused rather than saved as a file nothing can read.
    """

    name = "elevenlabs"

    def __init__(
        self,
        keys: KeyStore,
        settings: dict[str, Any] | None = None,
        *,
        transport: Transport = _urlopen,
    ) -> None:
        self._keys = keys
        settings = dict(settings or {})
        self.model_id = str(settings.pop("model_id", ELEVENLABS_MODEL))
        self.prompt_influence = float(settings.pop("prompt_influence", 0.3))
        self.output_format = str(settings.pop("output_format", "mp3_44100_128"))
        if settings:
            raise ProviderError(f"unknown elevenlabs settings: {', '.join(sorted(settings))}")
        if not self.output_format.startswith("mp3_"):
            raise ProviderError(
                f"elevenlabs output_format {self.output_format!r} isn't supported; "
                "use an MP3 format such as mp3_44100_128"
            )
        if not 0.0 <= self.prompt_influence <= 1.0:
            raise ProviderError("elevenlabs prompt_influence must be between 0 and 1")
        self._transport = transport

    def fingerprint(self) -> str:
        """Model and settings; changing any of them regenerates."""
        return f"elevenlabs-sfx/{self.model_id}/{self.prompt_influence}/{self.output_format}"

    def generate(self, prompt: str, *, duration_ms: int | None, loop: bool) -> GeneratedSound:
        """Call the sound-generation endpoint and return the audio it sends back."""
        body: dict[str, Any] = {
            "text": prompt,
            "model_id": self.model_id,
            "prompt_influence": self.prompt_influence,
            "loop": loop,
        }
        if duration_ms is not None:
            body["duration_seconds"] = min(MAX_SECONDS, max(MIN_SECONDS, duration_ms / 1000))
        key = self._keys.require("elevenlabs")
        request = urllib.request.Request(
            f"{ELEVENLABS_URL}?output_format={self.output_format}",
            data=json.dumps(body).encode(),
            headers={"xi-api-key": key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            data = self._transport(request)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode(errors="replace")[:300]
            except (OSError, http.client.HTTPException):
                detail = exc.reason or "no details"  # the error body itself didn't arrive
            raise ProviderError(
                f"ElevenLabs refused the sound request ({exc.code}): {detail.replace(key, '***')}"
            ) from None
        except urllib.error.URLError as exc:
            raise ProviderError(f"couldn't reach ElevenLabs: {exc.reason}") from None
        except (OSError, http.client.HTTPException) as exc:  # timeout, reset, cut-off body
            raise ProviderError(f"lost the connection to ElevenLabs: {exc}") from None
        if not data:
            raise ProviderError("ElevenLabs returned no audio")
        return GeneratedSound(
            data=data,
            suffix=".mp3",
            source=f"ElevenLabs {self.model_id}",
            license="ElevenLabs terms for your plan",
            attribution=f"generated with ElevenLabs: {prompt}",
        )


@SFX.register("fake")
def _fake_sfx(context: ProviderContext) -> FakeSound:
    return FakeSound()


@MUSIC.register("fake")
def _fake_music(context: ProviderContext) -> FakeSound:
    return FakeSound()


@SFX.register("elevenlabs")
def _elevenlabs(context: ProviderContext) -> ElevenLabsSfx:
    settings = dict(context.settings)
    if context.model:
        settings["model_id"] = context.model
    return ElevenLabsSfx(context.keys, settings)
