"""Central configuration: voices, TTS tiers, chunking, pauses, audio output.

Keep tunables here rather than scattered through the pipeline so providers,
voices and prices can be swapped in one place.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Python / environment -------------------------------------------------

MIN_PYTHON = (3, 10)
MAX_PYTHON_EXCLUSIVE = (3, 13)  # kokoro 0.9.4: requires-python >=3.10,<3.13

# --- Voices (Kokoro) ------------------------------------------------------

DEFAULT_VOICE = "af_heart"

# The 28 English Kokoro voices (hexgrad/Kokoro-82M VOICES.md). The prefix
# encodes accent + gender: a=American, b=British; f=female, m=male.
ENGLISH_VOICES: tuple[str, ...] = (
    # American female
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    # American male
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    # British female
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    # British male
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
)

# Kokoro KPipeline lang_code per voice prefix letter.
LANG_CODES = {"a": "a", "b": "b"}  # American English, British English


def lang_code_for_voice(voice: str) -> str:
    """Return Kokoro's lang_code for a voice ID (e.g. 'af_heart' -> 'a')."""
    if voice not in ENGLISH_VOICES:
        raise ValueError(
            f"Unknown voice {voice!r}. Phase 0 supports English Kokoro voices: "
            + ", ".join(ENGLISH_VOICES)
        )
    return LANG_CODES[voice[0]]


# --- TTS tiers / cost estimate --------------------------------------------

CHARS_PER_MINUTE = 900  # rough spoken rate used for duration estimates


@dataclass(frozen=True)
class TTSTier:
    name: str
    label: str
    usd_per_million_chars: float


# Only Kokoro exists in Phase 0; paid tiers (OpenAI, ElevenLabs, ...) get
# added here later and show up in `audiobook estimate` automatically.
TTS_TIERS: tuple[TTSTier, ...] = (
    TTSTier("kokoro", "Kokoro 82M (local)", 0.0),
)

# --- Chunking ---------------------------------------------------------------

# Kokoro works best on ~100-200 phoneme tokens per call: it rushes long
# utterances and sounds weak on very short ones. Phoneme tokens track
# characters roughly 1:1 for English, so we budget in characters.
CHUNK_MIN_CHARS = 100  # bundle shorter paragraphs with the next one
CHUNK_MAX_CHARS = 250  # hard ceiling per TTS call (Kokoro's limit is 510 tokens)

# --- Pauses (seconds of silence inserted after a chunk) ---------------------

PAUSES = {
    "sentence": 0.15,  # chunk boundary inside a paragraph
    "paragraph": 0.6,
    "chapter": 2.0,
}

# --- Audio output ---------------------------------------------------------

SAMPLE_RATE = 24_000  # Kokoro's native output rate
LOUDNESS_LUFS = -16  # podcast/audiobook standard
TRUE_PEAK_DB = -1.5
MP3_BITRATE = "64k"  # mono speech at 24 kHz
