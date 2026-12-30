"""The sound mixer: lay music and effects under the dialogue (SND-4).

Everything is mixed as float32 mono at 44.1 kHz with numpy, in three layers that
are also written as stems: dialogue, music (beds and stingers) and effects
(ambience and spot effects).

Levels are set relative to the speech, not in absolute terms, so any voice or any
library file lands in the same place:

1. Each asset is matched to the dialogue by **active RMS** (the RMS of its audible
   parts, so a sparse knock isn't boosted as if it were mostly silence), then set
   to its type's base level, the style's offset and the cue's intensity.
2. **Ducking** lowers each layer under speech by its own amount. A speech-presence
   curve (1 while someone talks, 0 in the gaps) is built at a 200 Hz control rate
   with a lookahead attack and a slower release, and short pauses between lines
   are bridged so the music doesn't pump on every comma.
3. Beds and ambiences **loop** to fill their span and get long equal-power fades,
   so two adjacent beds overlap into a crossfade; one-shots get short fades.

The mixer reports how far the background (beds and ambience) sits under the
speech, which the review checks (SND-4: dialogue stays clear).

A cue may start a little before the first line or ring on past the last one, and the
program grows to fit it, but never by more than :data:`PROGRAM_EDGE_MS` at either end.
A cue sheet is hand-editable and the sound director agent picks its own offsets and
lengths, so one mistaken number (a ten-minute ambience on a three-minute story, an
offset in the wrong unit) is cut off there instead of adding minutes of sound, or
gigabytes of samples, around the story.
"""

import math
import subprocess
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cinemaudio.audio import AudioError, ffmpeg
from cinemaudio.schemas import CueSheet, CueType
from cinemaudio.sound.synth import RATE, write_wav
from cinemaudio.sound.timeline import SPOT_EFFECT_MAX_MS, Span, Timeline

type Samples = NDArray[np.float32]

MIXER_VERSION = "3"
PROGRAM_EDGE_MS = SPOT_EFFECT_MAX_MS
"""How far a cue may play before the first line, or past the end of the last line's
pause: room for a lead-in, and for the longest one-shot placed on the last word."""


@dataclass(frozen=True, slots=True)
class Level:
    """Where a cue type sits against speech, in dB, and how much it ducks."""

    base_db: float
    duck_db: float
    fade_in_ms: float
    fade_out_ms: float
    loops: bool


LEVELS: dict[CueType, Level] = {
    CueType.MUSIC_BED: Level(-11.5, 5.0, 2500, 3000, loops=True),
    CueType.AMBIENCE: Level(-18.0, 8.0, 1500, 2000, loops=True),
    CueType.SFX: Level(-6.0, 6.0, 5, 300, loops=False),
    CueType.STINGER: Level(-8.0, 6.0, 5, 500, loops=False),
}
MUSIC_TYPES = frozenset({CueType.MUSIC_BED, CueType.STINGER})
BACKGROUND_TYPES = frozenset({CueType.MUSIC_BED, CueType.AMBIENCE})
INTENSITY_RANGE_DB = 12.0
"""Intensity 1 plays at the base level, 0 plays this many dB under it."""
CONTROL_RATE = 200
ATTACK_MS = 250.0
RELEASE_MS = 700.0
BRIDGE_MS = 1200.0
"""Pauses shorter than this between lines don't release the duck."""
ACTIVE_FLOOR_DB = -40.0
"""Blocks quieter than this (vs. the loudest block) don't count toward active RMS."""
SEAM_FADE_MS = 10.0
HEADROOM = 0.95


@dataclass(frozen=True, slots=True)
class Placement:
    """One cue's audio, where it plays, and its level settings."""

    cue_id: str
    type: CueType
    span: Span
    audio: Samples
    gain_db: float


@dataclass(frozen=True, slots=True)
class Layers:
    """The mixed stems, all the same length, at :data:`RATE`."""

    dialogue: Samples
    music: Samples
    effects: Samples
    background_under_speech_db: float | None

    @property
    def mix(self) -> Samples:
        """Dialogue, music and effects summed."""
        return self.dialogue + self.music + self.effects


# ------------------------------------------------------------------ helpers


def active_rms(x: NDArray[np.floating], rate: int = RATE, block_ms: float = 50.0) -> float:
    """RMS of the audible blocks of ``x`` (silence and near-silence left out)."""
    block = max(1, int(rate * block_ms / 1000))
    usable = len(x) // block * block
    if usable == 0:
        return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    power = np.mean(np.square(x[:usable].reshape(-1, block), dtype=np.float64), axis=1)
    loud = power[power >= power.max() * 10 ** (ACTIVE_FLOOR_DB / 10)]
    return float(np.sqrt(loud.mean())) if len(loud) and loud.mean() > 0 else 0.0


def speech_presence(
    speech: Sequence[Span], length_ms: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Breakpoints ``(times_ms, values)`` of the 0..1 speech-presence curve."""
    merged: list[list[float]] = []
    for span in sorted(speech, key=lambda s: s.start_ms):
        if merged and span.start_ms - merged[-1][1] < BRIDGE_MS:
            merged[-1][1] = max(merged[-1][1], span.end_ms)
        else:
            merged.append([span.start_ms, span.end_ms])
    times, values = [0.0], [0.0]
    for start, end in merged:
        rise = max(times[-1], start - ATTACK_MS)
        times += [rise, max(rise, start), max(rise, end), max(rise, end) + RELEASE_MS]
        values += [0.0, 1.0, 1.0, 0.0]
    times.append(max(times[-1], length_ms) + 1)
    values.append(0.0)
    return np.asarray(times), np.asarray(values)


def _fill(audio: Samples, n: int, loops: bool) -> Samples:
    """Cut ``audio`` to ``n`` samples, looping it (or padding with silence) if short."""
    if len(audio) >= n or not len(audio):
        return audio[:n] if len(audio) else np.zeros(n, np.float32)
    if not loops:
        return np.concatenate([audio, np.zeros(n - len(audio), np.float32)])
    out = np.resize(audio, n)
    fade = int(RATE * SEAM_FADE_MS / 1000)
    if abs(float(audio[-1]) - float(audio[0])) > 0.05 and len(audio) > 4 * fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        for seam in range(len(audio), n - fade, len(audio)):  # smooth a looping file's seam
            out[seam - fade : seam] *= ramp[::-1]
            out[seam : seam + fade] *= ramp
    return out


def _fades(n: int, level: Level) -> NDArray[np.float32]:
    """Equal-power fade in and out over ``n`` samples."""
    env = np.ones(n, np.float32)
    fin = min(n // 3, int(RATE * level.fade_in_ms / 1000))
    fout = min(n // 3, int(RATE * level.fade_out_ms / 1000))
    if fin:
        env[:fin] = np.sin(np.linspace(0, math.pi / 2, fin))
    if fout:
        env[n - fout :] *= np.cos(np.linspace(0, math.pi / 2, fout))
    return env


def _ms_to_samples(ms: float) -> int:
    return round(ms * RATE / 1000)


# ------------------------------------------------------------------ mixing


def render_layers(
    dialogue: Samples, placements: Sequence[Placement], speech: Sequence[Span]
) -> Layers:
    """Mix ``placements`` under ``dialogue`` (both at :data:`RATE`).

    Spans are in milliseconds from the dialogue's start. A cue that starts before
    zero moves the whole program later; one that ends after the dialogue extends it.
    """
    pad_ms = max([0.0, *(-p.span.start_ms for p in placements)])
    end_ms = max([len(dialogue) * 1000 / RATE, *(p.span.end_ms for p in placements)]) + pad_ms
    n = _ms_to_samples(end_ms)
    pad = _ms_to_samples(pad_ms)
    voice = np.zeros(n, np.float32)
    voice[pad : pad + len(dialogue)] = dialogue
    music, effects, background = (np.zeros(n, np.float32) for _ in range(3))

    speech_level = active_rms(dialogue)
    times, values = speech_presence(speech, end_ms)
    control = np.arange(0, end_ms + 1000 / CONTROL_RATE, 1000 / CONTROL_RATE)
    presence = np.interp(control, times + pad_ms, values)

    for p in placements:
        level = LEVELS[p.type]
        start = _ms_to_samples(p.span.start_ms + pad_ms)
        length = min(n, _ms_to_samples(p.span.end_ms + pad_ms)) - start
        if length <= 0:
            continue
        audio = _fill(p.audio, length, level.loops)
        own = active_rms(audio)
        match_db = 20 * math.log10(speech_level / own) if own and speech_level else 0.0
        peak = float(np.max(np.abs(audio))) or 1.0
        gain_db = min(p.gain_db + match_db, -20 * math.log10(peak))  # never past full scale
        sample_ms = (start + np.arange(length)) * 1000 / RATE
        duck = np.interp(sample_ms, control, presence) * level.duck_db
        env = (10 ** ((gain_db - duck) / 20)).astype(np.float32) * _fades(length, level)
        sound = audio * env
        (music if p.type in MUSIC_TYPES else effects)[start : start + length] += sound
        if p.type in BACKGROUND_TYPES:
            background[start : start + length] += sound

    return Layers(voice, music, effects, _under_speech(voice, background, speech, pad_ms))


def _under_speech(
    voice: Samples, background: Samples, speech: Sequence[Span], pad_ms: float
) -> float | None:
    """How many dB the background sits under the speech, measured while people talk."""
    v = b = 0.0
    for span in speech:
        lo, hi = _ms_to_samples(span.start_ms + pad_ms), _ms_to_samples(span.end_ms + pad_ms)
        v += float(np.sum(np.square(voice[lo:hi], dtype=np.float64)))
        b += float(np.sum(np.square(background[lo:hi], dtype=np.float64)))
    if not b or not v:
        return None
    return 10 * math.log10(v / b)


def cue_gain_db(type: CueType, intensity: float, style_level_db: float) -> float:
    """Return a cue's level against speech, before ducking."""
    return LEVELS[type].base_db + style_level_db + (intensity - 1.0) * INTENSITY_RANGE_DB


# ------------------------------------------------------------------ file IO


def decode(path: Path, rate: int = RATE) -> Samples:
    """Read any audio file as mono float32 at ``rate``.

    A mono 16-bit WAV already at ``rate`` (every built-in sound) is read directly;
    anything else goes through ffmpeg, which also resamples.
    """
    with_wave = _read_wav_float(path, rate)
    if with_wave is not None:
        return with_wave
    done = subprocess.run(
        [ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path),
         "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True,
        check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise AudioError(f"can't decode {path}: {done.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(done.stdout, dtype="<f4").astype(np.float32)


def _read_wav_float(path: Path, rate: int) -> Samples | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as src:
            if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, rate):
                return None
            frames = src.readframes(src.getnframes())
    except (wave.Error, EOFError):
        return None
    samples: Samples = (np.frombuffer(frames, dtype="<i2") / 32768.0).astype(np.float32)
    return samples


def _within_program(span: Span, timeline: Timeline) -> Span | None:
    """Cut ``span`` to :data:`PROGRAM_EDGE_MS` around the program; ``None`` if nothing is left."""
    start = max(span.start_ms, -PROGRAM_EDGE_MS)
    end = min(span.end_ms, timeline.length_ms + PROGRAM_EDGE_MS)
    return Span(start, end) if end > start else None


@dataclass(frozen=True, slots=True)
class ScoredMix:
    """Files written by :func:`mix_to_files`, and the measured balance."""

    mix: Path
    stems: dict[str, Path]
    duration_ms: int
    background_under_speech_db: float | None


def mix_to_files(
    dialogue_stem: Path,
    cue_sheet: CueSheet,
    timeline: Timeline,
    root: Path,
    out_dir: Path,
    style_level_db: float,
) -> ScoredMix:
    """Decode the dialogue and every cue's asset, mix, and write the mix and stems."""
    placements = []
    for cue in cue_sheet.cues:
        if cue.asset is None:
            raise AudioError(f"cue {cue.id} has no asset; resolve the cue sheet first")
        audio = decode(root / cue.asset.path)
        span = _within_program(timeline.cue_span(cue, asset_ms=len(audio) * 1000 / RATE), timeline)
        if span is None:
            continue
        gain = cue_gain_db(cue.type, cue.intensity, style_level_db)
        placements.append(Placement(cue.id, cue.type, span, audio, gain))
    layers = render_layers(decode(dialogue_stem), placements, timeline.speech())

    mix = layers.mix
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    scale = HEADROOM / peak if peak > HEADROOM else 1.0  # loudness is set when mastering
    stems_dir = out_dir / "stems"
    stems = {
        "dialogue": stems_dir / "dialogue.wav",
        "music": stems_dir / "music.wav",
        "effects": stems_dir / "effects.wav",
    }
    for name, path in stems.items():
        write_wav(path, getattr(layers, name) * scale)
    mixed = out_dir / "mix.wav"
    write_wav(mixed, mix * scale)
    return ScoredMix(
        mix=mixed,
        stems=stems,
        duration_ms=len(mix) * 1000 // RATE,
        background_under_speech_db=layers.background_under_speech_db,
    )
