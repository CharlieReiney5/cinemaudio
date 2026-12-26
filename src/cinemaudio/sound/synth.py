"""A small, deterministic synthesizer for the built-in starter library (SND-6).

Every asset in the starter library is made by a recipe in this module rather than
downloaded, so the library is free (CC0, written for this project), works offline,
needs no account, and its "source code" is right here to read and change.

Recipes are plain numpy: noise shaped in the frequency domain, additive and FM
tones, exponential envelopes, and a convolution reverb. Each recipe is seeded from
its name, so the same recipe always produces the same samples, which is what lets
rendered assets be cached by content hash like everything else.

Loops (music beds and ambiences) are built circularly: notes and reverb tails that
run past the end wrap around to the start, so a loop repeats without a seam.
"""

import io
import wave
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cinemaudio.cache import write_atomic

type Audio = NDArray[np.float32]
type Signal = NDArray[np.float64]

RATE = 44_100
"""Sample rate of every built-in asset and of the mixer."""

SYNTH_VERSION = "1"
"""Bump when any recipe changes, so cached renders are rebuilt."""


def midi(note: float) -> float:
    """Frequency in Hz of a MIDI note number (69 = A4 = 440 Hz)."""
    return float(440.0 * 2 ** ((note - 69) / 12))


class Synth:
    """Primitives bound to one sample rate and one seeded random generator."""

    def __init__(self, seed: str, rate: int = RATE) -> None:
        self.rate = rate
        self.rng = np.random.default_rng(zlib.crc32(seed.encode()))

    # ------------------------------------------------------------ basics

    def n(self, seconds: float) -> int:
        """Count the samples in ``seconds``."""
        return round(seconds * self.rate)

    def t(self, seconds: float) -> Signal:
        """Sample times for ``seconds`` of audio."""
        return np.arange(self.n(seconds)) / self.rate

    def silence(self, seconds: float) -> Signal:
        """Return a silent buffer to place sounds into."""
        return np.zeros(self.n(seconds))

    def white(self, seconds: float) -> Signal:
        """White noise."""
        return self.rng.standard_normal(self.n(seconds))

    def filtered(
        self, x: Signal, lo: float | None = None, hi: float | None = None, order: int = 2
    ) -> Signal:
        """Band-limit ``x`` with Butterworth-shaped magnitude curves, applied by FFT."""
        if len(x) == 0:
            return x
        spectrum = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), 1 / self.rate)
        gain = np.ones_like(freqs)
        if hi is not None:
            gain /= np.sqrt(1 + (freqs / hi) ** (2 * order))
        if lo is not None:
            with np.errstate(divide="ignore"):
                gain /= np.sqrt(1 + (lo / np.maximum(freqs, 1e-9)) ** (2 * order))
        return np.fft.irfft(spectrum * gain, len(x))

    def bands(self, x: Signal, *bands: tuple[float, float], order: int = 2) -> list[Signal]:
        """Filter ``x`` into several bands at once, sharing one forward FFT."""
        spectrum = np.fft.rfft(x)
        freqs = np.maximum(np.fft.rfftfreq(len(x), 1 / self.rate), 1e-9)
        out = []
        for lo, hi in bands:
            gain = 1 / np.sqrt(
                (1 + (freqs / hi) ** (2 * order)) * (1 + (lo / freqs) ** (2 * order))
            )
            out.append(np.fft.irfft(spectrum * gain, len(x)))
        return out

    def colored(self, seconds: float, slope: float) -> Signal:
        """Noise with a 1/f^slope power spectrum: 1 is pink, 2 is brown."""
        x = self.white(seconds)
        spectrum = np.fft.rfft(x)
        freqs = np.maximum(np.fft.rfftfreq(len(x), 1 / self.rate), 20.0)
        shaped = np.fft.irfft(spectrum / freqs ** (slope / 2), len(x))
        return shaped / (np.std(shaped) or 1.0)

    def smooth_noise(self, seconds: float, rate_hz: float) -> Signal:
        """Make a slow random curve in [0, 1] that changes about ``rate_hz`` times a second.

        It is drawn at a low control rate and interpolated, which is far cheaper than
        filtering noise at the audio rate and sounds the same for an envelope.
        """
        control = max(8 * rate_hz, 50.0)
        points = max(int(seconds * control) + 2, 4)
        rough = self.rng.standard_normal(points)
        spectrum = np.fft.rfft(rough)
        freqs = np.fft.rfftfreq(points, 1 / control)
        curve = np.fft.irfft(spectrum / np.sqrt(1 + (freqs / rate_hz) ** 8), points)
        curve = np.interp(self.t(seconds), np.arange(points) / control, curve)
        low, high = curve.min(), curve.max()
        return (curve - low) / ((high - low) or 1.0)

    def decay(self, seconds: float, t60: float) -> Signal:
        """Make an exponential decay that falls 60 dB over ``t60`` seconds."""
        return np.exp(-6.9 * self.t(seconds) / t60)

    def envelope(self, seconds: float, attack: float, release: float) -> Signal:
        """Linear-in-dB-ish attack and release around a sustained middle."""
        count = self.n(seconds)
        env = np.ones(count)
        a, r = min(self.n(attack), count), min(self.n(release), count)
        if a:
            env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
        if r:
            env[count - r :] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
        return env

    # ------------------------------------------------------------ tones

    def tone(
        self,
        freq: float,
        seconds: float,
        *,
        harmonics: int = 8,
        rolloff: float = 1.6,
        detune_cents: float = 4.0,
        vibrato: float = 0.0,
    ) -> Signal:
        """Make a soft string-like tone: two detuned voices of decaying harmonics."""
        t = self.t(seconds)
        wobble = 1 + vibrato * np.sin(2 * np.pi * 5.2 * t + self.rng.uniform(0, 6.3))
        cycles = 2 * np.pi * np.cumsum(wobble) / self.rate  # phase of a 1 Hz partial
        out = np.zeros_like(t)
        for cents in (-detune_cents, detune_cents):
            base = freq * 2 ** (cents / 1200)
            for h in range(1, harmonics + 1):
                if base * h > self.rate / 2.2:
                    break
                out += np.sin(cycles * (base * h) + self.rng.uniform(0, 6.3)) / h**rolloff
        return out / 2

    def pluck(self, freq: float, seconds: float, *, t60: float = 0.6) -> Signal:
        """Make a plucked string: bright attack, upper harmonics dying first."""
        t = self.t(seconds)
        out = np.zeros_like(t)
        for h in range(1, 10):
            if freq * h > self.rate / 2.2:
                break
            out += np.sin(2 * np.pi * freq * h * t) / h**1.3 * np.exp(-6.9 * t * h**0.7 / t60)
        return out

    def bell(
        self,
        freq: float,
        seconds: float,
        *,
        ratio: float = 1.4,
        index: float = 3.0,
        t60: float = 2.5,
    ) -> Signal:
        """Make an FM bell: the modulation index decays with the amplitude, so it mellows."""
        t = self.t(seconds)
        env = np.exp(-6.9 * t / t60)
        modulator = index * env * np.sin(2 * np.pi * freq * ratio * t)
        return np.sin(2 * np.pi * freq * t + modulator) * env

    def thud(self, freq: float, seconds: float = 0.25, *, t60: float = 0.12) -> Signal:
        """Make a low body hit: a sine whose pitch drops as it decays."""
        t = self.t(seconds)
        sweep = freq * (1 + 0.8 * np.exp(-t / 0.02))
        return np.sin(2 * np.pi * np.cumsum(sweep) / self.rate) * np.exp(-6.9 * t / t60)

    def click(self, lo: float, hi: float, *, t60: float = 0.01, seconds: float = 0.06) -> Signal:
        """Make a short band-limited noise burst: clicks, crackles, heel strikes."""
        burst = self.white(seconds) * self.decay(seconds, t60)
        return self.filtered(burst, lo, hi, order=2)

    def chord(
        self,
        notes: Sequence[float],
        seconds: float,
        *,
        attack: float,
        release: float,
        rolloff: float = 1.6,
        vibrato: float = 0.0,
    ) -> Signal:
        """Play several :meth:`tone` notes (MIDI numbers) under one envelope."""
        out = sum(
            (self.tone(midi(m), seconds, rolloff=rolloff, vibrato=vibrato) for m in notes),
            self.silence(seconds),
        )
        return out * self.envelope(seconds, attack, release) / max(len(notes), 1)

    # ------------------------------------------------------------ space and placement

    def reverb(
        self, x: Signal, t60: float, mix: float, *, loop: bool = False, damp: float = 4000.0
    ) -> Signal:
        """Convolve with a decaying-noise room. ``loop=True`` wraps the tail around."""
        ir = self.white(t60) * self.decay(t60, t60)
        ir = self.filtered(ir, 120, damp, order=1)
        ir /= np.sqrt(np.sum(ir**2)) or 1.0
        if loop:
            wet = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir, len(x)), len(x))
            return (1 - mix) * x + mix * wet * 3
        size = len(x) + len(ir)
        wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)
        dry = np.pad(x, (0, len(ir)))
        return (1 - mix) * dry + mix * wet * 3

    def place(
        self, out: Signal, sound: Signal, at: float, gain: float = 1.0, *, wrap: bool = False
    ) -> None:
        """Add ``sound`` into ``out`` starting at ``at`` seconds."""
        start = self.n(at)
        if wrap:
            index = (start + np.arange(len(sound))) % len(out)
            np.add.at(out, index, sound * gain)
            return
        end = min(len(out), start + len(sound))
        if end > start >= 0:
            out[start:end] += sound[: end - start] * gain


def layer(*sounds: Signal) -> Signal:
    """Sum sounds of different lengths, all starting together."""
    out = np.zeros(max(len(x) for x in sounds))
    for x in sounds:
        out[: len(x)] += x
    return out


def finish(x: Signal, peak: float = 0.89) -> Audio:
    """Remove DC, scale to ``peak`` and return float32."""
    x = x - np.mean(x)
    top = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (peak / top) if top else x).astype(np.float32)


def trim_tail(x: Signal, rate: int, floor_db: float = -60.0) -> Signal:
    """Cut silence off the end of a one-shot, keeping a short fade."""
    if not len(x):
        return x
    level = np.abs(x) / (np.max(np.abs(x)) or 1.0)
    loud = np.nonzero(level > 10 ** (floor_db / 20))[0]
    end = int(loud[-1]) + 1 if len(loud) else len(x)
    fade = min(end, rate // 50)
    out = x[:end].copy()
    out[end - fade :] *= np.linspace(1, 0, fade)
    return out


def to_pcm16(x: NDArray[np.floating]) -> bytes:
    """Convert float samples in [-1, 1] to little-endian 16-bit PCM, clipping the rest."""
    pcm: bytes = (np.clip(x, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()
    return pcm


def wav_bytes(x: NDArray[np.floating], rate: int = RATE) -> bytes:
    """Float samples as the bytes of a mono 16-bit WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(to_pcm16(x))
    return buffer.getvalue()


def write_wav(path: Path, x: NDArray[np.floating], rate: int = RATE) -> None:
    """Write float samples as a mono 16-bit WAV, atomically."""
    write_atomic(path, wav_bytes(x, rate))


# ======================================================================== recipes

Recipe = Callable[[Synth], Audio]
RECIPES: dict[str, Recipe] = {}


def recipe(name: str) -> Callable[[Recipe], Recipe]:
    """Register a recipe under ``name``; the library manifest refers to it by name."""

    def add(func: Recipe) -> Recipe:
        RECIPES[name] = func
        return func

    return add


def render_recipe(name: str, rate: int = RATE) -> Audio:
    """Run recipe ``name``; the same name always yields the same samples."""
    return RECIPES[name](Synth(name, rate))


def _pad_progression(
    s: Synth, chords: Sequence[Sequence[int]], beat: float, *, hi: float, bright: float = 1.6
) -> Signal:
    """Make a looping pad: each chord swells in and overlaps the next one."""
    length = beat * len(chords)
    out = s.silence(length)
    for i, notes in enumerate(chords):
        voice = s.chord(notes, beat + 2.0, attack=1.6, release=2.0, rolloff=bright, vibrato=0.002)
        s.place(out, voice, i * beat, wrap=True)
    return s.filtered(out, 60, hi, order=2)


@recipe("bed_warm")
def _bed_warm(s: Synth) -> Audio:
    """D major, I-vi-IV-V twice, with a few soft celesta notes on top."""
    chords = [
        (50, 57, 62, 66), (47, 54, 62, 66), (43, 55, 62, 67), (45, 52, 61, 64),
        (50, 57, 62, 66), (42, 54, 61, 66), (43, 55, 59, 67), (45, 57, 61, 64),
    ]  # fmt: skip
    beat = 4.0
    out = _pad_progression(s, chords, beat, hi=2200)
    for i, notes in enumerate(chords):
        top = notes[-1] + 12
        s.place(
            out,
            s.bell(midi(top), 3.0, ratio=3.5, index=1.2, t60=2.0),
            i * beat + 1.0,
            0.12,
            wrap=True,
        )
    return finish(s.reverb(out, 2.6, 0.35, loop=True))


@recipe("bed_intrigue")
def _bed_intrigue(s: Synth) -> Audio:
    """Make a minor at 96 bpm: walking pizzicato bass and off-beat plucks over a low pad."""
    bars = [(45, 52, 60, 64), (50, 57, 62, 65), (52, 56, 59, 62), (45, 52, 60, 64),
            (41, 53, 60, 65), (50, 57, 62, 65), (52, 56, 62, 64), (45, 52, 57, 60)]  # fmt: skip
    eighth = 60 / 96 / 2
    bar = eighth * 8
    out = s.silence(bar * len(bars))
    for i, notes in enumerate(bars):
        start = i * bar
        root = notes[0] - 12
        for step, note in enumerate((root, root + 7, root + 12, root + 7)):
            s.place(
                out, s.pluck(midi(note), 0.9, t60=0.5), start + step * 2 * eighth, 0.9, wrap=True
            )
        for step in (1, 3, 5, 7):
            note = notes[1 + (step // 2) % 3]
            s.place(out, s.pluck(midi(note), 0.6, t60=0.3), start + step * eighth, 0.35, wrap=True)
    pad = _pad_progression(s, [(n[0], n[1]) for n in bars], bar, hi=900, bright=2.0)
    return finish(s.reverb(s.filtered(out, 50, 3500) + 0.5 * pad, 1.8, 0.3, loop=True))


@recipe("bed_tense")
def _bed_tense(s: Synth) -> Audio:
    """Make a low D drone, a trembling string cluster that swells, and a slow heartbeat."""
    length = 24.0
    t = s.t(length)
    drone = s.tone(midi(38), length, rolloff=1.2) + 0.7 * s.tone(midi(45), length, rolloff=1.4)
    drone = s.filtered(drone, 30, 700)
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / 12) ** 2
    tremolo = 0.6 + 0.4 * np.sin(2 * np.pi * 11 * t)
    cluster = sum(
        (s.tone(midi(m), length, rolloff=1.8, vibrato=0.003) for m in (62, 63, 69)),
        s.silence(length),
    )
    out = drone + 0.35 * s.filtered(cluster, 200, 3000) * tremolo * swell
    for beat in np.arange(0, length, 1.0):
        s.place(out, s.thud(52, 0.3, t60=0.18), beat, 1.4, wrap=True)
        s.place(out, s.thud(48, 0.3, t60=0.15), beat + 0.27, 0.9, wrap=True)
    return finish(s.reverb(out, 2.2, 0.3, loop=True))


@recipe("bed_somber")
def _bed_somber(s: Synth) -> Audio:
    """D minor, slow and dark: i-VI-iv-V."""
    chords = [
        (38, 50, 57, 62, 65),
        (34, 50, 58, 62, 65),
        (43, 50, 55, 62, 67),
        (45, 52, 57, 61, 64),
    ] * 2
    out = _pad_progression(s, chords, 4.5, hi=1300, bright=1.9)
    return finish(s.reverb(out, 3.0, 0.4, loop=True))


def _ostinato(
    s: Synth,
    out: Signal,
    notes: Sequence[int],
    step: float,
    *,
    gain: float,
    t60: float,
    every: int = 1,
) -> None:
    """Pluck ``notes`` in turn, one every ``step`` seconds, around the whole loop."""
    count = round(len(out) / s.rate / step)
    for i in range(0, count, every):
        note = notes[i % len(notes)]
        s.place(out, s.pluck(midi(note), max(0.4, t60 * 1.5), t60=t60), i * step, gain, wrap=True)


def _pulse(
    s: Synth, out: Signal, beat: float, *, freq: float, gain: float, accent: int = 0
) -> None:
    """Low drum hits every ``beat`` seconds; every ``accent``-th one is louder."""
    count = round(len(out) / s.rate / beat)
    for i in range(count):
        loud = accent and i % accent == 0
        s.place(out, s.thud(freq, 0.3, t60=0.16), i * beat, 1.3 if loud else 0.8, wrap=True)


@recipe("bed_calm")
def _bed_calm(s: Synth) -> Audio:
    """Make a still C major pad, Cmaj7 to Fmaj7, with a rare bell far off."""
    chords = [(48, 55, 59, 64), (53, 57, 60, 64), (48, 55, 59, 64), (45, 52, 59, 64)]
    beat = 6.0
    out = _pad_progression(s, chords, beat, hi=1600, bright=2.0)
    for i in (0, 2):
        s.place(out, s.bell(midi(76), 4.0, ratio=2.0, index=0.8, t60=3.0), i * beat + 2.5, 0.06,
                wrap=True)  # fmt: skip
    return finish(s.reverb(out, 3.5, 0.45, loop=True))


@recipe("bed_calm_flow")
def _bed_calm_flow(s: Synth) -> Audio:
    """Make a slow, soft arpeggio in G major over a quiet pad: calm, but moving."""
    chords = [(43, 55, 59, 62), (40, 52, 55, 59), (36, 48, 55, 60), (38, 50, 54, 57)]
    beat = 5.0
    out = _pad_progression(s, chords, beat, hi=1400, bright=2.0) * 0.7
    for i, notes in enumerate(chords):
        arp = [*notes[1:], notes[1] + 12]
        for k, note in enumerate(arp * 2):
            s.place(out, s.pluck(midi(note + 12), 1.6, t60=1.1), i * beat + k * beat / 8, 0.22,
                    wrap=True)  # fmt: skip
    return finish(s.reverb(out, 3.0, 0.4, loop=True))


@recipe("bed_warm_lift")
def _bed_warm_lift(s: Synth) -> Audio:
    """Make the fireside chords with a light pizzicato pulse at 84 bpm: warm, on the move."""
    chords = [(50, 57, 62, 66), (43, 55, 62, 67), (47, 54, 62, 66), (45, 52, 61, 64)] * 2
    beat = 60 / 84 * 4
    out = _pad_progression(s, chords, beat, hi=2200)
    for i, notes in enumerate(chords):
        figure = [notes[0], notes[2], notes[1] + 12, notes[2]]
        for k, note in enumerate(figure):
            s.place(out, s.pluck(midi(note), 0.8, t60=0.45), i * beat + k * beat / 4, 0.5,
                    wrap=True)  # fmt: skip
    return finish(s.reverb(out, 2.4, 0.3, loop=True))


@recipe("bed_playful")
def _bed_playful(s: Synth) -> Audio:
    """Make bouncing staccato plucks in F major at 112 bpm, with a skipping bass."""
    eighth = 60 / 112 / 2
    bars = [(41, 65, 69, 72), (46, 65, 70, 74), (48, 64, 67, 72), (41, 65, 69, 72)] * 2
    out = s.silence(eighth * 8 * len(bars))
    for i, notes in enumerate(bars):
        start = i * eighth * 8
        for k, note in enumerate((notes[0], notes[0] + 7, notes[0] + 12, notes[0] + 7)):
            s.place(out, s.pluck(midi(note - 12), 0.7, t60=0.35), start + k * 2 * eighth, 0.8,
                    wrap=True)  # fmt: skip
        for k, step in enumerate((1, 2, 4, 5, 7)):
            note = notes[1 + k % 3]
            s.place(out, s.pluck(midi(note), 0.4, t60=0.18), start + step * eighth, 0.4,
                    wrap=True)  # fmt: skip
    return finish(s.reverb(s.filtered(out, 60, 5000), 1.4, 0.22, loop=True))


@recipe("bed_playful_bright")
def _bed_playful_bright(s: Synth) -> Audio:
    """Make a quick, cheeky C major figure at 132 bpm with bell sparkles: high spirits."""
    eighth = 60 / 132 / 2
    bars = [(48, 72, 76, 79), (53, 72, 77, 81), (55, 71, 74, 79), (48, 72, 76, 79)] * 2
    out = s.silence(eighth * 8 * len(bars))
    for i, notes in enumerate(bars):
        start = i * eighth * 8
        for k in range(4):
            s.place(out, s.pluck(midi(notes[0] - 12 + (7 if k % 2 else 0)), 0.5, t60=0.25),
                    start + k * 2 * eighth, 0.8, wrap=True)  # fmt: skip
        for step in range(8):
            note = notes[1 + (step * 2) % 3]
            s.place(out, s.pluck(midi(note), 0.3, t60=0.12), start + step * eighth, 0.32,
                    wrap=True)  # fmt: skip
        s.place(out, s.bell(midi(notes[-1] + 12), 1.5, ratio=3.5, index=1.0, t60=0.8),
                start + 6 * eighth, 0.08, wrap=True)  # fmt: skip
    return finish(s.reverb(s.filtered(out, 70, 6000), 1.2, 0.2, loop=True))


@recipe("bed_romantic")
def _bed_romantic(s: Synth) -> Audio:
    """Make lush, slow strings in E-flat major with a gentle vibrato: tender, longing."""
    chords = [
        (51, 58, 63, 67, 70),
        (48, 55, 63, 67, 72),
        (44, 56, 60, 63, 68),
        (46, 53, 58, 62, 65),
    ]
    beat = 5.5
    out = s.silence(beat * len(chords))
    for i, notes in enumerate(chords):
        voice = s.chord(notes, beat + 2.5, attack=2.2, release=2.5, rolloff=1.5, vibrato=0.004)
        s.place(out, voice, i * beat, wrap=True)
    return finish(s.reverb(s.filtered(out, 60, 2600, order=2), 3.2, 0.42, loop=True))


@recipe("bed_romantic_swell")
def _bed_romantic_swell(s: Synth) -> Audio:
    """Make the tender strings with a singing top line that rises and falls."""
    chords = [(51, 58, 63, 67), (48, 55, 63, 67), (44, 56, 60, 63), (46, 53, 58, 62)] * 2
    melody = [79, 77, 75, 74, 75, 79, 82, 77]
    beat = 4.0
    out = _pad_progression(s, chords, beat, hi=2400, bright=1.5)
    for i, note in enumerate(melody):
        line = s.tone(midi(note), beat + 1.0, rolloff=1.3, vibrato=0.005)
        s.place(out, line * s.envelope(beat + 1.0, 0.8, 1.6), i * beat, 0.18, wrap=True)
    return finish(s.reverb(out, 3.0, 0.4, loop=True))


@recipe("bed_intrigue_low")
def _bed_intrigue_low(s: Synth) -> Audio:
    """Make a hushed A minor: a low pad and a few slow, questioning plucks."""
    chords = [(45, 52, 57, 60), (41, 53, 57, 60), (40, 52, 56, 59), (45, 52, 57, 64)]
    beat = 5.0
    out = _pad_progression(s, chords, beat, hi=900, bright=2.0) * 0.9
    _ostinato(s, out, [57, 60, 64, 63, 59, 56], beat / 3, gain=0.3, t60=0.7, every=2)
    return finish(s.reverb(out, 2.6, 0.38, loop=True))


@recipe("bed_tense_low")
def _bed_tense_low(s: Synth) -> Audio:
    """Make a low, slowly breathing drone with a faint high cluster: quiet dread."""
    length = 30.0
    t = s.t(length)
    drone = s.filtered(s.tone(midi(37), length, rolloff=1.3), 30, 500)
    breath = 0.6 + 0.4 * np.sin(2 * np.pi * t / 15) ** 2
    cluster = sum(
        (s.tone(midi(m), length, rolloff=2.0, vibrato=0.002) for m in (73, 74)),
        s.silence(length),
    )
    out = drone * breath + 0.12 * s.filtered(cluster, 400, 3000) * (1 - breath + 0.3)
    return finish(s.reverb(out, 3.0, 0.4, loop=True))


@recipe("bed_action")
def _bed_action(s: Synth) -> Audio:
    """Make a driving D minor ostinato at 140 bpm over low drum hits: pursuit."""
    eighth = 60 / 140 / 2
    length = eighth * 64
    out = s.silence(length)
    _ostinato(s, out, [50, 50, 53, 50, 57, 50, 55, 53], eighth, gain=0.55, t60=0.2)
    _pulse(s, out, eighth * 2, freq=55, gain=0.8, accent=4)
    low = s.filtered(s.tone(midi(38), length, rolloff=1.4), 30, 400)
    return finish(s.reverb(s.filtered(out, 40, 5000) + 0.3 * low, 1.2, 0.18, loop=True))


@recipe("bed_action_peak")
def _bed_action_peak(s: Synth) -> Audio:
    """Make the pursuit at full tilt: 152 bpm, doubled drums and a tremolo cluster."""
    eighth = 60 / 152 / 2
    length = eighth * 64
    t = s.t(length)
    out = s.silence(length)
    _ostinato(s, out, [50, 53, 57, 53, 50, 56, 53, 56], eighth, gain=0.55, t60=0.18)
    _pulse(s, out, eighth, freq=52, gain=0.8, accent=4)
    cluster = sum((s.tone(midi(m), length, rolloff=1.8) for m in (62, 63, 68)), s.silence(length))
    out += 0.25 * s.filtered(cluster, 300, 3500) * (0.6 + 0.4 * np.sin(2 * np.pi * 12 * t))
    return finish(s.reverb(s.filtered(out, 40, 6000), 1.0, 0.16, loop=True))


@recipe("bed_somber_deep")
def _bed_somber_deep(s: Synth) -> Audio:
    """Make a very slow, low B-flat minor: grief that barely moves."""
    chords = [
        (34, 46, 53, 58, 61),
        (30, 46, 54, 58, 61),
        (39, 46, 51, 58, 63),
        (41, 48, 53, 57, 60),
    ]
    out = _pad_progression(s, chords, 7.0, hi=900, bright=2.2)
    return finish(s.reverb(out, 3.8, 0.45, loop=True))


# ------------------------------------------------------------------- stingers


@recipe("sting_reveal")
def _sting_reveal(s: Synth) -> Audio:
    """Make a low boom under a D minor chord that blooms and rings out."""
    out = s.silence(5.0)
    boom = s.thud(42, 2.0, t60=1.6) + 0.3 * s.filtered(s.white(2.0) * s.decay(2.0, 0.4), hi=300)
    s.place(out, boom, 0.0)
    s.place(
        out, s.chord((50, 57, 62, 65, 69), 4.5, attack=0.05, release=3.0, rolloff=1.5), 0.02, 0.8
    )
    return finish(trim_tail(s.reverb(out, 2.8, 0.4), s.rate))


@recipe("sting_transition")
def _sting_transition(s: Synth) -> Audio:
    """Make a soft celesta arpeggio over a short D major chord: a gentle page turn."""
    out = s.silence(4.0)
    for i, note in enumerate((74, 78, 81, 86)):
        s.place(out, s.bell(midi(note), 3.0, ratio=3.5, index=1.4, t60=2.2), 0.18 * i, 0.5)
    s.place(out, s.chord((50, 57, 62, 66), 3.5, attack=0.4, release=2.5), 0.0, 0.6)
    return finish(trim_tail(s.reverb(out, 2.4, 0.35), s.rate))


@recipe("sting_suspense")
def _sting_suspense(s: Synth) -> Audio:
    """Make a string cluster that swells for two seconds and cuts off into a boom."""
    rise = 2.0
    cluster = s.chord(
        (50, 51, 56, 62, 63), rise, attack=rise, release=0.02, rolloff=1.4, vibrato=0.004
    )
    cluster *= 0.6 + 0.4 * np.sin(2 * np.pi * 12 * s.t(rise))
    out = s.silence(5.0)
    s.place(out, cluster, 0.0)
    s.place(out, s.thud(40, 2.0, t60=1.4), rise, 1.2)
    return finish(trim_tail(s.reverb(out, 2.6, 0.4), s.rate))


# ------------------------------------------------------------------- ambiences


def _crackles(s: Synth, length: float, per_second: float) -> Signal:
    """Fire crackle: sparse, clustered clicks and the odd bigger pop."""
    out = s.silence(length)
    count = int(per_second * length)
    for at in np.sort(s.rng.uniform(0, length, count)):
        size = float(s.rng.lognormal(-1.2, 0.7))
        if s.rng.random() < 0.08:
            s.place(out, s.click(500, 2500, t60=0.05), float(at), size * 1.5, wrap=True)
        else:
            s.place(
                out,
                s.click(1500, 7000, t60=float(s.rng.uniform(0.004, 0.02))),
                float(at),
                size,
                wrap=True,
            )
    return out


@recipe("amb_fireplace")
def _amb_fireplace(s: Synth) -> Audio:
    """Make a sitting-room fire: low roar, crackle, and a mantel clock ticking."""
    length = 30.0
    roar = s.filtered(s.colored(length, 2.0), 40, 500) * (0.4 + 0.6 * s.smooth_noise(length, 0.6))
    out = 0.5 * roar + _crackles(s, length, 7)
    for i, at in enumerate(np.arange(0, length, 1.0)):
        tick = s.click(2500, 5000, t60=0.004) if i % 2 else s.click(1500, 3200, t60=0.006)
        s.place(out, tick, float(at), 0.12, wrap=True)
    out += 0.08 * s.filtered(s.colored(length, 1.0), 80, 1500)
    return finish(s.reverb(out, 0.7, 0.2, loop=True))


def _hooves(
    s: Synth, length: float, start: float, interval: float, gain: float, out: Signal, *, wrap: bool
) -> None:
    """Make a two-beat trot: clip-clop pairs every ``interval`` seconds."""
    for at in np.arange(start, start + length, interval):
        for offset, level in ((0.0, 1.0), (0.16, 0.7)):
            jitter = float(s.rng.normal(0, 0.008))
            clop = layer(s.click(500, 3000, t60=0.025), 0.6 * s.thud(330, 0.08, t60=0.04))
            s.place(out, clop, float(at) + offset + jitter, gain * level, wrap=wrap)


@recipe("amb_street")
def _amb_street(s: Synth) -> Audio:
    """Make a Victorian street at dusk: distant rumble, wind, and a cab passing far off."""
    length = 30.0
    rumble = s.filtered(s.colored(length, 2.0), 30, 250) * (0.5 + 0.5 * s.smooth_noise(length, 0.2))
    wind = s.filtered(s.colored(length, 1.0), 300, 1800) * s.smooth_noise(length, 0.15) * 0.25
    out = rumble + wind
    distant = s.silence(length)
    _hooves(s, 9.0, 4.0, 0.55, 0.25, distant, wrap=True)
    _hooves(s, 7.0, 19.0, 0.6, 0.18, distant, wrap=True)
    out += s.filtered(distant, 100, 1400)
    return finish(s.reverb(out, 1.6, 0.35, loop=True))


@recipe("amb_room_tone")
def _amb_room_tone(s: Synth) -> Audio:
    """Make a quiet room: air and a faint low hum of the house."""
    length = 20.0
    out = s.filtered(s.colored(length, 1.5), 40, 2500) * (0.8 + 0.2 * s.smooth_noise(length, 0.3))
    return finish(out)


@recipe("amb_rain")
def _amb_rain(s: Synth) -> Audio:
    """Steady rain on a window, with drops."""
    length = 30.0
    out = s.filtered(s.colored(length, 1.0), 400, 8000) * (0.7 + 0.3 * s.smooth_noise(length, 0.4))
    for at in s.rng.uniform(0, length, int(length * 25)):
        s.place(
            out,
            s.click(2000, 9000, t60=0.008),
            float(at),
            float(s.rng.uniform(0.2, 1.0)),
            wrap=True,
        )
    return finish(s.reverb(out, 0.8, 0.2, loop=True))


def _babble(
    s: Synth, length: float, voices: int, *, f0: tuple[float, float], syllables: float
) -> Signal:
    """Many voices too far off to make out: buzzing sources through moving vowels."""
    out = s.silence(length)
    for _ in range(voices):
        pitch = s.rng.uniform(*f0) * (1 + 0.06 * (s.smooth_noise(length, 2.0) - 0.5))
        phase = np.cumsum(pitch) / s.rate
        source = 2 * (phase % 1.0) - 1 + 0.3 * s.white(length)
        vowel_a, vowel_b = s.bands(
            source,
            (s.rng.uniform(300, 700), s.rng.uniform(900, 1300)),
            (s.rng.uniform(250, 450), s.rng.uniform(1800, 2600)),
        )
        mix = s.smooth_noise(length, syllables)
        talk = (s.smooth_noise(length, syllables * 1.7) > 0.35).astype(float)
        talk = _smooth_edges(talk, round(s.rate * 0.04))
        out += (vowel_a * mix + vowel_b * (1 - mix)) * talk * s.rng.uniform(0.4, 1.0)
    return s.filtered(out, 120, 3200)


def _smooth_edges(gate: Signal, width: int) -> Signal:
    """Soften an on/off gate with a moving average ``width`` samples wide."""
    sums: Signal = np.cumsum(np.concatenate([np.zeros(width), gate]))
    smoothed: Signal = (sums[width:] - sums[:-width]) / width
    return smoothed


@recipe("amb_crowd")
def _amb_crowd(s: Synth) -> Audio:
    """Make a crowd murmuring in the street, heard from across the road."""
    length = 24.0
    out = _babble(s, length, 14, f0=(95, 240), syllables=4.0)
    out += 0.4 * s.filtered(s.colored(length, 2.0), 30, 300)
    return finish(s.reverb(out, 1.4, 0.45, loop=True))


# ------------------------------------------------------------------- spot effects


@recipe("sfx_carriage_arrives")
def _sfx_carriage_arrives(s: Synth) -> Audio:
    """Make a pair of horses trotting up, wheels grinding against the curb, and a stop."""
    length = 6.0
    out = s.silence(length)
    times = []
    at, interval = 0.0, 0.42
    while at < 4.0:
        times.append(at)
        at += interval
        interval *= 1.07 if at > 2.6 else 1.0
    for i, beat in enumerate(times):
        level = min(1.0, 0.35 + 0.65 * beat / 2.0)
        for offset, accent in ((0.0, 1.0), (0.15, 0.75)):
            clop = layer(
                s.click(500, 3200, t60=0.03), 0.7 * s.thud(300 + 40 * (i % 2), 0.09, t60=0.04)
            )
            s.place(out, clop, beat + offset + float(s.rng.normal(0, 0.006)), level * accent)
    t = s.t(length)
    wheels_env = np.clip(t / 1.5, 0, 1) * np.clip((4.4 - t) / 0.6, 0, 1)
    wheels = s.filtered(s.colored(length, 2.0), 30, 350) * (0.6 + 0.4 * s.smooth_noise(length, 9.0))
    grind = s.filtered(s.white(length), 900, 2600) * s.smooth_noise(length, 14.0)
    grind_env = np.exp(-((t - 4.1) ** 2) / 0.05)
    out += 0.9 * wheels * wheels_env + 0.25 * grind * (0.3 * wheels_env + grind_env)
    return finish(trim_tail(s.reverb(out, 0.9, 0.18), s.rate))


@recipe("sfx_carriage_wheels")
def _sfx_carriage_wheels(s: Synth) -> Audio:
    """Wheels rumbling closer down a cobbled street."""
    length = 5.0
    t = s.t(length)
    rumble = s.filtered(s.colored(length, 2.0), 30, 400) * (
        0.5 + 0.5 * s.smooth_noise(length, 11.0)
    )
    out = rumble * np.clip(t / 4.0, 0, 1) ** 1.5 * s.envelope(length, 0.05, 0.6)
    _hooves(s, 4.2, 0.3, 0.5, 0.15, out, wrap=False)
    return finish(s.reverb(out, 1.0, 0.25)[: len(out)])


@recipe("sfx_door_bell")
def _sfx_door_bell(s: Synth) -> Audio:
    """Make a sharp pull at the bell: a small spring-hung bell jangling, then ringing out."""
    out = s.silence(3.0)
    for i in range(6):
        s.place(
            out,
            s.bell(1580 * float(s.rng.uniform(0.995, 1.005)), 2.5, ratio=2.76, index=1.6, t60=1.8),
            0.085 * i,
            0.9**i,
        )
    return finish(trim_tail(s.reverb(out, 1.0, 0.25), s.rate))


@recipe("sfx_footsteps_stairs")
def _sfx_footsteps_stairs(s: Synth) -> Audio:
    """Slow, heavy steps coming up wooden stairs and along a passage."""
    count, gap = 9, 0.72
    out = s.silence(count * gap + 1.0)
    for i in range(count):
        level = 10 ** ((-14 + 14 * i / (count - 1)) / 20)
        step = layer(
            1.1 * s.thud(float(s.rng.uniform(70, 95)), 0.3, t60=0.12),
            0.5 * s.click(800, 4000, t60=0.015),
        )
        if s.rng.random() < 0.4:
            step = layer(
                step, 0.15 * s.filtered(s.white(0.3) * s.envelope(0.3, 0.05, 0.2), 600, 1400)
            )
        s.place(out, step, i * gap + float(s.rng.normal(0, 0.02)), level)
    return finish(trim_tail(s.reverb(out, 0.8, 0.2), s.rate))


def _knock(s: Synth) -> Signal:
    return layer(
        s.thud(170, 0.2, t60=0.09),
        0.5 * s.thud(420, 0.15, t60=0.05),
        0.3 * s.click(900, 2500, t60=0.02),
    )


@recipe("sfx_door_knock")
def _sfx_door_knock(s: Synth) -> Audio:
    """Make a loud, authoritative tap: three heavy raps on a wooden door."""
    out = s.silence(1.6)
    for i, level in enumerate((1.0, 0.9, 1.0)):
        s.place(out, _knock(s), 0.27 * i, level)
    return finish(trim_tail(s.reverb(out, 0.6, 0.15), s.rate))


@recipe("sfx_door_open")
def _sfx_door_open(s: Synth) -> Audio:
    """Make a latch clicks and an old door creaks open."""
    length = 2.2
    out = s.silence(length)
    s.place(out, s.click(1500, 6000, t60=0.01), 0.0, 0.8)
    s.place(out, s.click(1000, 4000, t60=0.015), 0.09, 0.6)
    creak_len = 1.4
    impulses = s.silence(creak_len)
    at = 0.0
    while at < creak_len:
        impulses[s.n(at)] = float(s.rng.uniform(0.5, 1.0))
        at += 1 / float(s.rng.uniform(35, 110))
    creak = s.filtered(impulses, 500, 2200, order=3) * s.envelope(creak_len, 0.15, 0.4)
    s.place(out, creak, 0.25, 2.5)
    return finish(trim_tail(s.reverb(out, 0.7, 0.2), s.rate))


@recipe("sfx_scuffle")
def _sfx_scuffle(s: Synth) -> Audio:
    """Make a street brawl: blows, sticks clacking, boots scraping."""
    length = 4.5
    out = s.filtered(s.white(length), 300, 3000) * s.smooth_noise(length, 6.0) * 0.12
    for at in np.sort(s.rng.uniform(0.1, 4.0, 16)):
        kind = s.rng.random()
        if kind < 0.5:
            hit = layer(
                s.thud(float(s.rng.uniform(70, 110)), 0.2, t60=0.07),
                0.4 * s.click(500, 3000, t60=0.02),
            )
        elif kind < 0.8:
            hit = layer(s.click(1500, 5000, t60=0.015), 0.5 * s.thud(900, 0.08, t60=0.03))
        else:
            hit = s.filtered(s.white(0.2), 800, 3000) * s.envelope(0.2, 0.08, 0.1) * 0.6
        s.place(out, hit, float(at), float(s.rng.uniform(0.5, 1.0)))
    return finish(trim_tail(s.reverb(out, 0.9, 0.2), s.rate))


@recipe("sfx_crowd_shout")
def _sfx_crowd_shout(s: Synth) -> Audio:
    """Make a crowd taking up a cry: voices rising together, then scattering."""
    length = 4.0
    out = _babble(s, length, 16, f0=(180, 360), syllables=3.0)
    t = s.t(length)
    out *= np.clip(t / 0.4, 0, 1) * np.clip((length - t) / 1.6, 0, 1) ** 1.5
    return finish(trim_tail(s.reverb(out, 1.4, 0.4), s.rate))


@recipe("sfx_smoke_rocket")
def _sfx_smoke_rocket(s: Synth) -> Audio:
    """Make a fizzing fuse, a whoosh and a pop, then smoke hissing out."""
    length = 3.5
    t = s.t(length)
    out = s.silence(length)
    fizz = s.filtered(s.white(0.5), 3000, 9000) * s.smooth_noise(0.5, 30.0)
    s.place(out, fizz, 0.0, 0.3)
    whoosh = s.filtered(s.white(length), 400, 6000)
    whoosh_env = np.exp(-((t - 0.9) ** 2) / 0.12)
    hiss = (
        s.filtered(s.white(length), 2000, 10000)
        * np.clip((t - 1.0) / 0.2, 0, 1)
        * np.exp(-(t - 1.0).clip(0) / 1.0)
    )
    out += 0.8 * whoosh * whoosh_env + 0.35 * hiss
    s.place(out, layer(s.thud(120, 0.3, t60=0.1), s.click(800, 4000, t60=0.02)), 1.05, 0.9)
    return finish(trim_tail(s.reverb(out, 1.0, 0.25), s.rate))


@recipe("sfx_paper_rustle")
def _sfx_paper_rustle(s: Synth) -> Audio:
    """Make a sheet of notepaper unfolded and handled."""
    length = 1.4
    out = s.silence(length)
    for at in s.rng.uniform(0, 1.2, 120):
        s.place(
            out,
            s.click(2000, 9000, t60=float(s.rng.uniform(0.003, 0.012))),
            float(at),
            float(s.rng.uniform(0.1, 1.0)),
        )
    out *= s.envelope(length, 0.1, 0.3)
    return finish(out)


@recipe("sfx_clock_chime")
def _sfx_clock_chime(s: Synth) -> Audio:
    """Make a mantel clock striking three."""
    out = s.silence(6.0)
    for i in range(3):
        s.place(out, s.bell(midi(64), 3.5, ratio=2.0, index=2.0, t60=3.0), 1.3 * i, 0.8)
    return finish(trim_tail(s.reverb(out, 1.2, 0.25), s.rate))
