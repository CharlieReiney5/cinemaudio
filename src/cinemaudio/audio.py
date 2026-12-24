"""Audio plumbing: PCM clips, WAV files, joining lines, and ffmpeg for mastering.

Speech is kept as 16-bit mono PCM end to end, which is what TTS engines produce and
what the standard-library ``wave`` module reads and writes, so joining lines needs no
numeric libraries. ffmpeg (the one system dependency) does the two things it is best
at: EBU R128 loudness normalization and MP3 encoding.
"""

import json
import re
import shutil
import subprocess
import wave
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SAMPLE_WIDTH = 2  # bytes per sample: 16-bit PCM
CHANNELS = 1
PRE_LIMIT_HEADROOM_DB = 1.5
"""How far under the peak target the pre-limiter catches peaks, in dB."""
PRE_LIMIT_ROUNDS = 4
"""Most times the pre-limiter is driven harder to make up loudness it took away."""
ENCODE_TOLERANCE_LU = 0.2
"""How far the encoded MP3 may land from the loudness target before a corrected re-encode."""


class AudioError(RuntimeError):
    """Audio could not be read, joined or processed."""


class FfmpegMissingError(AudioError):
    """ffmpeg isn't installed or isn't on PATH."""


@dataclass(frozen=True, slots=True)
class AudioClip:
    """Mono 16-bit little-endian PCM at ``sample_rate`` Hz."""

    pcm: bytes
    sample_rate: int

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if len(self.pcm) % SAMPLE_WIDTH:
            raise ValueError("pcm must hold whole 16-bit samples")

    @property
    def duration_ms(self) -> int:
        """Length in milliseconds, rounded down."""
        return len(self.pcm) // SAMPLE_WIDTH * 1000 // self.sample_rate


@dataclass(frozen=True, slots=True)
class Loudness:
    """An EBU R128 measurement of a file."""

    integrated_lufs: float
    true_peak_db: float
    loudness_range: float
    threshold: float


def silence(ms: int, sample_rate: int) -> bytes:
    """``ms`` milliseconds of digital silence."""
    return bytes(SAMPLE_WIDTH * (sample_rate * ms // 1000))


def write_wav(path: Path, clip: AudioClip) -> None:
    """Write ``clip`` as a mono 16-bit WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(CHANNELS)
        out.setsampwidth(SAMPLE_WIDTH)
        out.setframerate(clip.sample_rate)
        out.writeframes(clip.pcm)


def read_wav(path: Path) -> AudioClip:
    """Read a mono 16-bit WAV file."""
    with wave.open(str(path), "rb") as src:
        if src.getnchannels() != CHANNELS or src.getsampwidth() != SAMPLE_WIDTH:
            raise AudioError(f"{path}: expected mono 16-bit PCM")
        return AudioClip(src.readframes(src.getnframes()), src.getframerate())


def wav_duration_ms(path: Path) -> int:
    """Length of a WAV file in milliseconds, read from its header alone."""
    with wave.open(str(path), "rb") as src:
        return src.getnframes() * 1000 // src.getframerate()


def join(parts: Iterable[tuple[AudioClip, int]]) -> AudioClip:
    """Join clips in order, each followed by its gap in milliseconds.

    Every clip must share one sample rate; a voice provider renders all its lines at
    its native rate, so a mismatch means two providers were mixed without resampling.
    """
    chunks: list[bytes] = []
    rate: int | None = None
    for clip, gap_ms in parts:
        if rate is None:
            rate = clip.sample_rate
        elif clip.sample_rate != rate:
            raise AudioError(f"sample rates differ: {rate} Hz and {clip.sample_rate} Hz")
        chunks += (clip.pcm, silence(gap_ms, rate))
    if rate is None:
        raise AudioError("nothing to join")
    return AudioClip(b"".join(chunks), rate)


# --------------------------------------------------------------------- ffmpeg


def ffmpeg() -> str:
    """Path to the ffmpeg binary, or a clear error if it's missing."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise FfmpegMissingError(
            "ffmpeg is required for mixing. Install it (macOS: `brew install ffmpeg`, "
            "Debian/Ubuntu: `sudo apt install ffmpeg`) and try again."
        )
    return path


def _run(args: list[str]) -> str:
    """Run ffmpeg and return its stderr, where it prints measurements."""
    done = subprocess.run(
        [ffmpeg(), "-hide_banner", "-nostdin", "-nostats", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        tail = "\n".join(done.stderr.strip().splitlines()[-5:])
        raise AudioError(f"ffmpeg failed ({done.returncode}): {tail}")
    return done.stderr


_JSON_BLOCK = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _loudnorm_json(stderr: str) -> dict[str, str]:
    """Return loudnorm's measurement, the last JSON block it printed.

    Some ffmpeg builds print stats or notices after the block, so it isn't anchored to the end.
    """
    blocks = _JSON_BLOCK.findall(stderr)
    if not blocks:
        tail = "\n".join(stderr.strip().splitlines()[-8:])
        raise AudioError(f"ffmpeg printed no loudness measurement:\n{tail}")
    data: dict[str, str] = json.loads(blocks[-1])
    return data


def measure(path: Path, *, target_lufs: float = -16.0, true_peak_db: float = -1.0) -> Loudness:
    """Measure integrated loudness and true peak (the first loudnorm pass)."""
    stats = _loudnorm_json(
        _run(
            [
                "-i", str(path),
                "-af", f"loudnorm=I={target_lufs}:TP={true_peak_db}:print_format=json",
                "-f", "null", "-",
            ]
        )
    )  # fmt: skip
    return Loudness(
        integrated_lufs=float(stats["input_i"]),
        true_peak_db=float(stats["input_tp"]),
        loudness_range=float(stats["input_lra"]),
        threshold=float(stats["input_thresh"]),
    )


def master_mp3(
    source: Path,
    target: Path,
    *,
    target_lufs: float,
    true_peak_db: float,
    sample_rate: int = 44_100,
    bitrate: str = "128k",
) -> None:
    """Normalize ``source`` to ``target_lufs`` and encode it as MP3 (SND-4).

    Speech has sharp peaks, so a single constant gain often can't reach the target
    loudness without crossing the peak ceiling. Mastering takes three steps:

    1. Measure, then raise the gain to the target and catch only the peaks that
       would now clip with a fast limiter (``alimiter``), a couple of dB under the
       ceiling. Limiting takes away a little loudness, so if the result falls short
       the gain is raised by the shortfall and the limiter runs again.
    2. Measure that pre-limited audio with ``loudnorm``'s EBU R128 meter.
    3. Apply one constant gain to land on the target, so the dynamics don't pump
       the way a dynamic normalizer's would, and encode. The gain never pushes the
       true peak past half a dB under the ceiling. Then measure the MP3 itself and,
       if encoding moved the loudness, encode once more with the gain corrected.
    """
    peak = true_peak_db - 0.5
    limit = 10 ** ((peak - PRE_LIMIT_HEADROOM_DB) / 20)
    limited = target.with_name(f".{target.name}.limited.wav")
    target.parent.mkdir(parents=True, exist_ok=True)
    m = measure(source, target_lufs=target_lufs, true_peak_db=peak)
    drive = 0.0
    for _ in range(PRE_LIMIT_ROUNDS):
        # The limiter also lowers loudness a little, so push again by the shortfall.
        shortfall = target_lufs - m.integrated_lufs
        if drive and shortfall <= ENCODE_TOLERANCE_LU:
            break
        drive += shortfall
        _run(
            [
                "-y", "-i", str(source),
                "-af", f"volume={drive:.2f}dB,alimiter=limit={limit:.4f}:level=disabled"
                       ":attack=1:release=60",
                "-c:a", "pcm_s16le",
                str(limited),
            ]
        )  # fmt: skip
        m = measure(limited, target_lufs=target_lufs, true_peak_db=peak)
    gain = min(target_lufs - m.integrated_lufs, peak - m.true_peak_db)
    tmp = target.with_name(f".{target.name}.tmp.mp3")
    try:
        for _ in range(2):
            _encode_mp3(limited, tmp, gain_db=gain, sample_rate=sample_rate, bitrate=bitrate)
            # MP3 encoding shifts loudness a little (often -0.3 to -0.5 LU), so
            # measure what was written and correct the gain once if it drifted.
            out = measure(tmp, target_lufs=target_lufs, true_peak_db=peak)
            drift = target_lufs - out.integrated_lufs
            if abs(drift) <= ENCODE_TOLERANCE_LU:
                break
            gain += min(drift, peak - out.true_peak_db)
    finally:
        limited.unlink(missing_ok=True)
    tmp.replace(target)


def _encode_mp3(
    source: Path, target: Path, *, gain_db: float, sample_rate: int, bitrate: str
) -> None:
    _run(
        [
            "-y", "-i", str(source),
            "-af", f"volume={gain_db:.2f}dB",
            "-ar", str(sample_rate),
            "-c:a", "libmp3lame", "-b:a", bitrate,
            str(target),
        ]
    )  # fmt: skip
