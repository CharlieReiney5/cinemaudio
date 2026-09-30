"""Audio assembly (clips + pauses -> one WAV) and ffmpeg MP3 encoding."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from audiobook import config


@dataclass
class ChapterMark:
    title: str
    start_ms: int
    end_ms: int


def assemble_wav(
    clip_paths: list[Path],
    pauses: list[float],
    chapter_of_clip: list[int],
    chapter_titles: list[str],
    out_path: Path,
    sample_rate: int = config.SAMPLE_RATE,
) -> tuple[float, list[ChapterMark]]:
    """Stream clips (each followed by its pause) into one 16-bit WAV.

    Streams clip by clip so memory stays flat for long books. Chapter start
    times come from exact sample counts, so markers line up with the audio.
    Returns (duration_seconds, chapter marks).
    """
    starts: dict[int, int] = {}  # chapter index -> start sample
    total = 0
    with sf.SoundFile(out_path, "w", samplerate=sample_rate, channels=1, subtype="PCM_16") as out:
        for path, pause, ch_idx in zip(clip_paths, pauses, chapter_of_clip):
            starts.setdefault(ch_idx, total)
            audio, sr = sf.read(path, dtype="float32")
            if sr != sample_rate:
                raise ValueError(f"{path} is {sr} Hz, expected {sample_rate} Hz")
            silence = np.zeros(int(round(pause * sample_rate)), dtype=np.float32)
            out.write(audio)
            out.write(silence)
            total += len(audio) + len(silence)

    ordered = sorted(starts.items())
    marks = []
    for i, (ch_idx, start) in enumerate(ordered):
        end = ordered[i + 1][1] if i + 1 < len(ordered) else total
        marks.append(ChapterMark(chapter_titles[ch_idx], _ms(start, sample_rate), _ms(end, sample_rate)))
    return total / sample_rate, marks


def _ms(samples: int, sample_rate: int) -> int:
    return int(round(samples * 1000 / sample_rate))


def _escape_ffmeta(value: str) -> str:
    # ffmetadata requires '=', ';', '#', '\' and newlines to be backslash-escaped.
    for ch in ("\\", "=", ";", "#", "\n"):
        value = value.replace(ch, "\\" + ch)
    return value


def ffmetadata(title: str, marks: list[ChapterMark]) -> str:
    """Build an ffmpeg FFMETADATA1 document with one [CHAPTER] per mark."""
    lines = [";FFMETADATA1", f"title={_escape_ffmeta(title)}", ""]
    for mark in marks:
        lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={mark.start_ms}",
            f"END={mark.end_ms}",
            f"title={_escape_ffmeta(mark.title)}",
            "",
        ]
    return "\n".join(lines)


def chapters_txt(marks: list[ChapterMark]) -> str:
    """Human-readable sidecar: 'HH:MM:SS Title' per chapter."""
    out = []
    for mark in marks:
        s = mark.start_ms // 1000
        out.append(f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d} {mark.title}")
    return "\n".join(out) + "\n"


def encode_mp3(wav_path: Path, meta_path: Path, mp3_path: Path) -> None:
    """Loudness-normalize to -16 LUFS and encode MP3 with ID3v2 chapters.

    Uses single-pass loudnorm (simple, within ~1 LU of target). ffmpeg's MP3
    muxer writes the [CHAPTER]s from the metadata file as ID3v2 CHAP/CTOC frames.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. Fix: brew install ffmpeg")
    loudnorm = f"loudnorm=I={config.LOUDNESS_LUFS}:TP={config.TRUE_PEAK_DB}:LRA=11"
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(wav_path),
        "-f", "ffmetadata", "-i", str(meta_path),
        "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
        "-af", loudnorm,
        # loudnorm upsamples internally; bring it back to the source rate.
        "-ar", str(config.SAMPLE_RATE), "-ac", "1",
        "-c:a", "libmp3lame", "-b:a", config.MP3_BITRATE,
        "-id3v2_version", "3",
        str(mp3_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({result.returncode}):\n{result.stderr.strip()}")
