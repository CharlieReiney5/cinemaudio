import math
import struct
from pathlib import Path

import pytest

from cinemaudio import audio
from cinemaudio.audio import (
    AudioClip,
    AudioError,
    FfmpegMissingError,
    join,
    master_mp3,
    measure,
    read_wav,
    silence,
    wav_duration_ms,
    write_wav,
)

RATE = 24_000


def tone(ms: int, hz: float = 220.0, level: float = 0.3, spikes: bool = False) -> AudioClip:
    """A sine tone, optionally with sharp peaks like plosives in speech."""
    frames = RATE * ms // 1000
    samples = []
    for i in range(frames):
        value = level * math.sin(2 * math.pi * hz * i / RATE)
        if spikes and i % 2400 < 12:
            value = 0.98
        samples.append(int(value * 32767))
    return AudioClip(struct.pack(f"<{frames}h", *samples), RATE)


def test_clip_validation_and_duration() -> None:
    assert AudioClip(silence(250, RATE), RATE).duration_ms == 250
    with pytest.raises(ValueError, match="whole 16-bit"):
        AudioClip(b"\x00", RATE)
    with pytest.raises(ValueError, match="positive"):
        AudioClip(b"", 0)


def test_wav_round_trip(tmp_path: Path) -> None:
    clip = tone(100)
    write_wav(tmp_path / "a" / "t.wav", clip)
    assert read_wav(tmp_path / "a" / "t.wav") == clip


def test_wav_duration_comes_from_the_header(tmp_path: Path) -> None:
    clip = AudioClip(bytes(2 * 1234), RATE)  # 51.4 ms: not a whole number
    write_wav(tmp_path / "t.wav", clip)
    assert wav_duration_ms(tmp_path / "t.wav") == clip.duration_ms == 51


def test_join_adds_gaps_and_checks_rates() -> None:
    joined = join([(tone(100), 50), (tone(100), 0)])
    assert joined.duration_ms == 250
    with pytest.raises(AudioError, match="sample rates differ"):
        join([(tone(100), 0), (AudioClip(silence(10, 16_000), 16_000), 0)])
    with pytest.raises(AudioError, match="nothing"):
        join([])


def test_missing_ffmpeg_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(FfmpegMissingError, match="ffmpeg"):
        audio.ffmpeg()


@pytest.mark.usefixtures("needs_ffmpeg")
def test_master_hits_loudness_and_peak_targets(tmp_path: Path) -> None:
    quiet_and_peaky = join([(tone(1500, level=0.05, spikes=True), 200)] * 4)
    write_wav(tmp_path / "in.wav", quiet_and_peaky)
    master_mp3(tmp_path / "in.wav", tmp_path / "out.mp3", target_lufs=-16, true_peak_db=-1)
    result = measure(tmp_path / "out.mp3")
    assert result.integrated_lufs == pytest.approx(-16, abs=0.3)
    assert result.true_peak_db <= -1.0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.wav", "out.mp3"]


@pytest.mark.usefixtures("needs_ffmpeg")
def test_ffmpeg_failure_is_reported(tmp_path: Path) -> None:
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    with pytest.raises(AudioError, match="ffmpeg failed"):
        measure(tmp_path / "bad.wav")
