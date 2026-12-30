"""The sound mixer, asset resolution and the sound generators."""

import http.client
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from cinemaudio.audio import AudioError
from cinemaudio.cache import ContentCache
from cinemaudio.keys import KeyStore, MissingKeyError
from cinemaudio.providers import SFX, ProviderContext, ProviderError
from cinemaudio.providers.sound import ELEVENLABS_URL, ElevenLabsSfx, FakeSound
from cinemaudio.schemas import (
    Anchor,
    Asset,
    Cue,
    CueSheet,
    CueType,
    GenerateRequest,
    LibraryRequest,
)
from cinemaudio.sound import synth
from cinemaudio.sound.assets import LOOP_CLIP_MS, ONE_SHOT_CLIP_MS, resolve_assets
from cinemaudio.sound.library import Library
from cinemaudio.sound.mixer import (
    LEVELS,
    PROGRAM_EDGE_MS,
    Placement,
    active_rms,
    cue_gain_db,
    decode,
    mix_to_files,
    render_layers,
    speech_presence,
)
from cinemaudio.sound.synth import RATE
from cinemaudio.sound.timeline import Span, Timeline

MS = RATE / 1000


def at(ms: float) -> int:
    """Sample index of ``ms``."""
    return round(ms * MS)


def speech_like(spans: list[Span], total_ms: int) -> np.ndarray:
    """A 200 Hz buzz wherever someone is talking, silence elsewhere."""
    out = np.zeros(at(total_ms), np.float32)
    for span in spans:
        lo, hi = at(span.start_ms), at(span.end_ms)
        t = np.arange(hi - lo) / RATE
        out[lo:hi] = 0.3 * np.sign(np.sin(2 * np.pi * 200 * t))
    return out


def noise(seconds: float, seed: int = 1) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * 0.1).astype(
        np.float32
    )


def level_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


SPEECH = [Span(1000, 5000), Span(9000, 13000)]


def test_beds_sit_well_under_speech_and_rise_in_pauses() -> None:
    dialogue = speech_like(SPEECH, 15_000)
    gain = cue_gain_db(CueType.MUSIC_BED, 0.65, 0.0)
    bed = Placement("bed", CueType.MUSIC_BED, Span(0, 15_000), noise(4.0), gain)
    layers = render_layers(dialogue, [bed], SPEECH)

    assert layers.background_under_speech_db is not None
    assert layers.background_under_speech_db >= 15
    during = layers.music[at(3000) : at(4000)]
    pause = layers.music[at(6500) : at(7500)]
    assert level_db(pause) - level_db(during) == pytest.approx(
        LEVELS[CueType.MUSIC_BED].duck_db, abs=1
    )
    assert np.abs(layers.music[: at(1)]).max() < 0.01  # faded in, no click
    assert np.array_equal(layers.dialogue, dialogue)
    assert len(layers.mix) == len(dialogue)


def test_one_shots_are_loud_and_go_to_the_effects_stem() -> None:
    dialogue = speech_like(SPEECH, 15_000)
    knock = Placement(
        "knock", CueType.SFX, Span(6000, 7000), noise(1.0), cue_gain_db(CueType.SFX, 0.8, 0)
    )
    layers = render_layers(dialogue, [knock], SPEECH)
    assert not layers.music.any()
    assert layers.background_under_speech_db is None  # effects aren't background
    hit = layers.effects[at(6000) : at(7000)]
    assert active_rms(hit) > active_rms(dialogue) / 4  # a spot effect is heard, not buried


def test_early_cues_shift_the_program_and_late_ones_extend_it() -> None:
    dialogue = speech_like(SPEECH, 14_000)
    early = Placement("in", CueType.AMBIENCE, Span(-2000, 3000), noise(2.0), -17)
    late = Placement("out", CueType.STINGER, Span(13_500, 16_000), noise(2.5), -8)
    layers = render_layers(dialogue, [early, late], SPEECH)
    assert len(layers.dialogue) == at(18_000)
    assert not layers.dialogue[: at(2000)].any()
    assert np.array_equal(layers.dialogue[at(2000) : at(16_000)], dialogue)
    assert layers.effects[: at(2000)].any()  # ambience plays before the first word


def test_loops_fill_their_span_without_gaps() -> None:
    dialogue = np.zeros(at(10_000), np.float32)
    rain = Placement("rain", CueType.AMBIENCE, Span(0, 10_000), noise(1.5), -17)
    layers = render_layers(dialogue, [rain], [])
    blocks = layers.effects[at(2500) : at(8000)].reshape(-1, at(50))
    assert (np.sqrt(np.mean(blocks**2, axis=1)) > 0).all()


def test_speech_presence_bridges_short_pauses() -> None:
    times, values = speech_presence([Span(1000, 2000), Span(2500, 3500), Span(9000, 9500)], 12_000)

    def presence(ms: float) -> float:
        return float(np.interp(ms, times, values))

    assert presence(2250) > 0.9  # a breath between lines keeps the music down
    assert presence(6000) < 0.05  # a real pause lets it up
    assert presence(0) < 0.5


def test_intensity_and_style_move_the_level() -> None:
    quiet = cue_gain_db(CueType.MUSIC_BED, 0.3, -4)
    loud = cue_gain_db(CueType.MUSIC_BED, 0.9, 2)
    assert loud - quiet == pytest.approx(6 + 0.6 * 12)


def test_decode_reads_wavs_and_resamples(tmp_path: Path, needs_ffmpeg: None) -> None:
    tone = (np.sin(np.arange(RATE) * 2 * np.pi * 440 / RATE) * 0.5).astype(np.float32)
    direct = tmp_path / "direct.wav"
    synth.write_wav(direct, tone)
    assert np.allclose(decode(direct), tone, atol=1e-4)
    other = tmp_path / "other.wav"
    synth.write_wav(other, tone[:24_000], rate=24_000)
    assert len(decode(other)) == pytest.approx(RATE, rel=0.01)
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"not audio")
    with pytest.raises(AudioError, match="can't decode"):
        decode(broken)


def knock_cue(line: str = "L1", asset: Asset | None = None) -> Cue:
    return Cue(
        id="c1",
        type=CueType.SFX,
        anchor=Anchor(line_id=line, offset_ms=500),
        duration_ms=15_000,
        intensity=0.8,
        request=LibraryRequest(query="sfx_door_knock"),
        asset=asset,
    )


def test_mix_to_files_writes_stems(tmp_path: Path) -> None:
    root = tmp_path
    dialogue = root / "dialogue.wav"
    synth.write_wav(dialogue, speech_like([Span(500, 3000)], 4000))
    knock = Library().asset(Library().get("sfx_door_knock"), root, root / "cache")
    timeline = Timeline(
        lines={"L1": Span(500, 3000)},
        scenes={"s1": Span(500, 4000)},
        line_scene={"L1": "s1"},
        length_ms=4000,
    )
    out = mix_to_files(
        dialogue, CueSheet(cues=[knock_cue(asset=knock)]), timeline, root, root / "build", 0.0
    )
    assert set(out.stems) == {"dialogue", "music", "effects"}
    assert all(path.is_file() for path in [out.mix, *out.stems.values()])
    assert out.duration_ms == 4000
    assert np.abs(decode(out.stems["effects"])).max() > 0
    with pytest.raises(AudioError, match="has no asset"):
        mix_to_files(dialogue, CueSheet(cues=[knock_cue()]), timeline, root, root / "b", 0.0)


def test_a_mistaken_cue_cant_stretch_the_program(tmp_path: Path) -> None:
    root = tmp_path
    dialogue = root / "dialogue.wav"
    synth.write_wav(dialogue, speech_like([Span(500, 3000)], 4000))
    library = Library()
    fire = library.asset(library.get("amb_fireplace"), root, root / "cache")
    knock = library.asset(library.get("sfx_door_knock"), root, root / "cache")
    timeline = Timeline(
        lines={"L1": Span(500, 3000)},
        scenes={"s1": Span(500, 4000)},
        line_scene={"L1": "s1"},
        length_ms=4000,
    )

    def fireplace(cue_id: str, offset_ms: int, duration_ms: int) -> Cue:
        return Cue(
            id=cue_id,
            type=CueType.AMBIENCE,
            anchor=Anchor(line_id="L1", offset_ms=offset_ms),
            duration_ms=duration_ms,
            intensity=0.6,
            request=LibraryRequest(query="amb_fireplace"),
            asset=fire,
        )

    ten_minutes = fireplace("late", 0, 600_000)  # a ten-minute bed on a four-second story
    two_minutes_early = fireplace("early", -120_000, 121_000)  # seconds taken as minutes
    long_gone = knock_cue(asset=knock).model_copy(
        update={"id": "gone", "anchor": Anchor(line_id="L1", offset_ms=-60_000)}
    )
    cues = CueSheet(cues=[ten_minutes, two_minutes_early, long_gone])
    out = mix_to_files(dialogue, cues, timeline, root, root / "build", 0.0)
    edge = PROGRAM_EDGE_MS
    assert out.duration_ms == edge + 4000 + edge  # not two minutes before, nor ten after
    effects = decode(out.stems["effects"])
    assert np.abs(effects[: at(1000)]).max() > 0  # the early fire still leads in
    assert np.abs(effects[-at(1000) :]).max() > 0  # and the late one rings out to the edge
    assert not decode(out.stems["dialogue"])[: at(edge)].any()


# ------------------------------------------------------------------ assets


def generated(cue_type: CueType = CueType.SFX) -> Cue:
    return Cue(
        id="g1",
        type=cue_type,
        anchor=Anchor(line_id="L1"),
        duration_ms=3000,
        intensity=0.7,
        request=GenerateRequest(prompt="a police whistle"),
    )


def test_generated_sounds_are_made_once_and_cached(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / ".cinemaudio" / "cache")
    fake = FakeSound()
    sheet = CueSheet(cues=[generated(), knock_cue()])
    resolved = resolve_assets(sheet, Library(), {"sfx": fake, "music": None}, tmp_path, cache)
    whistle, knock = (c.asset for c in resolved.cues)
    assert whistle is not None
    assert knock is not None
    assert whistle.source == "fake sound generator"
    assert (tmp_path / whistle.path).is_file()
    assert knock.attribution == "Three heavy knocks on a wooden door"
    assert fake.calls == [("a police whistle", ONE_SHOT_CLIP_MS, False)]

    again = resolve_assets(sheet, Library(), {"sfx": fake}, tmp_path, cache)
    assert again == resolved
    assert len(fake.calls) == 1  # cached by prompt, length and generator
    assert resolve_assets(resolved, Library(), {}, tmp_path, cache) == resolved


def test_moving_or_stretching_a_cue_never_buys_its_sound_again(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    fake = FakeSound()
    rain = generated(CueType.AMBIENCE).model_copy(update={"duration_ms": 40_000})
    resolve_assets(CueSheet(cues=[rain]), Library(), {"sfx": fake}, tmp_path, cache)
    for change in ({"duration_ms": 95_000}, {"duration_ms": "scene_end"}):
        edited = rain.model_copy(update=change)
        resolve_assets(CueSheet(cues=[edited]), Library(), {"sfx": fake}, tmp_path, cache)
    assert fake.calls == [("a police whistle", LOOP_CLIP_MS, True)]  # one loop, reused

    whistle = generated()
    for duration in (3000, 6000, 9000):  # the same effect, retimed and moved
        moved = whistle.model_copy(update={"duration_ms": duration, "anchor": Anchor(line_id="L2")})
        resolve_assets(CueSheet(cues=[moved]), Library(), {"sfx": fake}, tmp_path, cache)
    assert fake.calls[1:] == [("a police whistle", ONE_SHOT_CLIP_MS, False)]  # bought once


def test_a_run_stops_before_generating_too_many_sounds(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    fake = FakeSound()
    birds = [
        generated().model_copy(
            update={"id": f"g{n}", "request": GenerateRequest(prompt=f"bird {n}")}
        )
        for n in range(3)
    ]
    twice = [*birds, birds[0].model_copy(update={"id": "again"})]  # same prompt: one sound
    with pytest.raises(
        ProviderError, match="would generate 3 new sounds, more than the limit of 2"
    ):
        resolve_assets(CueSheet(cues=twice), Library(), {"sfx": fake}, tmp_path, cache, max_new=2)
    assert fake.calls == []  # nothing was bought

    resolve_assets(CueSheet(cues=birds[:2]), Library(), {"sfx": fake}, tmp_path, cache, max_new=2)
    resolve_assets(CueSheet(cues=twice), Library(), {"sfx": fake}, tmp_path, cache, max_new=2)
    assert len(fake.calls) == 3  # cached sounds don't count toward the limit


def test_a_broken_generated_record_is_made_again(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    fake = FakeSound()
    sheet = CueSheet(cues=[generated()])
    first = resolve_assets(sheet, Library(), {"sfx": fake}, tmp_path, cache)
    asset = first.cues[0].asset
    assert asset is not None
    (tmp_path / asset.path).unlink()  # the audio was deleted
    resolve_assets(sheet, Library(), {"sfx": fake}, tmp_path, cache)
    record = next((cache.root / "generated").glob("*.json"))
    record.write_text("{not json", encoding="utf-8")
    resolve_assets(sheet, Library(), {"sfx": fake}, tmp_path, cache)
    assert len(fake.calls) == 3


def test_generating_without_a_generator_says_what_to_set(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path / "cache")
    sheet = CueSheet(cues=[generated(CueType.MUSIC_BED)])
    with pytest.raises(ProviderError, match="no music generator is set"):
        resolve_assets(sheet, Library(), {"music": None}, tmp_path, cache)


def test_fake_generator_is_deterministic() -> None:
    a = FakeSound().generate("rain", duration_ms=1000, loop=True)
    b = FakeSound().generate("rain", duration_ms=1000, loop=True)
    assert a.data == b.data
    assert a.suffix == ".wav"
    assert FakeSound().generate("wind", duration_ms=1000, loop=True).data != a.data


# ------------------------------------------------------------------ ElevenLabs

SECRET = "sk-test-secret-key"


@pytest.fixture
def eleven_keys(keys: KeyStore) -> KeyStore:
    keys.set("elevenlabs", SECRET)
    return keys


class Recorder:
    def __init__(self, reply: bytes = b"ID3fake-mp3", error: Exception | None = None) -> None:
        self.requests: list[urllib.request.Request] = []
        self.reply = reply
        self.error = error

    def __call__(self, request: urllib.request.Request) -> bytes:
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.reply


def test_elevenlabs_request(eleven_keys: KeyStore) -> None:
    transport = Recorder()
    sfx = ElevenLabsSfx(eleven_keys, {"prompt_influence": 0.5}, transport=transport)
    sound = sfx.generate("a police whistle", duration_ms=45_000, loop=False)
    (request,) = transport.requests
    assert request.full_url == f"{ELEVENLABS_URL}?output_format=mp3_44100_128"
    assert request.get_method() == "POST"
    assert request.get_header("Xi-api-key") == SECRET
    assert json.loads(request.data) == {  # type: ignore[arg-type]
        "text": "a police whistle",
        "model_id": "eleven_text_to_sound_v2",
        "prompt_influence": 0.5,
        "loop": False,
        "duration_seconds": 30.0,  # clamped to the API's limit
    }
    assert (sound.data, sound.suffix) == (b"ID3fake-mp3", ".mp3")
    assert SECRET not in repr(sound)
    assert "elevenlabs-sfx/eleven_text_to_sound_v2/0.5" in sfx.fingerprint()


def test_elevenlabs_errors_never_show_the_key(eleven_keys: KeyStore) -> None:
    body = io.BytesIO(f'{{"detail": "bad key {SECRET}"}}'.encode())
    refused = urllib.error.HTTPError(ELEVENLABS_URL, 401, "Unauthorized", {}, body)  # type: ignore[arg-type]
    sfx = ElevenLabsSfx(eleven_keys, transport=Recorder(error=refused))
    with pytest.raises(ProviderError, match="refused the sound request \\(401\\)") as exc:
        sfx.generate("rain", duration_ms=None, loop=True)
    assert SECRET not in str(exc.value)

    offline = ElevenLabsSfx(eleven_keys, transport=Recorder(error=urllib.error.URLError("down")))
    with pytest.raises(ProviderError, match="couldn't reach ElevenLabs"):
        offline.generate("rain", duration_ms=None, loop=True)
    cut_off = http.client.IncompleteRead(b"ID3", 4000)
    for dropped in (TimeoutError("timed out"), ConnectionResetError("reset by peer"), cut_off):
        cut = ElevenLabsSfx(eleven_keys, transport=Recorder(error=dropped))
        with pytest.raises(ProviderError, match="lost the connection to ElevenLabs"):
            cut.generate("rain", duration_ms=None, loop=True)
    with pytest.raises(ProviderError, match="no audio"):
        ElevenLabsSfx(eleven_keys, transport=Recorder(reply=b"")).generate(
            "rain", duration_ms=None, loop=True
        )


def test_elevenlabs_settings_and_keys(keys: KeyStore, tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="unknown elevenlabs settings: speed"):
        ElevenLabsSfx(keys, {"speed": 2})
    with pytest.raises(ProviderError, match="between 0 and 1"):
        ElevenLabsSfx(keys, {"prompt_influence": 3})
    transport = Recorder()
    with pytest.raises(MissingKeyError, match="cinemaudio keys set elevenlabs"):
        ElevenLabsSfx(keys, transport=transport).generate("rain", duration_ms=None, loop=False)
    assert transport.requests == []  # nothing is sent without a key

    with pytest.raises(ProviderError, match="output_format 'pcm_44100' isn't supported"):
        ElevenLabsSfx(keys, {"output_format": "pcm_44100"})  # raw PCM has no file header

    context = ProviderContext(
        keys=keys, cache_dir=tmp_path, settings={"output_format": "mp3_44100_192"}
    )
    made = SFX.create("elevenlabs:eleven_text_to_sound_v1", context)
    assert isinstance(made, ElevenLabsSfx)
    assert (made.model_id, made.output_format) == ("eleven_text_to_sound_v1", "mp3_44100_192")
    assert isinstance(SFX.create("fake", context), FakeSound)
