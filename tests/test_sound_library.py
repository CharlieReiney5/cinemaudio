"""The starter library, user manifests, the synth recipes and credits."""

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from cinemaudio.schemas import Anchor, Asset, Cue, CueSheet, CueType, LibraryRequest
from cinemaudio.sound import synth
from cinemaudio.sound.credits import credits_markdown
from cinemaudio.sound.library import Library, LibraryError, sound_cache_dir

STARTER_TYPES = {
    CueType.MUSIC_BED: 16,
    CueType.STINGER: 3,
    CueType.AMBIENCE: 5,
    CueType.SFX: 11,
}


def test_starter_library_has_every_type_and_every_recipe() -> None:
    library = Library()
    for cue_type, count in STARTER_TYPES.items():
        assert len(library.entries(cue_type)) == count
    assert {e.recipe for e in library.entries()} == set(synth.RECIPES)
    assert all(e.loop for e in library.entries(CueType.MUSIC_BED))


def test_search_ranks_moods_over_keywords() -> None:
    library = Library()
    hits = library.search(CueType.MUSIC_BED, moods=["tense"], keywords=["mystery"])
    assert hits[0].entry.id == "bed_tense"
    assert "mood tense" in hits[0].why
    door = [h.entry.id for h in library.search(CueType.SFX, keywords=["a knock at the door"])]
    assert door[0] == "sfx_door_knock"
    assert library.search(CueType.SFX, keywords=["xylophone"]) == []
    assert len(library.search(CueType.SFX, limit=3)) == 3  # no filter: everything, capped


def test_resolve_takes_an_id_or_the_best_match() -> None:
    library = Library()
    assert library.resolve("bed_warm", CueType.MUSIC_BED).id == "bed_warm"
    assert library.resolve("rain on the windows", CueType.AMBIENCE).id == "amb_rain"
    with pytest.raises(LibraryError, match="no sfx"):
        library.resolve("bed_warm", CueType.SFX)  # the id exists, but as a music bed
    with pytest.raises(LibraryError, match="no sound 'nope'"):
        library.get("nope")


def test_asset_copies_into_the_project_cache(tmp_path: Path) -> None:
    library = Library()
    entry = library.get("sfx_door_knock")
    asset = library.asset(entry, tmp_path, tmp_path / ".cinemaudio" / "cache")
    path = tmp_path / asset.path
    assert path.is_file()
    assert path.suffix == ".wav"
    assert asset.path.startswith(".cinemaudio/cache/sound/")
    assert (asset.source, asset.license) == ("cinemaudio starter library", "CC0-1.0")
    assert str(asset.url).endswith("synth.py")
    with wave.open(str(path)) as wav:
        assert (wav.getnchannels(), wav.getframerate()) == (1, synth.RATE)
    assert library.asset(entry, tmp_path, tmp_path / ".cinemaudio" / "cache") == asset
    assert (sound_cache_dir() / f"sfx_door_knock-v{synth.SYNTH_VERSION}.wav").is_file()


def write_manifest(folder: Path, body: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sounds.toml"
    path.write_text(body, encoding="utf-8")
    return path


USER_MANIFEST = """
[library]
name = "My field recordings"
license = "CC-BY-4.0"
attribution = "Recorded by Charlie"

[[assets]]
id = "my_rain"
type = "ambience"
title = "Rain on a tin roof"
moods = ["calm"]
tags = ["rain", "roof"]
file = "rain.wav"
loop = true
"""


def test_user_manifest_adds_files(tmp_path: Path) -> None:
    folder = tmp_path / "sounds"
    manifest = write_manifest(folder, USER_MANIFEST)
    synth.write_wav(folder / "rain.wav", np.zeros(4410))
    library = Library.with_extras([manifest])
    assert library.resolve("tin roof", CueType.AMBIENCE).id == "my_rain"
    asset = library.asset(library.get("my_rain"), tmp_path, tmp_path / "cache")
    assert (asset.license, asset.attribution) == ("CC-BY-4.0", "Recorded by Charlie")
    assert Library.with_extras([manifest]).fingerprint() != Library().fingerprint()

    (folder / "rain.wav").unlink()
    with pytest.raises(LibraryError, match="file not found"):
        library.asset(library.get("my_rain"), tmp_path, tmp_path / "cache2")


@pytest.mark.parametrize("where", ["parent", "absolute", "link"])
def test_a_manifest_cant_reach_files_outside_its_folder(tmp_path: Path, where: str) -> None:
    """A cloned project's library mustn't get any file on the machine copied into it."""
    secret = tmp_path / "home" / ".config" / "cinemaudio" / "credentials.toml"
    secret.parent.mkdir(parents=True)
    secret.write_text('[keys]\nelevenlabs = "sk-SECRET"\n', encoding="utf-8")
    folder = tmp_path / "project" / "sounds"
    folder.mkdir(parents=True)
    file = {
        "parent": "../../home/.config/cinemaudio/credentials.toml",
        "absolute": secret.as_posix(),
    }
    if where == "link":
        (folder / "rain.wav").symlink_to(secret)
    manifest = write_manifest(
        folder, USER_MANIFEST.replace('"rain.wav"', f'"{file.get(where, "rain.wav")}"')
    )
    library = Library.with_extras([manifest])
    cache = tmp_path / "project" / ".cinemaudio" / "cache"
    with pytest.raises(LibraryError, match="outside the library's folder"):
        library.asset(library.get("my_rain"), tmp_path / "project", cache)
    assert not cache.exists()


def test_a_manifest_may_keep_its_files_in_subfolders(tmp_path: Path) -> None:
    folder = tmp_path / "sounds"
    (folder / "weather").mkdir(parents=True)
    synth.write_wav(folder / "weather" / "rain.wav", np.zeros(4410))
    manifest = write_manifest(folder, USER_MANIFEST.replace('"rain.wav"', '"weather/rain.wav"'))
    library = Library.with_extras([manifest])
    asset = library.asset(library.get("my_rain"), tmp_path, tmp_path / "cache")
    assert (tmp_path / asset.path).is_file()


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("not toml [", "sounds.toml"),
        ('[library]\nname = "x"\nlicense = "y"\n[[assets]]\nid = "a"\ntype = "sfx"\n'
         'title = "A"\n', "exactly one of `recipe` or `file`"),
        ('[library]\nname = "x"\nlicense = "y"\n[[assets]]\nid = "a"\ntype = "sfx"\n'
         'title = "A"\nrecipe = "kazoo"\n', "unknown recipe"),
        ('[library]\nname = "x"\nlicense = "y"\n[[assets]]\nid = "bed_warm"\ntype = "sfx"\n'
         'title = "A"\nfile = "a.wav"\n', "duplicate sound ids: bed_warm"),
    ],
)  # fmt: skip
def test_bad_manifests_say_what_is_wrong(tmp_path: Path, body: str, error: str) -> None:
    manifest = write_manifest(tmp_path, body)
    with pytest.raises(LibraryError, match=error):
        Library.with_extras([manifest])


def test_pointing_an_entry_at_another_file_copies_that_file(tmp_path: Path) -> None:
    """Sounds from one pack often share a length, so a size, and (unzipped) a time."""
    folder = tmp_path / "sounds"
    manifest = write_manifest(folder, USER_MANIFEST.replace('"rain.wav"', '"rain-1.wav"'))
    synth.write_wav(folder / "rain-1.wav", np.zeros(4410))
    synth.write_wav(folder / "rain-2.wav", np.full(4410, 0.5))
    stamp = (folder / "rain-1.wav").stat().st_mtime_ns
    os.utime(folder / "rain-2.wav", ns=(stamp, stamp))
    before = Library.with_extras([manifest])
    before.asset(before.get("my_rain"), tmp_path, tmp_path / "cache")

    manifest.write_text(USER_MANIFEST.replace('"rain.wav"', '"rain-2.wav"'), encoding="utf-8")
    library = Library.with_extras([manifest])
    asset = library.asset(library.get("my_rain"), tmp_path, tmp_path / "cache")
    assert (tmp_path / asset.path).read_bytes() == (folder / "rain-2.wav").read_bytes()


@pytest.mark.parametrize(
    "name", ["sting_transition", "sfx_door_bell", "sfx_footsteps_stairs", "amb_room_tone"]
)
def test_recipes_are_clean_and_deterministic(name: str) -> None:
    audio = synth.render_recipe(name)
    assert audio.dtype == np.float32
    assert np.all(np.isfinite(audio))
    assert 0.5 < float(np.max(np.abs(audio))) <= 0.9
    assert np.array_equal(audio, synth.render_recipe(name))


def test_wav_round_trip(tmp_path: Path) -> None:
    tone = np.sin(np.linspace(0, 200 * np.pi, 4410)) * 2.0  # clips at full scale
    path = tmp_path / "tone.wav"
    synth.write_wav(path, tone)
    with wave.open(str(path)) as wav:
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    assert len(data) == 4410
    assert data.max() == 32767


def cue(cue_id: str, asset: Asset | None) -> Cue:
    return Cue(
        id=cue_id,
        type=CueType.SFX,
        anchor=Anchor(line_id="L1"),
        duration_ms=1000,
        intensity=0.5,
        request=LibraryRequest(query="x"),
        asset=asset,
    )


def test_credits_list_each_file_once() -> None:
    knock = Asset(
        path="a.wav",
        source="cinemaudio starter library",
        license="CC0-1.0",
        attribution="Three knocks",
        url="https://example.org/synth.py",  # type: ignore[arg-type]
    )
    sheet = CueSheet(cues=[cue("c1", knock), cue("c2", knock), cue("c3", None)])
    text = credits_markdown("Scandal", sheet)
    assert text.count("Three knocks") == 1
    assert "Used by: c1, c2" in text
    assert "Source: https://example.org/synth.py" in text
    assert "No asset chosen yet for: c3" in text
    assert "No music or sound effects" in credits_markdown("Scandal", CueSheet(cues=[]))
