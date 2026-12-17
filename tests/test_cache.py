from pathlib import Path

from cinemaudio.cache import ContentCache, content_key, write_atomic
from cinemaudio.schemas import Character


def test_content_key_is_stable_and_sensitive() -> None:
    holmes = Character(id="holmes", name="Sherlock Holmes")
    assert content_key("v1", holmes, [1, 2]) == content_key("v1", holmes, [1, 2])
    assert content_key("v1", holmes, [1, 2]) != content_key("v1", holmes, [2, 1])
    assert content_key("v1", {"a": 1, "b": 2}) == content_key("v1", {"b": 2, "a": 1})
    assert len(content_key("x")) == 64


def test_write_atomic_replaces_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "file.bin"
    write_atomic(target, b"one")
    write_atomic(target, b"two")
    assert target.read_bytes() == b"two"
    assert [p.name for p in target.parent.iterdir()] == ["file.bin"]


def test_cache_round_trip(tmp_path: Path) -> None:
    cache = ContentCache(tmp_path)
    holmes = Character(id="holmes", name="Sherlock Holmes")
    assert cache.load_model("cast", "k1", Character) is None
    path = cache.save_model("cast", "k1", holmes)
    assert path.parent.name == "cast"
    assert cache.load_model("cast", "k1", Character) == holmes
