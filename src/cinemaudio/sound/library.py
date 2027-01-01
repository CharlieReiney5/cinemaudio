"""The royalty-free sound library (SND-1, SND-6).

A library is a TOML manifest: one ``[[assets]]`` table per sound, with its type,
moods, tags, and the license and source to credit. The built-in starter library is
synthesized by recipes in :mod:`cinemaudio.sound.synth`; a user library points at
audio files next to its manifest. Both are searched the same way, so the sound
director never knows (or cares) where a sound came from.

Search is deliberately simple and explainable: a score from mood and keyword
overlap, so a trace can say *why* a sound was picked. Built-in renders are cached
once per machine, then copied into each project, so tests and new projects never
pay for synthesis twice.
"""

import os
import re
import shutil
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import AnyUrl, Field, model_validator

from cinemaudio.cache import content_key
from cinemaudio.schemas import Asset, CueType, Tempo
from cinemaudio.schemas._base import Id, StrictModel, Tag, duplicates
from cinemaudio.sound import synth

STARTER_MANIFEST = Path(__file__).with_name("starter-library.toml")
SOUND_CACHE_ENV = "CINEMAUDIO_SOUND_CACHE"
_WORD = re.compile(r"[a-z]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "at", "by", "for", "from", "in", "into", "is", "it", "of", "on",
    "or", "the", "to", "with", "sfx", "bed", "amb", "sting",
})  # fmt: skip


def _words(text: str) -> set[str]:
    """Lower-case search words in ``text``, without filler words."""
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP_WORDS}


class LibraryError(LookupError):
    """A manifest is invalid, or no sound matches a request."""


class LibraryInfo(StrictModel):
    """Who made a library and under which terms; entries inherit these."""

    name: str = Field(min_length=1)
    license: str = Field(min_length=1)
    url: AnyUrl | None = None
    attribution: str | None = None


class LibraryEntry(StrictModel):
    """One sound in a library."""

    id: Id
    type: CueType
    title: str = Field(min_length=1)
    moods: list[Tag] = Field(default_factory=list)
    tags: list[Tag] = Field(default_factory=list)
    loop: bool = False
    energy: int | None = Field(
        default=None, ge=1, le=5, description="For beds: 1 = barely moving, 5 = driving."
    )
    tempo: Tempo | None = Field(default=None, description="For beds: slow, medium or fast.")
    recipe: str | None = Field(default=None, description="A built-in synth recipe.")
    file: str | None = Field(default=None, description="An audio file, relative to the manifest.")
    license: str | None = None
    source: str | None = None
    attribution: str | None = None
    url: AnyUrl | None = None

    @model_validator(mode="after")
    def _one_origin(self) -> Self:
        if (self.recipe is None) == (self.file is None):
            raise ValueError(f"{self.id}: give exactly one of `recipe` or `file`")
        if self.recipe is not None and self.recipe not in synth.RECIPES:
            raise ValueError(f"{self.id}: unknown recipe {self.recipe!r}")
        return self

    @property
    def words(self) -> frozenset[str]:
        """Every searchable word: id, title, moods and tags."""
        text = " ".join([self.id.replace("_", " "), self.title, *self.moods, *self.tags])
        return frozenset(_words(text))


class _Manifest(StrictModel):
    library: LibraryInfo
    assets: list[LibraryEntry] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Match:
    """A search hit and why it scored what it did."""

    entry: LibraryEntry
    score: float
    why: str


class Library:
    """One or more manifests, searchable as a single collection."""

    def __init__(self, manifests: Sequence[Path] = (STARTER_MANIFEST,)) -> None:
        self._entries: dict[str, tuple[LibraryEntry, LibraryInfo, Path]] = {}
        for path in manifests:
            self._load(path)

    def _load(self, path: Path) -> None:
        try:
            manifest = _Manifest.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
        except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
            raise LibraryError(f"{path}: {exc}") from exc
        ids = [e.id for e in manifest.assets]
        if dupes := duplicates(ids + [i for i in ids if i in self._entries]):
            raise LibraryError(f"{path}: duplicate sound ids: {', '.join(dupes)}")
        for entry in manifest.assets:
            self._entries[entry.id] = (entry, manifest.library, path.parent)

    @classmethod
    def with_extras(cls, extras: Iterable[Path]) -> "Library":
        """Load the starter library plus user manifests (which may not reuse its ids)."""
        return cls([STARTER_MANIFEST, *extras])

    def fingerprint(self) -> str:
        """Identity of every entry; part of the score cache key."""
        return content_key(synth.SYNTH_VERSION, [e for e, _, _ in self._entries.values()])

    def file_stamps(self) -> list[tuple[str, tuple[int, int] | None]]:
        """Size and modification time of every audio file the manifests point at.

        The same stamp :meth:`asset` copies by, so a run key built from these changes
        whenever a sound would be copied again (``None`` for a file that's missing).
        """
        stamps: list[tuple[str, tuple[int, int] | None]] = []
        for entry, _, base in self._entries.values():
            if entry.file is not None:
                path = (base / entry.file).resolve()
                try:
                    stamps.append((path.as_posix(), _file_stamp(path)))
                except OSError:
                    stamps.append((path.as_posix(), None))
        return stamps

    def entries(self, type: CueType | None = None) -> list[LibraryEntry]:
        """Every entry, optionally of one type, in manifest order."""
        return [e for e, _, _ in self._entries.values() if type is None or e.type is type]

    def get(self, sound_id: str) -> LibraryEntry:
        """Look a sound up by id."""
        try:
            return self._entries[sound_id][0]
        except KeyError:
            raise LibraryError(f"no sound {sound_id!r} in the library") from None

    def search(
        self,
        type: CueType,
        *,
        moods: Iterable[str] = (),
        keywords: Iterable[str] = (),
        limit: int = 5,
    ) -> list[Match]:
        """Rank sounds of ``type``: 2 points per matching mood, 1 per matching keyword."""
        want_moods = {m.lower() for m in moods}
        want_words = {w for k in keywords for w in _words(k)}
        hits = []
        for entry in self.entries(type):
            mood_hits = sorted(want_moods & {m.lower() for m in entry.moods})
            word_hits = sorted(want_words & entry.words)
            score = 2.0 * len(mood_hits) + len(word_hits)
            if score or not (want_moods or want_words):
                why = ", ".join([*(f"mood {m}" for m in mood_hits), *word_hits]) or "any"
                hits.append(Match(entry, score, why))
        hits.sort(key=lambda m: -m.score)  # stable: ties keep manifest order
        return hits[:limit]

    def resolve(self, query: str, type: CueType) -> LibraryEntry:
        """Find the sound for a cue's library query: an exact id, else the best match."""
        if query in self._entries and self.get(query).type is type:
            return self.get(query)
        words = sorted(_words(query))
        best = self.search(type, moods=words, keywords=words, limit=1)
        if not best or not best[0].score:
            raise LibraryError(f"no {type.value} in the library matches {query!r}")
        return best[0].entry

    def asset(self, entry: LibraryEntry, project_root: Path, cache_dir: Path) -> Asset:
        """Put the sound's audio in the project cache and describe it for the cue sheet."""
        _, info, base = self._entries[entry.id]
        if entry.recipe is not None:
            source = _render_cached(entry.recipe)
            suffix = ".wav"
        else:
            source = (base / (entry.file or "")).resolve()
            if not source.is_relative_to(base.resolve()):
                # A manifest travels with a project, so a cloned one could otherwise have
                # any file on this machine (a credentials file, say) copied into the
                # project's cache. Absolute paths, ``..`` and links all resolve here.
                raise LibraryError(
                    f"{entry.id}: {entry.file} is outside the library's folder {base}; "
                    "keep a library's audio files in the folder of its manifest"
                )
            if not source.is_file():
                raise LibraryError(f"{entry.id}: file not found: {source}")
            suffix = source.suffix
        # The file's name counts as well as its stamp: sounds from one pack often have
        # the same length (so size) and, once unzipped, the same modification time.
        key = content_key(
            entry.id, entry.recipe, entry.file, synth.SYNTH_VERSION, _file_stamp(source)
        )
        dest = cache_dir / "sound" / f"{key}{suffix}"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.tmp")
            shutil.copyfile(source, tmp)
            tmp.replace(dest)
        return Asset(
            path=dest.relative_to(project_root).as_posix(),
            source=entry.source or info.name,
            license=entry.license or info.license,
            attribution=entry.attribution or info.attribution or entry.title,
            url=entry.url or info.url,
        )


def _file_stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def sound_cache_dir() -> Path:
    """Machine-wide cache of rendered recipes: ``$CINEMAUDIO_SOUND_CACHE`` or the XDG cache."""
    if override := os.environ.get(SOUND_CACHE_ENV):
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "cinemaudio" / "sound"


def _render_cached(recipe: str) -> Path:
    """Render a recipe to a 16-bit WAV once per machine and return its path."""
    path = sound_cache_dir() / f"{recipe}-v{synth.SYNTH_VERSION}.wav"
    if not path.exists():
        synth.write_wav(path, synth.render_recipe(recipe))
    return path
