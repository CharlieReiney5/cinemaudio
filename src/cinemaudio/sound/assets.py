"""Turn every cue's request into an audio file with its credits (SND-1, SND-6).

A library request resolves to a sound in the library; a generate request goes to
the generator configured for that cue type (music for beds and stingers, SFX for
ambience and spot effects). Generated audio is cached by provider fingerprint,
prompt, generated length and loop flag, so a rerun reuses it instead of paying again.

The generated length depends only on the cue's type, never on its span: a looping
sound is made as one :data:`LOOP_CLIP_MS` clip that the mixer repeats, and a one-shot
as one :data:`ONE_SHOT_CLIP_MS` clip that the mixer trims to the cue. Moving or
retiming a cue, or editing the line it sits on, therefore never buys the same sound
again. A run also stops before it would generate more than ``max_new`` sounds.
"""

from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from cinemaudio.cache import ContentCache, content_key, write_atomic
from cinemaudio.providers import ProviderError, SoundProvider
from cinemaudio.schemas import Asset, Cue, CueSheet, CueType, GenerateRequest
from cinemaudio.sound.library import Library

LOOPING = frozenset({CueType.MUSIC_BED, CueType.AMBIENCE})
MUSIC_CUES = frozenset({CueType.MUSIC_BED, CueType.STINGER})
LOOP_CLIP_MS = 15_000
"""Length of a generated bed or ambience; the mixer loops it to fill the cue."""
ONE_SHOT_CLIP_MS = 5_000
"""Length of a generated spot effect or stinger; the mixer trims it to the cue."""
MAX_NEW_GENERATED = 10
"""Default cap on sounds one run may newly generate (each one is a paid request)."""


def generated_length_ms(cue: Cue) -> int:
    """How long a generated sound for ``cue`` is made: one fixed length per kind."""
    return LOOP_CLIP_MS if cue.type in LOOPING else ONE_SHOT_CLIP_MS


def generator_kind(cue_type: CueType) -> str:
    """Which provider setting serves a cue type: ``music`` or ``sfx``."""
    return "music" if cue_type in MUSIC_CUES else "sfx"


class _Generated:
    """Where one generated sound's record and audio live in the cache."""

    def __init__(
        self,
        cue: Cue,
        request: GenerateRequest,
        generator: SoundProvider,
        root: Path,
        cache: ContentCache,
    ) -> None:
        self.generator = generator
        self.prompt = request.prompt
        self.length_ms = generated_length_ms(cue)
        self.loop = cue.type in LOOPING
        self.key = content_key(generator.fingerprint(), self.prompt, self.length_ms, self.loop)
        self.meta = cache.path("generated", self.key, ".json")
        self.root = root

    def cached(self) -> Asset | None:
        """Return the saved asset, or ``None`` if its record is bad or its audio is gone."""
        try:
            asset = Asset.model_validate_json(self.meta.read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            return None
        return asset if (self.root / asset.path).is_file() else None


def resolve_assets(
    cue_sheet: CueSheet,
    library: Library,
    generators: Mapping[str, SoundProvider | None],
    root: Path,
    cache: ContentCache,
    *,
    max_new: int = MAX_NEW_GENERATED,
) -> CueSheet:
    """Give every cue an asset; cues that already have one are left alone.

    Before anything is generated, the sounds that aren't cached yet are counted
    (one per distinct prompt and kind); more than ``max_new`` stops the run.
    """
    pending = [c for c in cue_sheet.cues if not c.asset]
    new = {
        job.key
        for cue in pending
        if isinstance(cue.request, GenerateRequest)
        and (job := _job(cue, cue.request, generators, root, cache)).cached() is None
    }
    if len(new) > max_new:
        raise ProviderError(
            f"this run would generate {len(new)} new sounds, more than the limit of {max_new}; "
            "use library sounds for some cues, or raise [sound] max_new_generated"
        )
    return cue_sheet.model_copy(
        update={
            "cues": [
                cue
                if cue.asset
                else cue.model_copy(update={"asset": _asset(cue, library, generators, root, cache)})
                for cue in cue_sheet.cues
            ]
        }
    )


def _job(
    cue: Cue,
    request: GenerateRequest,
    generators: Mapping[str, SoundProvider | None],
    root: Path,
    cache: ContentCache,
) -> _Generated:
    kind = generator_kind(cue.type)
    generator = generators.get(kind)
    if generator is None:
        raise ProviderError(
            f"cue {cue.id} asks to generate a sound, but no {kind} generator is set "
            f'(set providers.{kind}, e.g. sfx = "elevenlabs", or use a library query)'
        )
    return _Generated(cue, request, generator, root, cache)


def _asset(
    cue: Cue,
    library: Library,
    generators: Mapping[str, SoundProvider | None],
    root: Path,
    cache: ContentCache,
) -> Asset:
    if not isinstance(cue.request, GenerateRequest):
        entry = library.resolve(cue.request.query, cue.type)
        return library.asset(entry, root, cache.root)
    job = _job(cue, cue.request, generators, root, cache)
    if (asset := job.cached()) is not None:
        return asset
    sound = job.generator.generate(job.prompt, duration_ms=job.length_ms, loop=job.loop)
    audio = cache.path("generated", job.key, sound.suffix)
    write_atomic(audio, sound.data)
    asset = Asset(
        path=audio.relative_to(root).as_posix(),
        source=sound.source,
        license=sound.license,
        attribution=sound.attribution,
    )
    write_atomic(job.meta, asset.model_dump_json(indent=2).encode())
    return asset
