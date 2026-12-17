"""Turn every cue's request into an audio file with its credits (SND-1, SND-6).

A library request resolves to a sound in the library; a generate request goes to
the generator configured for that cue type (music for beds and stingers, SFX for
ambience and spot effects). Generated audio is cached by provider fingerprint,
prompt, length and loop flag, so a rerun reuses it instead of paying again.
"""

from collections.abc import Mapping
from pathlib import Path

from cinemaudio.cache import ContentCache, content_key, write_atomic
from cinemaudio.providers import ProviderError, SoundProvider
from cinemaudio.schemas import Asset, Cue, CueSheet, CueType, GenerateRequest
from cinemaudio.sound.library import Library

LOOPING = frozenset({CueType.MUSIC_BED, CueType.AMBIENCE})
MUSIC_CUES = frozenset({CueType.MUSIC_BED, CueType.STINGER})


def generator_kind(cue_type: CueType) -> str:
    """Which provider setting serves a cue type: ``music`` or ``sfx``."""
    return "music" if cue_type in MUSIC_CUES else "sfx"


def resolve_assets(
    cue_sheet: CueSheet,
    library: Library,
    generators: Mapping[str, SoundProvider | None],
    root: Path,
    cache: ContentCache,
) -> CueSheet:
    """Give every cue an asset; cues that already have one are left alone."""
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
    kind = generator_kind(cue.type)
    generator = generators.get(kind)
    if generator is None:
        raise ProviderError(
            f"cue {cue.id} asks to generate a sound, but no {kind} generator is set "
            f'(set providers.{kind}, e.g. sfx = "elevenlabs", or use a library query)'
        )
    duration = cue.duration_ms if isinstance(cue.duration_ms, int) else None
    loop = cue.type in LOOPING
    key = content_key(generator.fingerprint(), cue.request.prompt, duration, loop)
    meta = cache.path("generated", key, ".json")
    if meta.exists():
        return Asset.model_validate_json(meta.read_text(encoding="utf-8"))
    sound = generator.generate(cue.request.prompt, duration_ms=duration, loop=loop)
    audio = cache.path("generated", key, sound.suffix)
    write_atomic(audio, sound.data)
    asset = Asset(
        path=audio.relative_to(root).as_posix(),
        source=sound.source,
        license=sound.license,
        attribution=sound.attribution,
    )
    write_atomic(meta, asset.model_dump_json(indent=2).encode())
    return asset
