"""Credits for every sound in a render (SND-6).

Each asset on the cue sheet carries its source and license, so credits are a
straight read of the cue sheet: one entry per distinct file, listing the cues that
use it. ``cinemaudio credits`` prints this, and every scored run writes it to
``build/CREDITS.md`` next to the MP3.
"""

from cinemaudio.schemas import Asset, CueSheet


def credits_markdown(title: str, cue_sheet: CueSheet) -> str:
    """Markdown credits for ``cue_sheet``; says so plainly when there are no sounds."""
    used: dict[str, tuple[Asset, list[str]]] = {}
    for cue in cue_sheet.cues:
        if cue.asset is not None:
            used.setdefault(cue.asset.path, (cue.asset, []))[1].append(cue.id)
    lines = [f"# Sound credits: {title}", ""]
    if not used:
        return "\n".join([*lines, "No music or sound effects are used.", ""])
    for asset, cues in sorted(used.values(), key=lambda pair: pair[0].attribution or ""):
        name = asset.attribution or asset.path.rsplit("/", 1)[-1]
        lines.append(f"- **{name}**. {asset.source}. License: {asset.license}.")
        if asset.url:
            lines.append(f"  Source: {asset.url}")
        lines.append(f"  Used by: {', '.join(cues)}")
    unlicensed = [c.id for c in cue_sheet.cues if c.asset is None]
    if unlicensed:
        lines += ["", f"No asset chosen yet for: {', '.join(unlicensed)}"]
    return "\n".join([*lines, ""])
