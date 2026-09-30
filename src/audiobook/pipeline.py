"""Pipeline stages as plain functions (the CLI - and later a web app - wraps these)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import soundfile as sf

from audiobook import audio, config
from audiobook.manifest import Manifest, clip_key, clip_name
from audiobook.text import Chapter, Chunk, chunk_chapters, clean_text, slugify, split_chapters, title_from_stem
from audiobook.tts.base import TTSProvider

Log = Callable[[str], None]


@dataclass
class Book:
    source: Path
    slug: str
    title: str
    chapters: list[Chapter]
    chunks: list[Chunk]

    @property
    def char_count(self) -> int:
        """Characters actually sent to TTS (what paid tiers bill on)."""
        return sum(len(c.text) for c in self.chunks)


@dataclass
class Project:
    root: Path

    @property
    def text_dir(self) -> Path:
        return self.root / "text"

    @property
    def clips_dir(self) -> Path:
        return self.root / "clips"

    @property
    def out_dir(self) -> Path:
        return self.root / "out"

    @property
    def rights_path(self) -> Path:
        return self.root / "rights.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def create(self) -> None:
        for d in (self.text_dir, self.clips_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)


# --- Ingest -----------------------------------------------------------------


def prepare_book(source: Path) -> Book:
    """Read, clean, split into chapters and chunk a plain-text file."""
    raw = source.read_text(encoding="utf-8")
    title = title_from_stem(source.stem)
    chapters = split_chapters(clean_text(raw), fallback_title=title)
    if not chapters:
        raise ValueError(f"No readable text found in {source}")
    return Book(source, slugify(source.stem), title, chapters, chunk_chapters(chapters))


def write_text_artifacts(book: Book, project: Project) -> None:
    """Save cleaned chapters and chunks for inspection/debugging."""
    for i, chapter in enumerate(book.chapters, start=1):
        body = chapter.title + "\n\n" + "\n\n".join(chapter.paragraphs) + "\n"
        (project.text_dir / f"{i:02d}-{slugify(chapter.title)}.txt").write_text(body, encoding="utf-8")
    chunks = [
        {"clip": clip_name(c.index), "chapter": c.chapter_index, "pause_after": c.pause_after, "text": c.text}
        for c in book.chunks
    ]
    (project.text_dir / "chunks.json").write_text(json.dumps(chunks, indent=1, ensure_ascii=False), encoding="utf-8")


# --- Estimate ---------------------------------------------------------------


@dataclass
class Estimate:
    chars: int
    chunks: int
    chapters: int
    minutes: float
    costs: list[tuple[config.TTSTier, float]] = field(default_factory=list)


def estimate(book: Book, speed: float = 1.0) -> Estimate:
    chars = book.char_count
    costs = [(tier, chars / 1_000_000 * tier.usd_per_million_chars) for tier in config.TTS_TIERS]
    return Estimate(
        chars=chars,
        chunks=len(book.chunks),
        chapters=len(book.chapters),
        minutes=chars / config.CHARS_PER_MINUTE / speed,
        costs=costs,
    )


def format_estimate(book: Book, est: Estimate) -> str:
    lines = [
        f"Title:      {book.title}",
        f"Chapters:   {est.chapters}",
        f"Characters: {est.chars:,}",
        f"TTS chunks: {est.chunks:,}",
        f"Est. audio: {format_duration(est.minutes * 60)} (~{config.CHARS_PER_MINUTE} chars/min)",
        "Cost:",
    ]
    for tier, usd in est.costs:
        lines.append(
            f"  {tier.label:<24} {est.chars:,} chars x ${tier.usd_per_million_chars:g}/1M = ${usd:,.2f}"
        )
    return "\n".join(lines)


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s"


# --- Synthesis --------------------------------------------------------------


@dataclass
class SynthStats:
    synthesized_chunks: int = 0
    synthesized_chars: int = 0
    cached_chunks: int = 0


def synthesize(
    book: Book,
    project: Project,
    provider: TTSProvider,
    voice: str,
    speed: float,
    log: Log = print,
) -> SynthStats:
    """Render every chunk to clips/NNNN.wav, skipping clips already done."""
    manifest = Manifest(project.manifest_path)
    stats = SynthStats()
    for ch_idx, chapter in enumerate(book.chapters):
        chunks = [c for c in book.chunks if c.chapter_index == ch_idx]
        new = 0
        log(f"[{ch_idx + 1}/{len(book.chapters)}] {chapter.title} ({len(chunks)} chunks)")
        for chunk in chunks:
            name = clip_name(chunk.index)
            key = clip_key(chunk.text, voice, speed)
            if manifest.is_done(project.clips_dir, name, key):
                stats.cached_chunks += 1
                continue
            samples = provider.synthesize(chunk.text, voice, speed)
            # Write to a temp file then rename, so an interrupted run never
            # leaves a truncated clip that looks finished.
            tmp = project.clips_dir / f"{name}.partial.wav"
            sf.write(tmp, samples, provider.sample_rate, subtype="PCM_16")
            tmp.replace(project.clips_dir / name)
            manifest.record(name, key)
            stats.synthesized_chunks += 1
            stats.synthesized_chars += len(chunk.text)
            new += 1
        log(f"      done: {new} synthesized, {len(chunks) - new} reused")
    return stats


# --- Mix & encode -----------------------------------------------------------


@dataclass
class RenderResult:
    mp3_path: Path
    chapters_txt_path: Path
    duration_seconds: float


def render(book: Book, project: Project, sample_rate: int = config.SAMPLE_RATE) -> RenderResult:
    """Concatenate clips with pauses, then loudness-normalize + encode to MP3."""
    clip_paths = [project.clips_dir / clip_name(c.index) for c in book.chunks]
    pauses = [config.PAUSES[c.pause_after] for c in book.chunks]
    pauses[-1] = 0.0  # no trailing silence at the very end
    wav_path = project.out_dir / "_assembled.wav"
    duration, marks = audio.assemble_wav(
        clip_paths,
        pauses,
        [c.chapter_index for c in book.chunks],
        [ch.title for ch in book.chapters],
        wav_path,
        sample_rate,
    )
    meta_path = project.out_dir / "chapters.ffmeta"
    meta_path.write_text(audio.ffmetadata(book.title, marks), encoding="utf-8")
    txt_path = project.out_dir / "chapters.txt"
    txt_path.write_text(audio.chapters_txt(marks), encoding="utf-8")

    mp3_path = project.out_dir / f"{book.slug}.mp3"
    audio.encode_mp3(wav_path, meta_path, mp3_path)
    wav_path.unlink()  # intermediate; clips/ can always rebuild it
    return RenderResult(mp3_path, txt_path, duration)
