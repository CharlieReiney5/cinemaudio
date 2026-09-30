"""Text ingestion: cleaning, chapter splitting and TTS chunking (pure logic)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from audiobook import config


@dataclass
class Chapter:
    title: str
    paragraphs: list[str]


@dataclass
class Chunk:
    """One TTS call: a slice of text plus the pause to insert after it."""

    index: int  # global, 0-based; clip file is clips/{index+1:04d}.wav
    chapter_index: int
    text: str
    pause_after: str  # key into config.PAUSES


# --- Cleaning ---------------------------------------------------------------

_GUTENBERG_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
_GUTENBERG_END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", re.I)
_ILLUSTRATION = re.compile(r"\[Illustration[^\]]*\]", re.I)


def strip_gutenberg(text: str) -> str:
    """Drop Project Gutenberg header/footer boilerplate if the markers exist."""
    start = _GUTENBERG_START.search(text)
    if start:
        text = text[start.end():]
    end = _GUTENBERG_END.search(text)
    if end:
        text = text[: end.start()]
    return text


def clean_text(text: str) -> str:
    """Normalize raw text: BOM, line endings, Gutenberg boilerplate, markup."""
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    text = strip_gutenberg(text)
    text = _ILLUSTRATION.sub("", text)
    # Gutenberg marks italics as _word_; the underscores would be read aloud
    # or confuse the phonemizer.
    text = text.replace("_", "")
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines and unwrap hard-wrapped lines into one line each."""
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        joined = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if joined:
            paragraphs.append(joined)
    return paragraphs


# --- Chapters ---------------------------------------------------------------

# A heading is a block consisting of a single short line that is either
#   "CHAPTER 3" / "Chapter IV: The Title" / "PART ONE", or
#   a roman numeral, optionally with a period and an ALL-CAPS title
#   ("II.", "IX", "I. A SCANDAL IN BOHEMIA").
_HEADING_WORD = re.compile(r"^(chapter|part|book)\s+([ivxlcdm]+|\d+|[a-z]+)\b", re.I)
_ROMAN = r"M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
_HEADING_ROMAN = re.compile(rf"^(?=[IVXLCDM]){_ROMAN}\.?(\s+[^a-z]+)?$")
_MAX_HEADING_LEN = 80


def _is_heading_block(block: str) -> bool:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if len(lines) != 1 or len(lines[0]) > _MAX_HEADING_LEN:
        return False
    line = lines[0]
    return bool(_HEADING_WORD.match(line) or _HEADING_ROMAN.match(line))


def split_chapters(text: str, fallback_title: str = "Full Text") -> list[Chapter]:
    """Split cleaned text into chapters on Gutenberg-style headings.

    Text before the first heading becomes an "Opening" chapter. A heading
    immediately followed by another heading (e.g. story title then "I.") is
    merged into one title. With no headings, the whole text is one chapter.
    """
    chapters: list[Chapter] = []
    pending_title: str | None = None
    current = Chapter(title="Opening", paragraphs=[])

    for block in re.split(r"\n\s*\n", text):
        if _is_heading_block(block):
            heading = block.strip()
            if current.paragraphs:
                chapters.append(current)
            # Consecutive headings with no body between them get merged.
            pending_title = f"{pending_title} - {heading}" if pending_title else heading
            current = Chapter(title=pending_title, paragraphs=[])
        else:
            current.paragraphs.extend(split_paragraphs(block))
            if current.paragraphs:
                pending_title = None

    if current.paragraphs:
        chapters.append(current)
    if not chapters:
        return []
    if len(chapters) == 1 and chapters[0].title == "Opening":
        chapters[0].title = fallback_title
    return chapters


# --- Chunking ---------------------------------------------------------------

_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "mt", "vs", "etc", "no"}
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s|$)")


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences, avoiding common abbreviations/initials."""
    sentences = []
    start = 0
    for match in _SENTENCE_END.finditer(paragraph):
        word = paragraph[start: match.start()].split()[-1:] or [""]
        stem = word[0].strip("\"'“‘(").lower()
        # "Mr." / "Dr." or a single initial like "A." shouldn't end a sentence.
        if match.group().startswith(".") and (stem in _ABBREVIATIONS or len(stem) == 1):
            continue
        sentences.append(paragraph[start: match.end()].strip())
        start = match.end()
    rest = paragraph[start:].strip()
    if rest:
        sentences.append(rest)
    return sentences


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Break a sentence longer than max_chars at clause punctuation, then words."""
    if len(sentence) <= max_chars:
        return [sentence]
    pieces: list[str] = []
    buf = ""
    # Split after , ; : or dashes, keeping the punctuation with its clause.
    for part in re.split(r"(?<=[,;:—])\s*", sentence):
        for word_piece in _pack_words(part, max_chars) if len(part) > max_chars else [part]:
            candidate = f"{buf} {word_piece}".strip() if buf else word_piece
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    pieces.append(buf)
                buf = word_piece
    if buf:
        pieces.append(buf)
    return pieces


def _pack_words(text: str, max_chars: int) -> list[str]:
    out: list[str] = []
    buf = ""
    for word in text.split():
        candidate = f"{buf} {word}" if buf else word
        if len(candidate) <= max_chars or not buf:
            buf = candidate
        else:
            out.append(buf)
            buf = word
    if buf:
        out.append(buf)
    return out


def chunk_chapters(
    chapters: list[Chapter],
    min_chars: int = config.CHUNK_MIN_CHARS,
    max_chars: int = config.CHUNK_MAX_CHARS,
) -> list[Chunk]:
    """Pack sentences into TTS-sized chunks.

    - A chunk never crosses a chapter boundary.
    - A paragraph end closes the chunk, unless the chunk is still shorter than
      min_chars; then the next paragraph is bundled in (Kokoro is weak on very
      short utterances, e.g. one-line dialogue).
    - No chunk exceeds max_chars (long sentences are split at clauses/words).
    """
    chunks: list[Chunk] = []

    for ch_idx, chapter in enumerate(chapters):
        buf = ""
        buf_ends_paragraph = False

        def flush(pause: str) -> None:
            nonlocal buf, buf_ends_paragraph
            if buf:
                chunks.append(Chunk(len(chunks), ch_idx, buf, pause))
            buf = ""
            buf_ends_paragraph = False

        for paragraph in chapter.paragraphs:
            for sentence in split_sentences(paragraph):
                for piece in _split_long(sentence, max_chars):
                    if buf and len(buf) + 1 + len(piece) > max_chars:
                        flush("paragraph" if buf_ends_paragraph else "sentence")
                    buf = f"{buf} {piece}" if buf else piece
                    buf_ends_paragraph = False
            buf_ends_paragraph = True
            if len(buf) >= min_chars:
                flush("paragraph")
        flush("chapter")
        # The last chunk of a chapter always gets the chapter pause, even if
        # it was flushed at a paragraph end above.
        if chunks and chunks[-1].chapter_index == ch_idx:
            chunks[-1].pause_after = "chapter"

    return chunks


# --- Misc -----------------------------------------------------------------


def slugify(name: str) -> str:
    """'A Scandal in Bohemia.txt' -> 'a-scandal-in-bohemia-txt'. Pass a stem."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")
    return slug or "untitled"


def title_from_stem(stem: str) -> str:
    return re.sub(r"[-_]+", " ", stem).strip().title() or "Untitled"
