from __future__ import annotations

from audiobook import config
from audiobook.text import (
    chunk_chapters,
    clean_text,
    slugify,
    split_chapters,
    split_paragraphs,
    split_sentences,
    strip_gutenberg,
    Chapter,
)

GUTENBERG = """﻿The Project Gutenberg eBook of Something

Title: Something

*** START OF THE PROJECT GUTENBERG EBOOK SOMETHING
LONG TITLE ***

Real text here.

*** END OF THE PROJECT GUTENBERG EBOOK SOMETHING ***

License boilerplate.
"""


def test_strip_gutenberg_multiline_markers() -> None:
    assert strip_gutenberg(GUTENBERG).strip() == "Real text here."


def test_strip_gutenberg_noop_without_markers() -> None:
    assert strip_gutenberg("plain text") == "plain text"


def test_clean_text_removes_bom_crlf_and_italics() -> None:
    out = clean_text("﻿Always _the_ woman.\r\nNext line.")
    assert out == "Always the woman.\nNext line."


def test_split_paragraphs_unwraps_lines() -> None:
    text = "To Sherlock Holmes she is\nalways the woman.\n\n\nI had seen\nlittle of Holmes."
    assert split_paragraphs(text) == [
        "To Sherlock Holmes she is always the woman.",
        "I had seen little of Holmes.",
    ]


def test_split_chapters_on_scandal(scandal_snippet: str) -> None:
    chapters = split_chapters(clean_text(scandal_snippet))
    # "I. A SCANDAL IN BOHEMIA" + "I." merge into one title; then "II."
    assert [c.title for c in chapters] == ["I. A SCANDAL IN BOHEMIA - I.", "II."]
    assert chapters[0].paragraphs[0].startswith("To Sherlock Holmes she is always the woman.")
    assert chapters[1].paragraphs[0].startswith("At three o’clock precisely")


def test_split_chapters_keeps_opening_and_ignores_toc_lists() -> None:
    text = "My Book\n\nI\nII\nIII\n\nDedication.\n\n  I\n\nFirst chapter.\n\nCHAPTER 2\n\nSecond."
    chapters = split_chapters(text)
    assert [c.title for c in chapters] == ["Opening", "I", "CHAPTER 2"]
    assert chapters[0].paragraphs == ["My Book", "I II III", "Dedication."]


def test_split_chapters_fallback_single_chapter() -> None:
    chapters = split_chapters("Just some prose.\n\nMore prose.", fallback_title="My Story")
    assert len(chapters) == 1
    assert chapters[0].title == "My Story"


def test_all_caps_word_is_not_a_heading() -> None:
    chapters = split_chapters("Intro.\n\nDID\n\nMore.")
    assert len(chapters) == 1


def test_split_sentences_handles_abbreviations_and_quotes() -> None:
    s = "“You are Mr. Holmes?” he said. It was Dr. Watson! Quite so."
    assert split_sentences(s) == [
        "“You are Mr. Holmes?”",
        "he said.",
        "It was Dr. Watson!",
        "Quite so.",
    ]


def test_chunks_respect_limits_and_preserve_text(scandal_snippet: str) -> None:
    chapters = split_chapters(clean_text(scandal_snippet))
    chunks = chunk_chapters(chapters)
    assert chunks, "expected some chunks"
    assert all(len(c.text) <= config.CHUNK_MAX_CHARS for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # Every word survives chunking, in order.
    for ch_idx, chapter in enumerate(chapters):
        original = " ".join(chapter.paragraphs).split()
        rebuilt = " ".join(c.text for c in chunks if c.chapter_index == ch_idx).split()
        assert rebuilt == original


def test_chunks_bundle_short_paragraphs_and_mark_pauses() -> None:
    chapters = [
        Chapter("One", ["“Yes.”", "“No.”", "A" * 20 + " " + "b" * 90 + "."]),
        Chapter("Two", ["Short end."]),
    ]
    chunks = chunk_chapters(chapters, min_chars=100, max_chars=250)
    # The two one-word lines are bundled into the next paragraph.
    assert chunks[0].text.startswith("“Yes.” “No.” AAAA")
    assert chunks[0].pause_after == "chapter"
    # Chunks never cross chapters; the last chunk of each gets the chapter pause.
    assert chunks[1].chapter_index == 1
    assert chunks[1].text == "Short end."
    assert chunks[1].pause_after == "chapter"


def test_long_sentence_is_split_under_max() -> None:
    sentence = ", ".join(["word " * 10] * 10).strip() + "."
    chunks = chunk_chapters([Chapter("x", [sentence])], min_chars=10, max_chars=80)
    assert len(chunks) > 1
    assert all(len(c.text) <= 80 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == sentence.split()


def test_paragraph_pause_between_long_paragraphs() -> None:
    para = "This sentence is reasonably long so that it passes the minimum size. " * 2
    chunks = chunk_chapters([Chapter("x", [para.strip(), para.strip()])], min_chars=100, max_chars=250)
    assert [c.pause_after for c in chunks] == ["paragraph", "chapter"]


def test_slugify() -> None:
    assert slugify("a-scandal-in-bohemia") == "a-scandal-in-bohemia"
    assert slugify("The Great Gatsby (1925)") == "the-great-gatsby-1925"
    assert slugify("Café Noir") == "cafe-noir"
    assert slugify("!!!") == "untitled"
