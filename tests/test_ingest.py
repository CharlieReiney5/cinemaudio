from pathlib import Path

import pytest

from cinemaudio.ingest import IngestError, build_chapter, ingest_txt, select, split_paragraphs

GUTENBERG = """Header junk
*** START OF THE PROJECT GUTENBERG EBOOK TEST ***

I. A TITLE

First paragraph
wrapped over lines.

\u201cA quote,\u201d said he.

*** END OF THE PROJECT GUTENBERG EBOOK TEST ***
License junk
"""


def test_split_strips_gutenberg_and_unwraps() -> None:
    assert split_paragraphs(GUTENBERG) == [
        "I. A TITLE",
        "First paragraph wrapped over lines.",
        "\u201cA quote,\u201d said he.",
    ]


def test_select_by_markers() -> None:
    paragraphs = ["one", "two three", "four", "five"]
    assert select(paragraphs, "two", "four") == ["two three", "four"]
    assert select(paragraphs, None, None) == paragraphs
    with pytest.raises(IngestError, match="start text 'six' not found"):
        select(paragraphs, "six", None)
    with pytest.raises(IngestError, match="not found after the start"):
        select(paragraphs, "four", "one")


def test_build_chapter_offsets_and_headings() -> None:
    chapter = build_chapter("ch01", ["I. A TITLE", "Some text.", "\u201cSHOUT!\u201d"])
    assert chapter.text == "I. A TITLE\n\nSome text.\n\n\u201cSHOUT!\u201d"
    assert [p.heading for p in chapter.paragraphs] == [True, False, False]
    second = chapter.paragraphs[1]
    assert chapter.text[second.start : second.end] == "Some text."
    assert chapter.paragraph_at(second.start + 3) == 1
    with pytest.raises(IngestError, match="no text"):
        build_chapter("ch01", [])


def test_ingest_the_scene(scandal_path: Path) -> None:
    source = ingest_txt(scandal_path, start="His manner was not effusive", end="Read it aloud.")
    chapter = source.chapters[0]
    assert len(chapter.paragraphs) == 17
    assert chapter.text.startswith("His manner was not effusive.")
    assert chapter.text.endswith("Read it aloud.\u201d")
    assert len(source.sha256) == 64


def test_ingest_missing_file(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="can't read"):
        ingest_txt(tmp_path / "nope.txt")


def test_ingest_non_utf8_file_is_a_clear_error(tmp_path: Path) -> None:
    """A Windows-1252 file is a user error the CLI reports, not a traceback."""
    path = tmp_path / "story.txt"
    path.write_bytes("\u201cCaf\u00e9,\u201d said he.".encode("cp1252"))
    with pytest.raises(IngestError, match=r"story\.txt isn't UTF-8 text \(found byte 0x93\)"):
        ingest_txt(path)
