"""Manifest/skip logic, rights logging, estimate and assembly - with a fake TTS."""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf

from audiobook import audio, pipeline, rights
from audiobook.manifest import Manifest, clip_key, clip_name


def _book(tmp_path: Path, text: str) -> tuple[pipeline.Book, pipeline.Project]:
    src = tmp_path / "Scandal Snippet.txt"
    src.write_text(text, encoding="utf-8")
    book = pipeline.prepare_book(src)
    project = pipeline.Project(tmp_path / "projects" / book.slug)
    project.create()
    return book, project


def test_prepare_book_slug_and_folders(tmp_path: Path, scandal_snippet: str) -> None:
    book, project = _book(tmp_path, scandal_snippet)
    assert book.slug == "scandal-snippet"
    for sub in ("text", "clips", "out"):
        assert (project.root / sub).is_dir()
    pipeline.write_text_artifacts(book, project)
    chunks = json.loads((project.text_dir / "chunks.json").read_text(encoding="utf-8"))
    assert len(chunks) == len(book.chunks)
    assert chunks[0]["clip"] == "0001.wav"


def test_clip_key_depends_on_text_voice_speed() -> None:
    base = clip_key("hello", "af_heart", 1.0)
    assert base == clip_key("hello", "af_heart", 1.0)
    assert base != clip_key("hello!", "af_heart", 1.0)
    assert base != clip_key("hello", "bm_george", 1.0)
    assert base != clip_key("hello", "af_heart", 1.1)


def test_manifest_requires_file_and_matching_hash(tmp_path: Path) -> None:
    m = Manifest(tmp_path / "manifest.json")
    m.record("0001.wav", "k1")
    assert not m.is_done(tmp_path, "0001.wav", "k1")  # file missing
    (tmp_path / "0001.wav").write_bytes(b"x")
    assert m.is_done(tmp_path, "0001.wav", "k1")
    assert not m.is_done(tmp_path, "0001.wav", "k2")  # text/voice changed
    assert Manifest(tmp_path / "manifest.json").clips == {"0001.wav": "k1"}  # persisted


def test_synthesize_resumes_and_only_redoes_changed_clips(tmp_path: Path, scandal_snippet: str, fake_tts) -> None:
    book, project = _book(tmp_path, scandal_snippet)
    n = len(book.chunks)

    stats = pipeline.synthesize(book, project, fake_tts, "af_heart", 1.0, log=lambda _: None)
    assert stats.synthesized_chunks == n and len(fake_tts.calls) == n
    assert sorted(p.name for p in project.clips_dir.glob("*.wav")) == [clip_name(i) for i in range(n)]

    # Rerun: everything cached.
    stats = pipeline.synthesize(book, project, fake_tts, "af_heart", 1.0, log=lambda _: None)
    assert stats.cached_chunks == n and stats.synthesized_chunks == 0

    # Simulate a crash that lost one clip, and an edit to another chunk.
    (project.clips_dir / clip_name(0)).unlink()
    book.chunks[2].text += " Edited."
    fake_tts.calls.clear()
    stats = pipeline.synthesize(book, project, fake_tts, "af_heart", 1.0, log=lambda _: None)
    assert stats.synthesized_chunks == 2
    assert fake_tts.calls == [book.chunks[0].text, book.chunks[2].text]

    # Changing the voice invalidates every clip.
    stats = pipeline.synthesize(book, project, fake_tts, "bm_george", 1.0, log=lambda _: None)
    assert stats.synthesized_chunks == n


def test_assemble_wav_pauses_and_chapter_marks(tmp_path: Path) -> None:
    sr = 1000
    clips = []
    for i, n in enumerate([500, 1000, 250]):
        p = tmp_path / f"{i}.wav"
        sf.write(p, [0.0] * n, sr)
        clips.append(p)
    duration, marks = audio.assemble_wav(
        clips, [0.1, 2.0, 0.0], [0, 0, 1], ["One", "Two"], tmp_path / "out.wav", sample_rate=sr
    )
    # 500 + 100 + 1000 + 2000 + 250 samples
    assert duration == 3.85
    assert [(m.title, m.start_ms, m.end_ms) for m in marks] == [("One", 0, 3600), ("Two", 3600, 3850)]
    assert sf.info(str(tmp_path / "out.wav")).frames == 3850


def test_ffmetadata_and_chapters_txt() -> None:
    marks = [audio.ChapterMark("I. A=B; #1", 0, 65_000), audio.ChapterMark("II.", 65_000, 3_725_000)]
    meta = audio.ffmetadata("Scandal", marks)
    assert meta.startswith(";FFMETADATA1\ntitle=Scandal\n")
    assert "START=65000\nEND=3725000\ntitle=II." in meta
    assert "title=I. A\\=B\\; \\#1" in meta
    assert audio.chapters_txt(marks) == "00:00:00 I. A=B; #1\n00:01:05 II.\n"


def test_estimate_kokoro_is_free(tmp_path: Path, scandal_snippet: str) -> None:
    book, _ = _book(tmp_path, scandal_snippet)
    est = pipeline.estimate(book)
    assert est.chars == sum(len(c.text) for c in book.chunks)
    assert est.minutes == est.chars / 900
    assert [(t.name, usd) for t, usd in est.costs] == [("kokoro", 0.0)]
    assert "$0.00" in pipeline.format_estimate(book, est)


def test_rights_confirmation_logged_with_hash(tmp_path: Path) -> None:
    src = tmp_path / "doc.txt"
    src.write_text("hello", encoding="utf-8")
    digest = rights.sha256_file(src)
    path = tmp_path / "rights.json"
    assert not rights.already_confirmed(path, digest)
    rights.record_confirmation(path, src, digest, "--yes flag")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["sha256"] == digest and record["method"] == "--yes flag"
    assert record["file"] == str(src.resolve()) and record["confirmed_at"]
    assert rights.already_confirmed(path, digest)
    assert not rights.already_confirmed(path, "different-hash")
