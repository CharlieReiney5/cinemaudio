# Agentic Audiobook Studio

Turn a document into a finished audiobook — with an optional full-cast,
scored production for novels and character-driven stories.

The POC is a **local command-line tool** (no server, no web UI yet).

## Contents

- `project-plan.md` — the full project plan: vision, MVP scope, agent
  architecture, cost-first technical research, pricing model, roadmap.
- `test-corpus/` — public-domain test texts (Project Gutenberg):
  - `a-scandal-in-bohemia.txt` — first pipeline test (~8.5k words)
  - `the-great-gatsby.txt` — full-novel proof run (~48k words)
  - `the-adventures-of-sherlock-holmes.txt` — full collection, bonus (~108k words)

## Setup (Phase 0)

Requirements: Python 3.10–3.12 (Kokoro doesn't support 3.13 yet; `uv`
fetches 3.12 for you), `ffmpeg`, `espeak-ng`, and — from Phase 2 on — an
Anthropic API key (see `.env.example`; not needed yet).

```bash
brew install uv ffmpeg espeak-ng
uv sync                      # creates .venv, installs Kokoro + deps
uv run audiobook init        # check the environment
```

## Usage

```bash
uv run audiobook estimate test-corpus/a-scandal-in-bohemia.txt   # read-only: chars, duration, cost
uv run audiobook produce  test-corpus/a-scandal-in-bohemia.txt   # -> projects/<name>/out/<name>.mp3
    # options: --voice af_heart  --speed 1.0  --out-dir projects  --yes
uv run pytest                                                    # tests (no model download)
```

`produce` asks you once per document to confirm you have the rights to it
(logged to `projects/<name>/rights.json`), shows the estimate, then
synthesizes. It is resumable: rerun after a failure and finished clips are
reused. Chapter markers are written into the MP3 (ID3) and to
`out/chapters.txt`. Kokoro downloads its ~300 MB model on first run.

## Quick start

See `project-plan.md` §7 (Roadmap). Phase 0: plain-text file → Kokoro
narration → MP3. No agents yet — prove the boring path first.
