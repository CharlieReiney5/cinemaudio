# cinemaudio

Turn text into **cinematic audio**: an open-source agentic pipeline, built on LangGraph, that adapts books and
nonfiction into multi-voice productions with a musical score and sound effects.

- **Fiction:** narration and casted dialogue, scored and sound-designed scene by scene.
- **Nonfiction and textbooks:** a faithful multi-voice narration (for example host + expert)
  that keeps the source's content and structure, paced with music.
- **Bring your own providers:** swap the script LLM, voice, music and sound-effects providers
  in config and use your own API keys. A free local stack runs with no keys.

> Status: Phase 1, one scene end to end. `cinemaudio run` turns a scene of
> *A Scandal in Bohemia* into a three-voice MP3 at -16 LUFS on the free local stack.
> Music and sound effects come next (Phase 2). See the [project plan](docs/product/project-plan.md).

## Quick start

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/).

```bash
uv sync --extra kokoro                          # Kokoro is the free, local voice
uv run cinemaudio run examples/scandal-in-bohemia
```

The first run downloads the Kokoro model (about 350 MB, checksum-verified) into your
cache folder. The MP3 lands in `examples/scandal-in-bohemia/build/`, next to the script,
cast and review report. Add `--voice fake` for a dry run with test tones and no download.

A run that fails (a network error, Ctrl-C) resumes where it stopped the next time you run
it, and lines that were already spoken are reused from the cache. `--fresh` starts over.

Start your own project from a text file:

```bash
uv run cinemaudio init my-story --source path/to/story.txt
uv run cinemaudio run my-story
```

Speaker attribution is rule-based by default. To have an LLM agent write the script,
install a provider extra (`--extra anthropic`, `openai` or `ollama`), set
`script = "anthropic:claude-sonnet-5-5"` in `cinemaudio.toml`, and save your key once:

```bash
uv run cinemaudio keys set anthropic   # prompts without echo; saved in your OS keychain
uv run cinemaudio keys list            # shows where each key comes from, never the key
```

Environment variables (`ANTHROPIC_API_KEY` and so on) and a `.env` file still work and win.

## Docs

- [`docs/product/one-pager.md`](docs/product/one-pager.md): the why, positioning and success measures
- [`docs/product/prd.md`](docs/product/prd.md): requirements, provider design and open questions
- [`docs/product/project-plan.md`](docs/product/project-plan.md): phases in priority order
- [`docs/archive/`](docs/archive/): the original September 2026 plan

## Development

Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest      # offline: fake voice, scripted LLM, in-memory keychain
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full checklist and a map of the code.
The script and cue sheet formats are published as JSON Schemas in
[`docs/schemas/`](docs/schemas/).

## Test corpus

Public-domain texts from Project Gutenberg in [`test-corpus/`](test-corpus/):

- `a-scandal-in-bohemia.txt`: first pipeline test (about 8.5k words)
- `the-great-gatsby.txt`: full-novel run (about 48k words)
- `the-adventures-of-sherlock-holmes.txt`: full collection (about 108k words)

## License

Code is licensed under [Apache-2.0](LICENSE). Audio assets keep their own licenses,
which cinemaudio records with each asset.

## Rights

Only adapt text you have the right to use. Demos in this repo use public-domain works.
