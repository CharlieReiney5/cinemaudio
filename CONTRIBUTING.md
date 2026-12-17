# Contributing to cinemaudio

Thanks for taking a look. cinemaudio is early, so the most useful contributions right
now are bug reports, small fixes and feedback on the [product docs](docs/product/).

## Set up

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/charliereiney5/cinemaudio.git
cd cinemaudio
uv sync              # creates .venv with the package and dev tools
                     # add --extra kokoro for the local voice; install ffmpeg too
uv run cinemaudio --version
```

## Before you open a pull request

CI runs exactly these, so run them locally first:

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy                  # strict type check
uv run pytest --cov          # tests, offline, no API keys needed
```

Tests that need ffmpeg skip without it; CI sets `CINEMAUDIO_REQUIRE_FFMPEG=1` so they
fail instead.

If you change a model in `src/cinemaudio/schemas/`, regenerate the published JSON
Schemas and commit them with your change:

```bash
uv run python -m cinemaudio.schemas.export
```

## How the code is organized

| Path | What lives there |
|---|---|
| `src/cinemaudio/cli.py` | `cinemaudio init`, `run`, `credits` and `keys` |
| `src/cinemaudio/config.py` | `cinemaudio.toml`: the project, its sources, providers, cast and sound |
| `src/cinemaudio/schemas/` | The script and cue sheet formats: the contracts between stages |
| `src/cinemaudio/pipeline/` | Typed project state, stages, the LangGraph graph, checkpointed runs |
| `src/cinemaudio/ingest.py` | Plain-text ingest: Gutenberg cleanup, chapters, scene ranges |
| `src/cinemaudio/fiction/` | Fiction adapter: quote segmenter, rule attributor, scriptwriter agent |
| `src/cinemaudio/casting.py` | Fixed cast: one voice per character, checked against the provider |
| `src/cinemaudio/sound/` | The score: library and synthesized CC0 sounds, timeline, style presets, rule director, sound director agent, asset resolution, mixer, credits |
| `src/cinemaudio/render.py`, `mix.py` | Line-by-line TTS with caching; dialogue plus the scored mix, master and encode |
| `src/cinemaudio/audio.py` | PCM clips and the ffmpeg calls (loudness, limiting, MP3) |
| `src/cinemaudio/review.py` | Exit checks: verbatim text, loudness, true peak, voices, dialogue clarity, sound licenses |
| `src/cinemaudio/providers/` | Provider interfaces, registry, Kokoro, fake voice and sound, ElevenLabs sound effects, LangChain LLMs |
| `src/cinemaudio/keys.py` | API keys: env, `.env`, OS keychain, owner-only file; redaction |
| `src/cinemaudio/cache.py` | Content-hash cache with atomic writes |
| `src/cinemaudio/agents/` | The shared agent loop and decision traces |
| `src/cinemaudio/testing/` | Fakes for tests: scripted chat model, in-memory keychain |
| `examples/` | Ready-to-run projects |
| `docs/schemas/` | Generated JSON Schemas for the on-disk formats |

A few house rules, taken from the [PRD](docs/product/prd.md):

- Stage logic goes in plain functions; the graph only wires them together.
- Agents act only through their tools and their returned decision.
- Tests never call a real provider. Use the fakes in `cinemaudio.testing`.
- Never log, print or write an API key anywhere.

## Licensing

By contributing you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE). Only add audio or text you have the right to share,
and record its source and license.
