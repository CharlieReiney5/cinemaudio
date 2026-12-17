# cinemaudio

Turn text into **cinematic audio**: an open-source agentic pipeline, built on LangGraph, that adapts books and
nonfiction into multi-voice productions with a musical score and sound effects.

- **Fiction:** narration and casted dialogue, scored and sound-designed scene by scene.
- **Nonfiction and textbooks:** a faithful multi-voice narration (for example host + expert)
  that keeps the source's content and structure, paced with music.
- **Bring your own providers:** swap the script LLM, voice, music and sound-effects providers
  in config and use your own API keys. A free local stack runs with no keys.

> Status: Phase 0, foundations. The package, schemas, empty pipeline graph and agent
> loop are in place; nothing produces audio yet. See the [project plan](docs/product/project-plan.md).

## Docs

- [`docs/product/one-pager.md`](docs/product/one-pager.md): the why, positioning and success measures
- [`docs/product/prd.md`](docs/product/prd.md): requirements, provider design and open questions
- [`docs/product/project-plan.md`](docs/product/project-plan.md): phases in priority order
- [`docs/archive/`](docs/archive/): the original September 2026 plan

## Development

Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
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
