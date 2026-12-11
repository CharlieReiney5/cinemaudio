# cinemaudio

Turn text into **cinematic audio**: an open-source LangGraph pipeline, with LLM steps for the creative
calls, that adapts books and nonfiction into multi-voice productions with a musical score and sound effects.

- **Fiction:** narration and casted dialogue, scored and sound-designed scene by scene.
- **Nonfiction and textbooks:** a faithful multi-voice narration (for example host + expert)
  that keeps the source's content and structure, paced with music.
- **Bring your own providers:** swap the script LLM, voice, music and sound-effects providers
  in config and use your own API keys. A free local stack runs with no keys.

> Status: planning. No code yet. See the product docs below.

## Docs

- [`docs/product/one-pager.md`](docs/product/one-pager.md): the why, positioning and success measures
- [`docs/product/prd.md`](docs/product/prd.md): requirements, provider design and open questions
- [`docs/product/project-plan.md`](docs/product/project-plan.md): phases in priority order
- [`docs/archive/`](docs/archive/): the original September 2026 plan

## Test corpus

Public-domain texts from Project Gutenberg in [`test-corpus/`](test-corpus/):

- `a-scandal-in-bohemia.txt`: first pipeline test (about 8.5k words)
- `the-great-gatsby.txt`: full-novel run (about 48k words)
- `the-adventures-of-sherlock-holmes.txt`: full collection (about 108k words)

## Rights

Only adapt text you have the right to use. Demos in this repo use public-domain works.
