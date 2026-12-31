# cinemaudio

Turn text into **cinematic audio**: an open-source agentic pipeline, built on LangGraph, that adapts books and
nonfiction into multi-voice productions with a musical score and sound effects.

- **Fiction:** narration and casted dialogue, scored and sound-designed scene by scene.
- **Nonfiction and textbooks:** a faithful multi-voice narration (for example host + expert)
  that keeps the source's content and structure, paced with music.
- **Bring your own providers:** swap the script LLM, voice, music and sound-effects providers
  in config and use your own API keys. A free local stack runs with no keys.

> Status: Phase 2, scored scenes. `cinemaudio run` turns a scene of
> *A Scandal in Bohemia* into a three-voice MP3 with music beds, ambience, stingers and
> spot effects, mixed under the dialogue at -16 LUFS, on the free local stack.
> Nonfiction narration comes next (Phase 3). See the [project plan](docs/product/project-plan.md).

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

### Sound

Each chapter is first cut into scenes (at `* * *` markers, section headings, and jumps in
time or place), and each scene gets a music plan, matched against 16 beds (8 moods, each
at a quieter and a livelier energy) (`build/music-plan.json`): its tone, mood
and energy, and where the tone turns. A sound director then places cues on the script
after the lines are spoken, so effects land on the words they belong to: a music bed that
follows the plan, ambience for the setting, stingers at turns, and spot effects ("a sharp
knock", "the clang of the bell"). The music changes only at a scene break or a real turn,
and never more than once every 30 seconds.
The mixer ducks everything under speech and the review report checks that dialogue stays
clear. Every cue is written to `build/cues.json`, which you can edit by hand.

```bash
uv run cinemaudio run examples/the-king-arrives               # spot effects
uv run cinemaudio run examples/briony-lodge                   # a street fight, cinematic
uv run cinemaudio run examples/scandal-in-bohemia --sound off # plain narration to compare
uv run cinemaudio credits examples/scandal-in-bohemia         # sources and licenses
```

`[sound] style` in `cinemaudio.toml` sets how much sound there is: `off`, `subtle`,
`balanced` or `cinematic`. Changing it remixes without speaking any line again. To use
your own edited cue sheet, set `[sound] cues = "my-cues.json"`; it always wins over the
director.

The built-in library is synthesized in code and released as CC0, so it needs no download.
Add your own recordings with a `library.toml` manifest listed under `[sound] libraries`.
Two opt-in upgrades use the same interfaces: an LLM sound director agent
(`director = "anthropic:claude-sonnet-5-5"` under `[providers]`) and generated sound
effects from ElevenLabs (`sfx = "elevenlabs"`, with `cinemaudio keys set elevenlabs`).
Both need your own key, and nothing calls them unless you configure it. Generated sounds are
saved and reused, and a run stops before it would generate more than `[sound] max_new_generated`
(10 by default).

The sound director agent decides one scene at a time and saves each scene's decision, so a
run that stops partway (or a rerun after one line is re-recorded) only pays for the scenes
it hasn't decided yet. A scene the model can't decide gets the rules director's cues for that
scene instead, fitted to the music and effects around it, and every run says which scenes
did. Those scenes stay as they are until you run with `--fresh`, which asks the model again
for them. Their new cues can change what the next scenes see, so a few of those may be asked
again too; every other scene is reused.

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

Low-cost hosts that speak the OpenAI chat API work through the `openai` extra. Name the
host and a model, like `kimi:kimi-k3.1-pro`, `deepseek:deepseek-chat` or
`openrouter:qwen/qwen3-max`, and save its key with `cinemaudio keys set kimi` (and so on).
The named hosts only ever send their key to their own servers, so a project file you
cloned can't redirect it. Qwen on Alibaba Model Studio needs your workspace's address (a
DashScope or `<region>.maas.aliyuncs.com` host), and any other server goes through `openai_compatible`, which has a key
of its own and takes any `https://` address (or `http://localhost`):

```toml
[providers]
tone = "qwen:qwen-plus"

[settings.qwen]
base_url = "https://<your-workspace>.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
```

Every LLM step is opt-in and has a free rules version: `script` (who speaks), `scenes`
(where scenes start), `tone` (what each scene's music should feel like) and `director`
(the cues). The tone step reads the book one chapter at a time in one conversation, so
earlier chapters are context and each call reuses the last one's prompt at the host's
cheaper cached rate. A `synopsis` under `[project]` gives it the book's outline.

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
