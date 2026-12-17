# Contributing to cinemaudio

Thanks for taking a look. cinemaudio is early, so the most useful contributions right
now are bug reports, small fixes and feedback on the [product docs](docs/product/).

## Set up

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/charliereiney5/cinemaudio.git
cd cinemaudio
uv sync              # creates .venv with the package and dev tools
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

If you change a model in `src/cinemaudio/schemas/`, regenerate the published JSON
Schemas and commit them with your change:

```bash
uv run python -m cinemaudio.schemas.export
```

## How the code is organized

| Path | What lives there |
|---|---|
| `src/cinemaudio/schemas/` | The script and cue sheet formats: the contracts between stages |
| `src/cinemaudio/pipeline/` | Typed project state, stage functions and the LangGraph graph |
| `src/cinemaudio/agents/` | The shared agent loop and decision traces |
| `src/cinemaudio/testing/` | Fakes for tests, such as a scripted chat model |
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
