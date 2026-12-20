# cinemaudio: Product Requirements

**Status:** Draft v0.2, December 2026 · **Owner:** Charlie Reiney
**Companion docs:** [one-pager.md](one-pager.md) (why and what), [project-plan.md](project-plan.md) (phases).
**Approach:** follows the `writing-prds` principles from [lenny-skills](https://github.com/refoundai/lenny-skills): lead with the problem, define success before features, state non-goals, keep it short, prefer working prototypes over long specs, and leave room for engineering judgment.

---

## 1. Problem statement

People who want to *listen* to a book or a textbook get either a flat single-voice read, a closed casted audiobook product, or a podcast-style summary that drops most of the content. There is no open, extensible pipeline that (a) treats music and sound design as part of the storytelling and (b) turns dense nonfiction into an engaging multi-voice listen **without losing the source**.

## 2. Positioning

- **Not** a better ElevenLabs multicast. That product already does casted audiobooks well. We may even use ElevenLabs as one voice provider.
- **Is** an open-source reference pipeline for *cinematic* audio adaptations, with two signature features:
  1. **Score and sound design** that follow the story beat by beat.
  2. **Nonfiction to multi-voice narration** that stays faithful to the source.
- **Is** a portfolio and learning project. Code clarity, tests and a great demo matter more than feature count.

## 3. Users and core jobs

| User | Job to be done |
|---|---|
| Developer or reviewer browsing GitHub | "Show me this person can design and ship an agentic system that produces something impressive." |
| Hobbyist adapter | "Turn this public-domain story into something that sounds like a radio drama." |
| Learner | "Let me listen to this textbook chapter in a way that keeps my attention and doesn't skip the content." |

## 4. Success metrics

Same as the one-pager, restated as acceptance checks:

- **M1 Score lift:** blind A/B of plain vs. scored render on 3 scenes; most listeners prefer scored.
- **M2 Faithfulness:** nonfiction coverage check passes (all headings, defined terms and figures-in-text referenced), plus a manual spot-check of one chapter.
- **M3 Swappability:** one project renders on two provider stacks by changing config only; no code edits.
- **M4 Onboarding:** a new user runs the free stack from the README and hears output quickly (target under 15 minutes on a laptop).
- **M5 Cost visibility:** every paid run prints an estimate before rendering and an actual cost after.

## 5. Requirements

Priorities: **P0** = needed for the first public demo, **P1** = needed for a solid v1, **P2** = nice to have.

### 5.1 Pipeline and script contract

| ID | Requirement | Priority |
|---|---|---|
| PIPE-1 | Ingest TXT and EPUB; PDF and DOCX next. Output clean structured text (chapters, headings, paragraphs). | P0 (TXT, EPUB) / P1 (PDF, DOCX) |
| PIPE-2 | A typed, versioned **script format** (JSON with a schema) is the only input to casting, sound design and rendering. Each line has an id, speaker, text, and optional cues. | P0 |
| PIPE-3 | Stages are idempotent and cached by content hash, so a rerun only redoes what changed. | P0 |
| PIPE-4 | Any single line, cue or scene can be regenerated without re-rendering the rest. | P1 |
| PIPE-5 | CLI: `cinemaudio init`, `adapt`, `cast`, `score`, `render`, `mix`, `review`, and `run` for all of them. | P0 |
| PIPE-6 | Human checkpoints: after script, after casting, after scoring, with short preview renders. | P1 |
| PIPE-7 | **Orchestration in LangGraph.** Each stage (ingest, adapt, cast, score, render, mix, review) is a graph node that reads and writes a typed project state. Use LangGraph's checkpointer to resume failed runs and its interrupts for the human checkpoints in PIPE-6. Fiction and nonfiction are two branches of the same graph, chosen by the project's mode. | P0 |
| PIPE-8 | Node logic stays in plain, unit-tested functions; the graph only wires them together, so stages can be tested without running the whole graph. | P0 |

### 5.2 Agents

cinemaudio is an agentic pipeline: the graph is fixed, but each decision-making stage is an **agent**. It receives the state for its scope, reasons about what to do, chooses among a small set of tools, and returns a structured decision. Tools are narrow on purpose, which keeps agents predictable, testable and cheap.

| Agent | Scope | Tools it chooses between | Structured decision it returns |
|---|---|---|---|
| **Scriptwriter** (fiction) | One chapter | `lookup_character(name)`, `add_character(profile)`, `flag_attribution(line_id, candidates, confidence)`, `mark_scene_break(line_id, mood)` | Script lines with speaker, confidence and mood tags; character bible updates |
| **Adapter** (nonfiction) | One chapter | `get_section(id)`, `list_key_terms(section)`, `describe_figure(ref)`, `check_coverage(script)` | Host + Expert script lines with source references for every line |
| **Casting director** | Whole project | `list_voices(filters)`, `preview_voice(voice_id, line)`, `assign_voice(character, voice_id, reason)` | Character-to-voice map with a reason per pick |
| **Sound director** | One scene | `search_library(type, mood, keywords)`, `get_scene_timing()`, `place_cue(type, line_id, sound or prompt, at_text, ...)`, `remove_cue(cue_id)`, `list_cues()`; `declare_motif(name, track)` comes with SND-3 | Cue sheet for the scene: each cue with type, anchor, intensity and a library or generate request; sources and licenses are attached when assets resolve |
| **Editor (QA)** | One chapter | `align_to_source(script)`, `check_voice_consistency()`, `measure_loudness(file)`, `request_regeneration(target, reason)` | Pass or fail per check, with line references and any regeneration requests |

| ID | Requirement | Priority |
|---|---|---|
| AGT-1 | Each agent is a LangGraph node running a **bounded tool-calling loop** (a step limit per run) and must end by returning its decision object. | P0 |
| AGT-2 | Decisions are typed (Pydantic models) and validated; an invalid decision is sent back to the agent once with the validation error, then fails the node clearly. | P0 |
| AGT-3 | Tools are plain, deterministic Python functions with typed inputs and outputs. Agents change state **only** through tools or their returned decision, never by writing files directly. | P0 |
| AGT-4 | Each agent writes a **decision trace** (tool calls, arguments, results and a short reason) to the project folder, so a human can see why a cue or voice was picked. | P1 |
| AGT-5 | Agents run against a fake LLM in tests that replays scripted tool calls, so the loop, tools and validation are tested offline. | P0 |

### 5.3 Differentiator A: music and sound effects (highest priority)

| ID | Requirement | Priority |
|---|---|---|
| SND-1 | A **sound director** agent (see 5.2) reads the script and places cues on it: music beds per scene, transition stingers, ambience (rain, crowd, room tone) and spot SFX (door, footsteps, gunshot) tied to specific lines. | P0 |
| SND-2 | Cue sheet format: each cue has type, anchor (line id and offset), duration or "until scene end", intensity, mood tags and a prompt or library query. It lives next to the script and is human-editable. | P0 |
| SND-3 | **Musical consistency:** recurring themes (a motif per character, place or idea) are declared once and reused, the way a film score reuses leitmotifs. | P1 |
| SND-4 | **Mixing rules in code:** dialogue always wins. Music ducks under speech (target about -16 dB below dialogue, and at least 15 dB; Charlie's Phase 2 listening found -25 dB too quiet to hear), crossfades at scene breaks, SFX timed to the word, final loudness -16 LUFS integrated, true peak below -1 dBTP. | P0 |
| SND-5 | **Restraint dial:** a project setting from `subtle` (audiobook with light underscore) to `cinematic` (radio-drama density). | P1 |
| SND-6 | Every asset keeps its source and license metadata; `cinemaudio credits` prints an attribution file. | P0 |
| SND-7 | Nonfiction sound design: intro and outro music, section bumpers, gentle beds under recaps, no busy SFX under dense explanation. | P1 |

### 5.4 Differentiator B: nonfiction to multi-voice narration

| ID | Requirement | Priority |
|---|---|---|
| NF-1 | Formats, chosen per project: **Host + Expert** (host frames and asks, expert explains), **Lecture + Student** (narrator teaches, a student voice asks the questions a reader would), **Two-host conversation** (podcast style). | P0 (Host + Expert) / P1 (others) |
| NF-2 | **Faithfulness rule:** the adaptation covers every section in order, keeps definitions, key terms, numbers and examples, and does not add facts that are not in the source. Paraphrase for listening is allowed, invention is not. | P0 |
| NF-3 | Automated **coverage check:** headings, bold or defined terms, and numbers from the source must appear in the script; misses are reported with line references. | P0 |
| NF-4 | Handles things that don't read aloud: tables, equations, code, figures become spoken descriptions or are flagged "see the book". | P1 |
| NF-5 | Learning aids, optional: chapter recap, three recall questions at the end, a "key terms" segment. | P2 |
| NF-6 | Length control: "faithful" (about source length) vs. "condensed" (marked clearly as a summary). | P2 |

### 5.5 Fiction adaptation

| ID | Requirement | Priority |
|---|---|---|
| FIC-1 | Narration vs. dialogue split with speaker attribution, using a rolling character bible across chapters. | P0 |
| FIC-2 | Verbatim mode (every word of the source, in order) with a mechanical alignment check. | P0 |
| FIC-3 | Low-confidence attributions are flagged for review rather than guessed silently. | P1 |
| FIC-4 | Fixed character-to-voice map per project; the same voice everywhere. | P0 |
| FIC-5 | **Expressive delivery:** each line carries a delivery (normal, raised, shouted) from its speech tag and punctuation ("shouted", "cried", "a shriek of", a one-word "Fire!"). Voice adapters render it with what the provider offers: emotion or style controls on ElevenLabs and mid-tier paid voices (required there), and speed, punctuation, gain and light saturation on Kokoro, falling back to normal delivery only where that proves not feasible. | P1 |
| FIC-6 | **Group speakers:** quotes tagged to a group ("cried several voices", "the crowd joined in") go to a built-in crowd speaker, rendered by layering several voices with small offsets; unnamed single speakers ("said a woman") get a minor voice, never a main character's. | P1 |

### 5.6 Providers and bring-your-own-key

| ID | Requirement | Priority |
|---|---|---|
| PRV-1 | Four provider types, each behind a small interface: **ScriptLLM**, **Voice (TTS)**, **Music**, **SFX**. Adapters live in their own modules and register by name. | P0 |
| PRV-2 | Free local default stack: a local or free LLM option, Kokoro for voices, and a curated royalty-free music and SFX library. Runs with no keys. | P0 |
| PRV-3 | First paid adapters (candidates, confirm during build): Anthropic or OpenAI for scripts; ElevenLabs or OpenAI for voices; ElevenLabs (sound effects and music), Stable Audio or similar for generated SFX and music. | P1 |
| PRV-4 | **Key entry, low barrier first.** Users can paste a key: `cinemaudio keys set elevenlabs` prompts with hidden input now, and any later setup screen does the same. Pasted keys are saved in the operating system's keychain (Python `keyring`: macOS Keychain, Windows Credential Manager, Linux Secret Service). Where no keychain exists, fall back to a user config file outside the repo (for example `~/.config/cinemaudio/credentials.toml`) created with owner-only permissions (600), with a warning. | P0 |
| PRV-8 | **Lookup order:** environment variable (for example `ELEVENLABS_API_KEY`, also loaded from a local `.env`), then keychain, then the fallback file. Env vars win so CI and power users keep full control. `cinemaudio keys list` shows which providers have a key and where it came from, never the key itself; `keys remove` deletes one. | P0 |
| PRV-9 | **Key hygiene:** keys are never written to project files, logs, caches, checkpoints, cost reports or error messages; provider errors are scrubbed before display. `.env` and the credentials file are in `.gitignore`. A test checks that a fake key never appears in any output file. | P0 |
| PRV-5 | Each adapter declares its capabilities (voices, languages, max duration, emotion control, cost per unit) so the agents and the cost estimator can plan around them. | P1 |
| PRV-6 | Cost estimate before any paid render, actual cost after; optional hard budget cap per run. | P1 |
| PRV-7 | Mixed stacks are allowed (for example local voices with generated music). | P0 |

Example project config (illustrative, not final):

```toml
[project]
title = "A Scandal in Bohemia"
mode = "fiction"          # or "nonfiction"
sound = "cinematic"       # subtle | balanced | cinematic

[providers]
script = "anthropic"      # reads ANTHROPIC_API_KEY
voice  = "kokoro"         # local, no key
music  = "library"        # curated royalty-free set
sfx    = "elevenlabs"     # reads ELEVENLABS_API_KEY

[budget]
max_usd = 5.00
```

### 5.7 Output and review

| ID | Requirement | Priority |
|---|---|---|
| OUT-1 | MP3 and chapterized M4B output; WAV stems on request (dialogue, music, SFX) for anyone who wants to remix. | P0 (MP3) / P1 (M4B, stems) |
| OUT-2 | Automated checks report: faithfulness or verbatim alignment, voice consistency, loudness, clipping, silence gaps. | P0 |
| OUT-3 | A short demo reel built from public-domain sources, linked from the README. | P0 |

## 6. Non-functional requirements

- **Code quality:** Python 3.12+, LangGraph for orchestration, type hints throughout, `ruff` and `mypy` clean, `pytest` with provider fakes so tests run offline and free. CI on every PR.
- **Readability:** small modules, one responsibility each; the script and cue-sheet schemas are the documented contracts between modules.
- **Portability:** macOS and Linux; `ffmpeg` is the only system dependency for audio.
- **Security:** BYO keys handled as in PRV-4, PRV-8 and PRV-9; no telemetry. This design is for a tool people run on their own computer. A hosted version would need a different approach (server-side encrypted storage per user, or keys that never leave the browser) and is out of scope.
- **Licensing:** Apache-2.0 for the code. Generated or library audio keeps its own terms; the tool records them (SND-6).
- **Rights:** the README states users are responsible for having the rights to their source text; demos use public-domain works only.

## 7. Non-goals

- Whole-book casted audiobooks that compete with ElevenLabs multicast on voice quality.
- Hosted service, user accounts, payments, pricing (the September pass-through plan is retired and archived).
- Voice cloning of real people.
- Real-time or streaming generation.
- A GUI before the CLI pipeline is solid (a small preview web page is a P2 idea).

## 8. Risks

| Risk | Mitigation |
|---|---|
| Nonfiction podcasts are already a commodity (NotebookLM, GenFM) | Lead with faithfulness and structure plus sound design, which they don't do; say so plainly in the README. |
| Sound design sounds cheesy | Restraint dial, conservative defaults, listening tests (M1) before adding more cue types. |
| Generated music licensing and quality vary by provider | Library default; generated music is opt-in; license metadata on every asset. |
| SFX timing drifts from speech | Use TTS word or line timestamps where the provider gives them; fall back to line-level anchors. |
| Provider APIs change or get pricey | Thin adapters, capability declarations, provider fakes in tests. |
| Scope creep | Priorities above; P2 items stay parked until both differentiators are demoed. |

## Decisions

Made by Charlie on December 11, 2026:

1. **Nonfiction lead format:** Host + Expert narration covering the whole chapter first; two-host conversation later.
2. **Music:** curated royalty-free library first, plus one generated sound-effects provider early; generated music later.
3. **Orchestration:** LangGraph (PIPE-7), for its checkpointing and human-in-the-loop support and for resume value.

Made by Charlie on December 17, 2026:

4. **Code license:** Apache-2.0.
5. **Cues:** sound cues live only in the cue sheet, separate from the script.
6. **API keys:** pasted in with `cinemaudio keys set` and stored in the OS keychain; env vars still work and take precedence (PRV-4, PRV-8). Built in Phase 1.
7. **Speaker attribution:** rule-based by default; the LLM scriptwriter agent is opt-in.
8. **Kokoro:** an optional extra, so CI and a first install stay light.
9. **Narrator voice:** the narrator has a voice of their own, separate from Watson's dialogue voice.

## Open questions

The rest can follow the recommendation unless Charlie says otherwise.

1. Public now or at the first demo? Recommended: flip the repo public once the README, license and first demo are in.
2. Which public-domain nonfiction text for testing? Candidates: a chapter of Darwin's *On the Origin of Species*, Faraday's *The Chemical History of a Candle*, or an OpenStax textbook chapter (CC BY, so attribution is needed).
3. Default script LLM for the paid stack: Anthropic, OpenAI or both from day one?
4. Do we keep Kokoro as the default local voice, or compare it to newer open models before committing?
5. Which generated sound-effects provider goes first? Built in Phase 2: ElevenLabs sound effects (`POST /v1/sound-generation`), opt-in and key-gated. Confirm with Charlie before any paid run.
