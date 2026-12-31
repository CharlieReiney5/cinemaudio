# cinemaudio: Project Plan

**Status:** Draft v0.2, December 2026 · **Owner:** Charlie Reiney
**Timeline:** none on purpose. Phases are ordered by priority. Each one has an exit check, and we move on when it passes, not on a date.

## Guiding rules

1. **Differentiators early.** Get to a short, scored, multi-voice demo fast. Breadth (more formats, inputs, providers) comes after.
2. **The boring path stays boring.** Ingest, script, render and mix should be plain, tested code. Agents only make judgment calls, through tools.
3. **Free stack first, paid adapters second.** Every phase must run with no API keys; paid providers are added behind the same interfaces.
4. **Build in public.** Each phase ends with something you can hear and a short note in the README or a changelog.

## Phases

### Phase 0: Foundations
Rename, docs, repo hygiene.
- Rename to cinemaudio, retire the commercial plan (this PR).
- Python project skeleton: package layout, `pyproject.toml`, ruff, mypy, pytest, CI workflow, `.gitignore` with `.env`.
- LangGraph skeleton: typed project state and an empty graph with one node per stage (PIPE-7).
- Shared agent loop: bounded tool calling, typed decisions, decision trace, fake-LLM test harness (AGT-1 to AGT-5).
- Script and cue-sheet schemas drafted (PIPE-2, SND-2).
- License and CONTRIBUTING picked.

**Exit check:** CI is green on an empty-but-real package; schemas reviewed.

### Phase 1: One scene, end to end (free stack)
The smallest thing that proves the pipeline.
- TXT ingest, fiction adapter on one scene of *A Scandal in Bohemia*, fixed cast with Kokoro, mix to MP3.
- Provider interfaces (PRV-1) with Kokoro and a fake adapter for tests.
- Caching by content hash (PIPE-3) and LangGraph checkpointing so a failed run resumes.
- `cinemaudio keys set/list/remove` with keychain storage (PRV-4, PRV-8, PRV-9), so paid adapters later need no new key plumbing.

**Exit check:** `cinemaudio run` turns one scene into a two-to-three-voice MP3 at -16 LUFS, offline, in a single command.

### Phase 2: Sound director (Differentiator A)
The signature feature.
- Sound director agent, its tools and the cue sheet (SND-1, SND-2).
- Curated starter library of royalty-free music beds, stingers, ambiences and SFX with license metadata (SND-6).
- Mixer: ducking, crossfades, SFX timing, loudness and peak checks (SND-4).
- One generated-SFX adapter (for example ElevenLabs sound effects) behind the SFX interface.
- Music follows real scenes in three steps, each its own node: `segment_scenes` cuts chapters into scenes, `tone` writes a music plan (a tone line, mood, energy, tempo and why the music may change), and `score` picks a bed per tone under hard timing rules. Keyword rules fill every step for free; an LLM tone agent (one cached conversation per book) is opt-in, and the starter library has 16 beds (8 moods, each at two energies).

**Exit check:** blind A/B on 3 scenes, plain vs. scored; most listeners prefer scored (M1). First demo clip in the README.

### Phase 3: Nonfiction narration (Differentiator B)
- Nonfiction adapter in the Host + Expert format (NF-1) with the faithfulness rule (NF-2).
- Coverage check (NF-3).
- Nonfiction sound design: intro, bumpers, recap beds (SND-7).
- One public-domain nonfiction test chapter added to `test-corpus/`.

**Exit check:** one full nonfiction chapter renders, the coverage check passes, and a spot-check finds no invented facts (M2). Second demo clip in the README.

### Phase 4: Bring your own keys
- Paid adapters: one script LLM, one voice provider, one music or SFX generator (PRV-3).
- Capability declarations (PRV-5), cost estimate and budget cap (PRV-6). Key entry already exists from Phase 1.
- Expressive delivery (FIC-5, FIC-6), from Charlie's Phase 2 listening notes: lines that are shouted, cried or exclaimed sound that way, and crowd lines sound like a crowd. Group speech tags ("cried several voices", "the whole crowd... joined in a general shriek") go to a crowd speaker instead of a named character, which fixes the Phase 2 demo where both "Fire!" lines went to Irene's voice. Required on ElevenLabs and any mid-tier paid voice provider. On free Kokoro it is still pursued (speed and punctuation, gain and saturation, layering several voices for a crowd), and falls back to normal delivery only for what proves not feasible.

**Exit check:** the Phase 2 scene and Phase 3 chapter render on both the free stack and a paid stack by changing config only (M3); costs print before and after (M5). The "Fire!" lines in the Briony Lodge example sound shouted on the paid stack, and the crowd's sounds like a crowd.

### Phase 5: Make it a real open-source project
- README quick start, demo reel, architecture diagram, contributor guide.
- EPUB input, chapterized M4B, stems (PIPE-1, OUT-1).
- Review checkpoints with preview renders (PIPE-6), single-line regeneration (PIPE-4).
- Flip the repo public.

**Exit check:** a new user goes from clone to first audio quickly with the free stack (M4).

### Phase 6: Depth (pick by interest)
Parked until Phases 2 and 3 are demoed. Pick any, in any order:
- Leitmotifs and recurring themes (SND-3). (The restraint dial, SND-5, landed early in Phase 2 as the sound style setting.)
- More nonfiction formats: Lecture + Student, two-host conversation (NF-1), learning aids (NF-5).
- Tables, equations and figures read aloud well (NF-4).
- PDF and DOCX ingest, more providers, a small preview web page.
- A full-book run on *The Great Gatsby*.

## Skills Charlie builds along the way

| Phase | Skills |
|---|---|
| 0 | Python packaging, CI, typed schemas, LangGraph state design |
| 1 | LangGraph nodes and checkpointing, caching, TTS integration, ffmpeg basics, secrets handling |
| 2 | LLM prompt design, audio mixing and mastering, asset licensing |
| 3 | Faithfulness evaluation, structured generation, content QA |
| 4 | Adapter patterns, secrets handling, cost modeling |
| 5 | Open-source maintenance, docs, demos |

## Decisions log

| Date | Decision | By |
|---|---|---|
| Sept 2026 | Test corpus: *A Scandal in Bohemia* first, then *The Great Gatsby* | Charlie |
| Dec 2026 | Rename to cinemaudio; open-source portfolio project, BYO keys, no hosted product or pricing | Charlie |
| Dec 2026 | Priorities: (1) music and sound effects, (2) nonfiction multi-voice narration | Charlie |
| Dec 2026 | No fixed timeline; phases ordered by priority | Charlie |
| Dec 11 2026 | Nonfiction: Host + Expert full-chapter narration first | Charlie |
| Dec 11 2026 | Music: royalty-free library first, one generated SFX provider early | Charlie |
| Dec 11 2026 | Orchestration: keep LangGraph | Charlie |
| Dec 11 2026 | Name: cinemaudio (no "-agent"); described as an agentic pipeline whose decision stages are tool-using agents | Charlie |
| Dec 17 2026 | Keys can be pasted in and saved to the OS keychain; env vars still work and win | Charlie |
| Dec 17 2026 | License: Apache-2.0; sound cues live only in the cue sheet | Charlie |
| Dec 17 2026 | Phase 1: rule-based speaker attribution by default, LLM scriptwriter agent opt-in | Charlie (approved Dec 17) |
| Dec 17 2026 | Phase 1: Kokoro is an optional extra (`uv sync --extra kokoro`), so CI and a first install stay light | Charlie (approved Dec 17) |
| Dec 17 2026 | Phase 1: the narrator has a voice of their own, separate from Watson's dialogue voice | Charlie (approved Dec 17) |
| Dec 17 2026 | Phase 2: the starter library is synthesized in code (numpy) and released CC0, so it ships with the repo and needs no downloads; real recordings can be added by manifest | Proposed in the Phase 2 PR |
| Dec 17 2026 | Phase 2: the score stage runs after render, so cues are placed against real line timings | Proposed in the Phase 2 PR |
| Dec 17 2026 | Phase 2: rule-based sound director by default, LLM sound director agent opt-in (same split as the scriptwriter) | Proposed in the Phase 2 PR |
| Dec 17 2026 | Phase 2: one style dial (off, subtle, balanced, cinematic) sets how much sound there is; a hand-edited cue sheet always wins. This is the restraint dial (SND-5) from Phase 6, built early because the sound director needs it | Proposed in the Phase 2 PR |
| Dec 20 2026 | After listening to the Phase 2 demos: a music bed plays under the dialogue for most of each scene, about 16 dB below speech rather than 25, and the same spot effect never plays twice within 90 seconds (in PR #4) | Charlie |
| Dec 20 2026 | Shouted, exclaimed and crowd lines (FIC-5, FIC-6) go in Phase 4: required for ElevenLabs and mid-tier paid voices; pursued on free Kokoro, with normal delivery only where it proves not feasible | Charlie |
| Dec 23 2026 | Music pairing in three nodes: split chapters into scenes, describe each scene's tone (and turns inside it), then match music to the tone. The music changes only at a scene break, a reveal or attack, or a confident shift; the timing rules are in code: every bed plays at least 25 s and the music changes at most once every 30 s | Charlie |
| Dec 23 2026 | Scene splitting: rules by default (markers like `* * *` and section headings always break; jumps in time or place and wide gaps break only between scenes of 1,500+ characters), LLM splitter opt-in with `providers.scenes` | Proposed in the scene-splitting PR |
| Dec 23 2026 | Eight music moods: calm, warm, playful, romantic, intrigue, tense, action, somber, each with energy 1 to 5 and a tempo | Proposed in the scene-splitting PR |
| Dec 23 2026 | The LLM tone step passes earlier chapters as context in one conversation, so each call reuses the last call's prompt at the cheaper cached rate; it restarts with a short recap when the history passes about 50k tokens | Charlie (cached conversation); restart rule proposed in the tone PR |
| Dec 23 2026 | OpenAI-compatible hosts (Kimi, DeepSeek, OpenRouter, Qwen, any `base_url`) are script LLM providers, so low-cost models work for every LLM step | Charlie asked; proposed in the tone PR |
| Dec 17 2026 | Phase 2: ElevenLabs sound effects is the first generated-SFX adapter, opt-in and key-gated; nothing in CI calls it | Proposed in the Phase 2 PR |
| Dec 29 2026 | The LLM sound director decides one scene at a time and caches each scene's decision; a scene it can't decide falls back to the rules draft for that scene, fitted to the earlier scenes. Provider errors (key, credit, outage) still stop the run, resumable for free. Fallback scenes stay cached and are listed on every run; `run --fresh` asks the model again for them (and any later scene their new cues reach); the rest are reused | Charlie asked for a smarter sound director; the cache, fallback and provider-error split are proposed in the PR |

Open questions live in [prd.md](prd.md#open-questions).
