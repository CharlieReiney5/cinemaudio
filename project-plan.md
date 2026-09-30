# Project Plan: Agentic Audiobook Studio

**Status:** Early draft — v0.2 (September 2026) — POC is now CLI-first (see §6, §7)
**Author:** Charlie Reiney
**One-liner:** Upload a PDF or document, get back a finished audiobook — with an optional full-cast, scored production for novels and character-driven stories.

---

## 1. Vision

Most "PDF to audiobook" tools produce a single flat robot voice reading straight through. This project aims higher: an **agentic pipeline** that treats audiobook creation like a real production.

The star feature is the **casted production mode** for novels and character-driven narratives — inspired by GraphicAudio's dramatized adaptations (e.g., their *Red Rising* productions):

- The text is broken into a **script-like format** (narration vs. dialogue, attributed per character).
- A **casting director agent** assigns each character and the narrator a suitable voice — matched on accent, tone, disposition, and other characteristics.
- A **creative director agent** chooses a **subtle musical score and sound effects** to accompany scenes.
- An **editor agent** reviews the script and the rendered audio to verify fidelity to the source material and consistency of voices and musical themes.

The same engine should also handle **nonfiction** — textbooks, poetry, historical accounts, scientific publications — where multiple AI voices can read different sections (chapters, sidebars, case studies) to make denser material more engaging.

### Design principles

1. **Cost is a first-class constraint.** Every architectural choice is evaluated on dollars-per-book, not just quality.
2. **Start with the boring path.** The MVP must reliably turn a document into a listenable single-voice audiobook before any casted-production magic.
3. **Agents do judgment; code does plumbing.** Use LLM agents for creative/editorial decisions (casting, scoring, QA) and deterministic code for everything else (parsing, chunking, mixing, file I/O).
4. **Legal safety is a feature, not a footnote.** Users must affirmatively disclose they have the rights to the text they upload (see §9).

---

## 2. MVP Scope

### In scope (v0.1)

- Upload PDF or DOCX (later: EPUB, TXT, pasted text).
- Mandatory rights disclosure checkbox before processing (§9).
- **Standard mode:** clean single-narrator audiobook, chapter-aware, with natural pauses.
- **Casted mode (limited):** narrator + up to ~4 distinct character voices for dialogue; one continuous subtle music bed with fade in/out; minimal SFX.
- Chapter/section navigation in the output (MP3 chapters or M4B).
- Downloadable audio file (MP3/M4B).

### Out of scope (for now)

- Full GraphicAudio-style ensemble casts (dozens of voices, cinematic mixing).
- AI-generated music (licensing is murky — see §6.5).
- Voice cloning of real people.
- Mobile apps, streaming, marketplace, or social features.
- Real-time / streaming generation (batch only).

---

## 3. User Flow

> **POC note (CLI-first):** the flow below describes the eventual web product. In the local CLI POC, the same steps map to commands and prompts: "upload" = pass a file path, the disclosure is a one-time logged confirmation on first run, the estimate is `audiobook estimate <file>`, the payment gate is a "proceed? [y/N]" prompt (you pay provider bills directly), and review means listening to sample files and approving casting in the terminal. See §6 and §7.

1. **Upload** — user drops a PDF/DOCX (or pastes text).
2. **Disclosure** — user checks a box affirming they hold the rights / are not infringing copyright. Processing is blocked until checked (§9).
3. **Describe** — user picks a mode: *Standard narration* or *Casted production*, and a voice tier (standard / premium). Optional: genre hint, narrator voice preference.
4. **Free estimate** — ingest + script generation run (cheap); the user sees a line-item cost estimate for the full production. Free, no payment required.
5. **Payment gate** — the user pays the estimated cost (pass-through pricing, §6) before any substantial step. No TTS synthesis or full render happens until payment clears.
6. **Production** — the agent pipeline runs (progress shown per stage: cast → score → synthesize → mix → review).
7. **Review** — user previews sample clips (e.g., one chapter, one dialogue scene) and can approve, tweak casting, or regenerate within reason.
8. **Render & download** — full audiobook renders; user downloads MP3/M4B.

---

## 4. Agent Architecture

A staged pipeline. Each stage is owned by either deterministic code or an LLM agent. The user already has agent-building experience, so the recommended approach is a **simple orchestrated pipeline** (LangGraph, CrewAI, or a hand-rolled state machine) rather than fully autonomous agents — productions are long-running and need checkpoints, retries, and human approval gates.

| # | Stage | Owner | Input → Output |
|---|-------|-------|----------------|
| 1 | **Ingest & clean** | Code | PDF/DOCX → clean, structured text (chapters, headings, paragraphs) |
| 2 | **Analyze & script** | Scriptwriter agent (LLM) | Clean text → script: labeled narration / dialogue lines with speaker attribution, scene breaks, emotion/mood tags |
| 3 | **Cast** | Casting director agent (LLM) | Character list + descriptions → voice assignment per character/narrator (voice ID + accent/tone/disposition notes) |
| 4 | **Score** | Creative director agent (LLM) | Scene/mood tags → music track selections + SFX cues + mix notes (volumes, ducking) |
| 5 | **Synthesize** | Code | Script + voice map → per-line audio clips (TTS API or local model) |
| 6 | **Mix & master** | Code | Clips + music + SFX → single mastered audiobook file (loudness-normalized, chapter markers) |
| 7 | **Review (QA)** | Editor agent (LLM + code) | Script + audio samples → fidelity/consistency report; triggers targeted regeneration |

### Agent role cards (draft prompts live in code, summarized here)

- **Scriptwriter:** "Convert this chapter into a production script. Preserve every word of dialogue and narration — do not paraphrase. Tag each line as NARRATION or DIALOGUE:<character>. Infer speakers from context; mark uncertain attributions as DIALOGUE:UNKNOWN. Insert [SCENE BREAK] and [MOOD: ...] tags where the tone shifts."
- **Casting director:** "Given these character descriptions and the narrator's role, assign a voice to each from the available voice catalog. Justify each pick with accent, tone, and disposition fit. Keep the narrator distinct from all characters. Reuse the same voice ID for a character everywhere."
- **Creative director:** "Given these scene mood tags, pick one subtle underscore track per act from the licensed library and note SFX cues (e.g., door, rain, crowd). Music must sit at least ~20 dB under dialogue. Nothing bombastic — GraphicAudio restraint, not trailer music."
- **Editor (QA):** "Compare this script against the source chapter: flag any dropped, added, or reordered content. Check that each character's voice ID is used consistently. Flag mood tags that contradict the text. Output PASS/FAIL per check with line references."

### Key architectural decisions

- **Script is the contract.** Everything downstream (TTS, mixing, QA) consumes the script, never the raw text. This makes regeneration surgical: fix one line, re-render one clip.
- **Deterministic voice mapping.** The casting agent outputs a `character → voice_id` map stored per project. Consistency comes from the map, not from asking the LLM to "remember."
- **Human approval gate** after casting + score selection (the review step in §3), before the expensive full render.
- **Idempotent stages** with cached artifacts, so a failed render resumes instead of restarting (critical for cost control on long books).

---

## 5. Technical Research (cost-first)

Assumptions used throughout: a typical novel is ~100k words ≈ **~550–600k characters** ≈ **10–11 hours** of finished audio (~900 characters per spoken minute). All prices below were checked September 2026 and will drift — re-verify before committing.

### 5.1 Document ingestion (PDF/DOCX → clean text) — ~$0

This is a solved, free problem. Do not pay for it.

- **PyMuPDF (fitz):** fast, reliable text extraction; good for clean PDFs.
- **Docling** (IBM, open source): best-in-class for messy PDFs — handles tables, reading order, and layout; also reads DOCX. Heavier to run, but excellent.
- **pdfplumber:** good fallback for table-heavy documents (textbooks).
- **python-docx:** for DOCX.

**Recommendation:** Docling as primary, PyMuPDF as fast-path fallback. Strip headers/footers/page numbers/TOC with heuristics + one LLM cleanup pass on the table of contents. **Cost: $0** (compute only).

### 5.2 Script generation (dialogue attribution, scene/mood tagging) — ~$1–5 per novel

An LLM reads each chapter and emits the labeled script (§4). Dialogue attribution is the hard part — quote attribution errors are the #1 quality risk in casted mode.

- Use a **cheap, capable model** for this: GPT-4o-mini-class, Haiku-class, or a local open model. A 100k-word novel is ~130k input tokens; at ~$0.15/1M input tokens that's **under $1** in LLM cost per pass.
- Process **chapter by chapter** with a rolling character bible (names, descriptions, relationships) to keep attribution consistent across chapters.
- Keep a **verbatim constraint** in the prompt: the script must contain every word of the source, in order. The editor agent (§5.7) verifies this mechanically (sequence alignment), not just by LLM vibes.

**Risk note:** attribution accuracy degrades on experimental prose (unquoted dialogue, multi-speaker paragraphs). MVP should surface low-confidence attributions in the review UI rather than guessing silently.

### 5.3 Text-to-speech — the big cost lever

This is where the budget lives or dies. 2026 pricing landscape (per **1M characters**):

| Provider | Price / 1M chars | Quality tier | Notes |
|---|---|---|---|
| **Kokoro 82M** (self-hosted, Apache 2.0) | **~$0** (compute) | Very good | 82M params, runs on CPU (~4 GB RAM) or <2 GB VRAM; 54 preset voices, 8–9 languages; **no voice cloning, no emotion control**. OpenAI-compatible API via Docker. The cost king for narration. |
| SpeechifyAI (Simba 3.2) | $6–10 | Top-ranked | Cheapest high-quality API option found. |
| OpenAI tts-1 / tts-1-hd | $15 / $30 | Good | 13 built-in voices; single-vendor simplicity if you already use OpenAI. |
| Deepgram Aura-1 / Aura-2 | $15 / $30 | Good | Low latency; overkill for batch audiobooks. |
| Google Cloud Neural2 / Chirp 3 HD | $16 / $30 | Good | $4/1M for basic WaveNet (fine for drafts, weak for expressive reads). |
| Azure Neural / Neural HD | $16 / $22 | Good | Commitment tiers can push effective rate to ~$7.50/1M. |
| Cartesia Sonic | ~$30–37 | Very good | Streaming-first; premium price. |
| ElevenLabs | **~$100–300 effective** | Best-in-class | Credit-based billing (hard to forecast); 4,000+ voices, voice cloning, best emotional range. The quality king — at 5–25× the price of alternatives. |

**Cost per 100k-word novel (~600k chars):** Kokoro ≈ $0 · OpenAI tts-1 ≈ **$9** · Google Neural2 ≈ **$9.60** · ElevenLabs ≈ **$60+**.

**Recommendation for the MVP — a two-tier strategy:**

1. **Default tier: self-hosted Kokoro.** $0 marginal cost per book, 54 voices (enough for narrator + a few distinct characters), surprisingly natural. Its limits (no cloning, limited emotion control, English-centric) are acceptable for v0.1. For the local CLI POC, run it directly as a Python library (`pip install kokoro`, plus `espeak-ng` and `ffmpeg` from Homebrew; ~300 MB model download on first run) behind a small TTS interface so the provider is swappable later. When/if this becomes a hosted web service, run it as a Docker sidecar with its OpenAI-compatible endpoint instead.
2. **Premium tier (optional, user-pays): ElevenLabs** for casted productions where voice quality *is* the product. Pass the cost through or gate it behind a higher plan.

This gives you a near-zero marginal cost baseline and a quality upsell path. Avoid building your own voice models — that's a research project, not an MVP.

**Voice consistency mechanics:** assign one fixed voice ID per character for the whole book (the casting map, §4). Generate dialogue line-by-line with identical voice settings. For long books, re-verify voice identity on chapter boundaries with a speaker-similarity check (or just trust the fixed ID — simpler, and fine for MVP).

### 5.4 Casting (character → voice matching)

The casting director agent doesn't need to *generate* voices — it **selects from a catalog** and writes a character bible:

```json
{
  "narrator": {"voice_id": "af_heart", "notes": "warm, steady, neutral American"},
  "characters": {
    "Darrow": {"voice_id": "bm_george", "accent": "faint Irish lilt", "tone": "gravelly, intense", "disposition": "restrained fury"},
    "Mustang": {"voice_id": "af_sarah", "accent": "neutral American", "tone": "bright, sharp", "disposition": "confident, teasing"}
  }
}
```

- With Kokoro: only ~28 of the 54 voices are English (20 American, 8 British); the rest are other languages. The agent picks from a **voice catalog file** (`voices.json`) that we write once: voice ID, accent, gender, grade, and a short human-written tone description. Voice IDs alone only encode accent and gender, so without descriptions the agent can't tell voices apart. Cap speaking characters at ~6–8 for MVP (minor characters share a "townsfolk" voice or fall back to narrator).
- **Catalog validation (code):** reject any `voice_id` not in the catalog, and reject two characters mapped to the same voice.
- **Starting shortlist (12 voices, Sept 2026).** Grades are from the official [VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) and estimate training-data quality/quantity; higher-grade voices sound more reliable on long passages. Tone descriptions still need to be written by listening (demo: [Kokoro-TTS Space](https://huggingface.co/spaces/hexgrad/Kokoro-TTS)).

  | Voice | Grade | Type |
  |---|---|---|
  | `af_heart` | A | American F |
  | `af_bella` | A- | American F |
  | `af_nicole` | B- | American F |
  | `af_sarah` | C+ | American F |
  | `af_kore` | C+ | American F |
  | `bf_emma` | B- | British F |
  | `bf_isabella` | C | British F |
  | `am_michael` | C+ | American M |
  | `am_fenrir` | C+ | American M |
  | `am_puck` | C+ | American M |
  | `bm_george` | C | British M |
  | `bm_fable` | C | British M |

  The male bench is thin: only three American males score above D (all C+), and only two British males are C or better. Expect voice reuse or borrowing across accents in male-heavy casts.
- With ElevenLabs: 4,000+ voices + cloning enable much finer matching — the premium tier's selling point.
- **UX:** the review step (§3) plays 10-second samples of each cast voice reading that character's first line. User can swap or approve.

### 5.5 Music & score — $0 if you're careful

⚠️ **Do not use AI-generated music (Suno/Udio-style) in the MVP.** The licensing for redistributing AI-generated music inside a commercial product is unsettled, and your users will download and share these audiobooks. A licensing dispute here could sink the project.

Instead, curate from **royalty-free libraries with clear commercial terms**:

- **Pixabay Music** — free, ~10–30k tracks, **no attribution required**, commercial use allowed. Best MVP source.
- **Incompetech (Kevin MacLeod)** — free with CC-BY attribution; mood-tagged, great for scoring.
- **Freesound** — best source for SFX (rain, doors, crowds); check per-sound license (most are CC0/CC-BY).
- Paid upgrades later: Epidemic Sound / Artlist subscriptions for a deeper catalog.

**Creative director agent's job:** map scene mood tags → specific licensed tracks, with mix notes (e.g., "underscore at −20 dB under dialogue, fade 3s at scene breaks"). Store track licenses per project for compliance.

**Mixing (code, ~$0):** `ffmpeg`/`pydub` pipeline — duck music under dialogue (sidechain or manual envelopes), normalize to **−16 LUFS** (podcast/audiobook standard), export MP3 + chapterized M4B.

### 5.6 Nonfiction mode

Same pipeline, simpler script: the scriptwriter segments by heading (chapter → section → sidebar/callout) instead of dialogue attribution. The casting agent assigns 2–3 alternating voices (e.g., main narrator + a second voice for examples/case studies + a third for summaries). Poetry gets one voice with stanza-break pauses and no music bed by default. This mode is cheaper and more robust than casted fiction — consider shipping it first.

### 5.7 Editor / QA agent — ~$1–3 per novel

Two layers:

1. **Mechanical checks (code, free):** script-vs-source sequence alignment (no dropped/added words), voice-ID consistency per character, audio file integrity, loudness verification.
2. **LLM checks (cheap model):** mood-tag plausibility, music-fit review on samples, narration flow. Sample-based — the editor reviews ~5% of clips, not every line, to bound cost.

Failures trigger **targeted regeneration** (one line, one scene), not full re-renders. This is where the script-as-contract architecture (§4) pays for itself.

### 5.8 Total cost per 100k-word novel (MVP stack)

| Stack | Ingest | Script LLM | TTS | Music/SFX | QA LLM | **Total** |
|---|---|---|---|---|---|---|
| **Cheapest (Kokoro + cheap LLM)** | $0 | ~$2 | ~$0 | $0 | ~$1 | **~$3** |
| Balanced (OpenAI tts-1) | $0 | ~$2 | ~$9 | $0 | ~$1 | **~$12** |
| Premium (ElevenLabs) | $0 | ~$2 | ~$60+ | $0 | ~$1 | **~$65+** |

The cheapest stack makes the unit economics trivially viable even for a free tier with limits. The premium stack is a paid upsell.

---

## 6. Recommended MVP Stack (concrete)

- **Ingestion:** Docling (primary) + PyMuPDF (fallback)
- **Orchestration:** LangGraph (decided Sept 2026) — checkpointed stages, retries, human approval gates, and a payment-gated pause node before synthesis
- **LLM for agents:** cheap tier (GPT-4o-mini / Haiku class) for scriptwriter, casting, creative, editor; keep prompts versioned
- **TTS default:** local Kokoro as a Python library (Docker/OpenAI-compatible endpoint only if hosted later)
- **TTS premium:** ElevenLabs (user-pays)
- **Music/SFX:** curated Pixabay + Incompetech + Freesound library, licensed per project
- **Audio:** ffmpeg/pydub mixing, −16 LUFS normalization, MP3 + M4B output
- **App:** **local CLI first** (decided Sept 2026). Python 3.10+ managed with `uv`; commands `audiobook init` (checks Python, ffmpeg, espeak-ng, API key), `estimate`, and `produce`. Each stage is a plain function so a web app (FastAPI + minimal frontend) can wrap the same pipeline later. No mobile, no accounts.
- **Setup requirements:** `uv`, `ffmpeg`, `espeak-ng` (all via Homebrew); an Anthropic API key (env var or `.env`) needed only once LLM agents arrive (Phase 2+; Phase 0 needs none). Keep provider and model names in config so they're swappable.
- **Project folders:** each run writes to `projects/<name>/` (clean text → script.json → cast.json → clips/ → out/). Stages skip work whose artifact already exists, so a failed run resumes.
- **Storage:** local filesystem for MVP; object storage when multi-user

### Business model: pass-through pricing (decided Sept 2026)

> **Deferred for the CLI POC:** no Stripe or billing in the local tool. The free estimate and "proceed? [y/N]" confirmation stay; payment returns with the web product.

- **Free:** upload, disclosure, mode/tier selection, and the full cost estimate.
- **Paid:** everything from TTS synthesis onward. The user pays the estimated production cost before synthesis begins — no substantial compute happens until payment clears.
- **Pass-through:** the price the user pays = actual provider costs (TTS characters × tier rate, plus LLM agent usage) + a platform margin (TBD). Show a line-item estimate (e.g., "583,204 chars × $15/1M + agent usage ≈ $11.40") so the charge never surprises.
- **Estimate accuracy:** compute the estimate from the generated script's exact character count, not the raw document — the script is the contract (§4), so the TTS portion of the estimate is exact. Add a small disclosed buffer (e.g., 5–10%) for QA regenerations.
- **MVP payments:** Stripe Checkout / payment links — no custom billing UI in v0.1. Payment state gates the LangGraph pipeline via a node that pauses until a webhook confirms payment.
- **Free-tier previews:** short sample clips (one scene) can render pre-payment on the $0 Kokoro tier as a teaser — cheap marketing with bounded cost.

---

## 7. Roadmap

- **Phase 0 — Spike (1–2 weeks):** local CLI. Plain-text file (start with "A Scandal in Bohemia"; PDF/DOCX later) → Kokoro single-voice narration → ffmpeg → MP3. Includes `audiobook init` environment checks. Prove the boring path end-to-end. No agents, no API key.
- **Phase 1 — Standard mode (2–4 weeks):** PDF/DOCX ingestion, chapter-aware narration, M4B chapters, one-time rights confirmation, `estimate` command and confirm prompt, resumable project folders. (Web UI and Stripe deferred.)
- **Phase 2 — Script pipeline (3–4 weeks):** scriptwriter agent + character bible + mechanical QA. Narrator + dialogue attribution working on one test novel. Also: write the Kokoro voice catalog (`voices.json`) from the shortlist in §5.4 by listening to each voice.
- **Phase 3 — Casted mode v0 (4–6 weeks):** casting director + creative director agents, music bed mixing, terminal approval gate with sample clips.
- **Phase 4 — Harden:** regeneration loops, nonfiction mode, cost dashboards, premium ElevenLabs tier.
- **Later — Web product:** wrap the pipeline in FastAPI + frontend, add Stripe payment gate, hosted Kokoro (Docker).

**Suggested test corpus:** "A Scandal in Bohemia" (Sherlock Holmes short story — first pipeline test, ~10k words), then *The Great Gatsby* (full-novel proof run, ~47k words; US public domain since 2021). Public domain = zero rights risk while iterating. A public-domain nonfiction work can round out nonfiction-mode testing later.

---

## 8. Risks & Open Questions

1. **Dialogue attribution accuracy** — the biggest quality risk. Mitigate with confidence scores + human review UI.
2. **Voice likeness / cloning** — deliberately out of MVP scope; cloning real voices (even with consent) adds legal and trust complexity.
3. **Music licensing at scale** — fine with curated royalty-free now; revisit if you ever want dynamic/AI scoring.
4. **Long-form coherence** — voices and themes must stay consistent across 10+ hours; the character bible + voice map + sampled QA are the mitigation.
5. **TTS cost spikes** — a user uploading a 300k-word epic on the premium tier costs real money; enforce per-project cost estimates and user confirmation before render.
6. **Copyright** — see §9. This is the existential risk; the disclosure flow and (later) abuse detection matter more than any feature.

---

## 9. Copyright Disclosure (draft language)

> ⚖️ **Not legal advice.** Have an attorney review before launch. This is a starting point, not a compliance strategy.

Suggested clickwrap (checkbox, required, with a link to full Terms):

> ☐ I confirm that I have the legal right to convert this text into an audiobook — because I am the copyright holder, I have the copyright holder's permission, or the work is in the public domain / licensed for this use. I understand I am responsible for ensuring my upload does not infringe anyone's copyright, and that [AppName] may remove content and suspend accounts for violations.

Design notes:
- **CLI POC:** a one-time confirmation on first run (typed `yes`), logged with timestamp and document hash. Same intent, no web form.
- **Block processing** until the box is checked; log the timestamp, IP, and document hash with the affirmation.
- Repeat a shorter affirmation at download time for casted productions (derivative-work implications are stronger there).
- Consider upload-side signals later: ISBN detection, known-publisher watermarks, file metadata checks — as *signals for review*, not automated legal judgments.
- If you ever host/share user productions publicly, you'll need a DMCA agent and takedown flow. For a private-use MVP, the disclosure + ToS is the proportionate starting point.

---

## 10. Open Questions for You

1. **Name?** (Working title above is just a placeholder.)
2. First test book? — ✅ **decided:** "A Scandal in Bohemia" (Holmes short story) first, then *The Great Gatsby* (Sept 2026).
3. Orchestration — ✅ **decided: LangGraph** (Sept 2026).
4. Is the premium ElevenLabs tier a launch feature or a later upsell? (Fits naturally with the pass-through model — still open.)
5. Web app from day one, or CLI-first until the pipeline is solid? — ✅ **decided: CLI-first** (Sept 2026).
6. Pricing — ✅ **decided: pass-through** — free estimate, payment required before TTS synthesis. Platform margin TBD.

---

## Appendix: Sources & Further Reading

- TTS pricing landscape (Sept 2026): [Speechify API cost comparison](https://speechify.com/blog/evaluating-cost-text-to-speech-apis/), [Fora Soft — the 25× TTS price spread](https://forasoft.medium.com/your-text-to-speech-bill-has-a-25-spread-hiding-in-it-44ecc6f279fb), [Deepgram ElevenLabs alternatives](https://Deepgram.com/learn/text-to-speech-elevenlabs-alternatives)
- Kokoro TTS (open source, Apache 2.0): [hexgrad/kokoro](https://github.com/hexgrad/kokoro), [self-hosted TTS model roundup](https://github.com/pinggy-io/pinggy_website/blob/HEAD/content/blog/best_open_source_self_hosted_text_to_speech_models.md), [Docker + OpenAI-compatible API](https://github.com/hwdsl2/docker-kokoro)
- Royalty-free music: [Pixabay Music](https://pixabay.com/music), [licensing guide](https://www.digitalmarketingagency.sg/blog/royalty-free-background-music), SFX: [Freesound](https://freesound.org)
- Ingestion: [Docling](https://github.com/docling-project/docling), [PyMuPDF](https://pymupdf.readthedocs.io/)
