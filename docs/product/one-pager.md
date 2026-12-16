# cinemaudio: One-Pager

**Status:** Draft v0.2, December 2026 · **Owner:** Charlie Reiney
**Format:** Lenny Rachitsky's 1-pager (problem first, then success, then solution, with non-goals and open questions), adapted from the `writing-prds` skill in [lenny-skills](https://github.com/refoundai/lenny-skills).

## Description

cinemaudio is an open-source agentic pipeline, built on LangGraph, that turns written text into **cinematic audio**: a scored, sound-designed production rather than a flat read. It works on two kinds of source material:

1. **Fiction:** a narrated, multi-voice adaptation with an original-feeling musical score and sound effects.
2. **Nonfiction and textbooks:** a faithful, multi-person narration (for example a host and an expert, or a podcast-style conversation) that keeps every key idea from the source, with music and sound design used to pace and signpost the material.

Every stage uses a **swappable provider** (script LLM, voice, music, sound effects) and the user brings their own API keys. A local, free stack works with no keys at all.

## Problem

Text-to-audio is crowded. ElevenLabs' multicast audiobook mode already produces strong casted audiobooks, and NotebookLM Audio Overviews and ElevenLabs GenFM already turn documents into two-host podcasts. What none of them does well, and none of them lets you inspect or extend:

- **Sound as storytelling.** Casted audiobooks are mostly voices. Music cues, ambience and sound effects that follow the scene are rare, manual and expensive (GraphicAudio-style productions are hand-made).
- **Faithful nonfiction that is still engaging.** Podcast generators summarize and riff. A student who needs *the chapter* gets a chat *about* the chapter. A textbook narration that keeps the structure and content but feels like a produced show does not exist in open source.
- **Openness.** The existing tools are closed products. There is no open, provider-agnostic reference pipeline that a developer can read, run locally and extend.

## Why build it (and why it's still worth it)

Charlie found that ElevenLabs multicast covers most of the original goal, so this is no longer a startup bet. It is a **portfolio and skill-building project** with a clear point of view:

- It shows end-to-end agentic system design: tool-using agents for judgment, deterministic code for plumbing, a typed script as the contract between them.
- It shows audio engineering (mixing, ducking, loudness, timing) that most AI demos skip.
- It is useful to other people as an open-source tool, which makes the portfolio story stronger.

## Success

This is a portfolio project, so "success" means proof of craft, not revenue.

| Goal | Measure |
|---|---|
| The two differentiators are obviously better than a plain read | Side-by-side demo: listeners prefer the scored version in a blind A/B on 3 sample scenes (aim: at least 4 of 5 people) |
| Nonfiction mode is faithful | Coverage check: every section heading and key term from the source chapter appears in the script (automated, aim 100%), plus a human spot-check |
| Providers really are swappable | The same project renders end to end on at least 2 stacks: the free local stack and one paid BYO-key stack, by changing config only |
| It's a credible open-source project | Someone else can clone, run the free stack and hear output in under 15 minutes from the README; CI green; license and contributing guide in place |
| Charlie builds real skills | Charlie can explain each stage and its trade-offs (tracked informally in the plan) |

## Audience

- **Primary:** developers and hiring managers who look at Charlie's GitHub. They judge architecture, code quality and demo output.
- **Secondary:** hobbyists who want to adapt public-domain books, and students or self-learners who want to listen to dense nonfiction.

## What (the solution, at a high level)

A staged pipeline where **the script is the contract**:

1. **Ingest:** PDF, EPUB, DOCX, TXT into clean structured text.
2. **Adapt:** an LLM writes a production script. Fiction: narration and attributed dialogue with scene and mood tags. Nonfiction: a multi-voice script in a chosen format (host + expert, lecture + student questions, two-host conversation), with a faithfulness rule.
3. **Cast:** pick voices from the configured voice provider and save a fixed character-to-voice map.
4. **Score and design sound:** a "sound director" agent searches the music and SFX library, auditions options and places cues, stingers, ambience beds and sound effects on the script's timeline through tool calls.
5. **Render:** voice, music and SFX providers generate the assets (cached, so reruns are cheap).
6. **Mix and master:** ducking, crossfades, loudness to -16 LUFS, chapters, MP3 or M4B out.
7. **Review:** automated checks (faithfulness, voice consistency, loudness) plus listen-and-approve points.

## How (approach)

- Python, CLI first, configuration in one file per project, provider adapters behind small interfaces.
- **LangGraph** orchestrates the stages as graph nodes, which gives checkpointing, resume after failure and human approval pauses for free.
- Free local default stack (Kokoro voices, a curated royalty-free music and SFX library) so the project runs with no keys.
- BYO keys: paste a key once (CLI prompt now, setup screen later) and it is saved in the operating system's keychain; environment variables also work and win if both are set. Keys never land in the repo, logs or output.
- Build the two differentiators early and show them in a short demo before broadening.

## Non-goals

- Competing with ElevenLabs multicast on voice quality or on whole-book casted audiobooks.
- A hosted service, accounts, payments or a marketplace (the old pass-through pricing plan is retired).
- Voice cloning of real people.
- Real-time or streaming generation.
- Distributing copyrighted books. Demos use public-domain texts only.

## Decisions (December 11, 2026)

1. **Nonfiction lead format:** Host + Expert narration that covers the whole chapter comes first. NotebookLM and GenFM already make summary podcasts; a two-host conversation can come later as a second format.
2. **Music:** a curated royalty-free library is the default, with one generated sound-effects provider added early. Generated music comes later behind the same interface.
3. **Orchestration:** LangGraph, as decided in September. It fits the LLM-pipeline story and Charlie's resume goals.

Proposed, waiting on Charlie's OK: **API keys** can be pasted in and saved to the operating system's keychain, not only set as environment variables (see PRD, PRV-4).

Remaining open questions are in [prd.md, Open questions](prd.md#open-questions).
