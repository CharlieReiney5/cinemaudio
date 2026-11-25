# Sample: "A Scandal in Bohemia" — Baker Street scene (casted)

- Text: source lines 50–127 (Watson arrives → "seen and observed"). Verbatim, no paraphrasing.
- Model: ElevenLabs `eleven_v4`, with light inline delivery tags ([dryly], [exasperated], …).
- Cast: Watson / narrator = "Grant – Deep British Male Narrator"; Holmes = "Hayden – Refined British Narrator".
- 22 lines, rendered one line at a time and stitched with ffmpeg: 0.15 s gaps across dialogue tags,
  0.45 s between turns, loudness-normalized to −16 LUFS.
- Cost: ~3,700 ElevenLabs credits (1 credit/char), ≈3.7 min of audio.
- `script.json` is the production script ("script is the contract", plan §4).
