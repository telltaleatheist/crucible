# Drama 3: how to feed it text, and rendering it vs Higgs (app guide)

Voices `drama3-zeroshot` and every Drama 3 fine-tune installed with `crucible voices install-fused`, upstream `fishaudio/drama-3`, served on the Mac by audio.cpp's `audiocpp_server` from `Jmica/Drama-3-GGUF` @ `060acc8e5d9e5d16baf647c775dfe1a1438f5f35` (from `crucible/engines/drama3/base.toml`). Crucible job types `tts` and `load-voice`, and the `/v1/tts/stream` session. Engine id `narrator_engine: "drama3"`.

## Sources

- [O1] Model card, HF `fishaudio/drama-3` README, read 2026-12-08: bracketed tags (`[sighs] Fine.`), `<|speaker:0|>` to `<|speaker:15|>`, `references` with `audio_path` and `text`, benchmark sampling 1.0 / 0.9 / 30. OFFICIAL.
- [R1] `crucible/engines/drama3/base.toml`, `crucible/narratorengines.py`, `crucible/drama3fused.py`, `crucible/jobs/tts/higgs/crucible_higgs/engine/drama3/`, Crucible main, CRU-54 and CRU-59. OURS.
- [R2] Dispatch CRU-54 work log (measurements on owens-mac-studio, 2026-12-08). OURS.
- [R3] [Higgs TTS v3: how to feed it text](/v1/prompting/higgs-v3.md). OURS.

## The short version: Higgs to Drama 3 by changing the voice id

An app that renders a Higgs voice through a `load-voice` then `tts` job, or a `/v1/tts/stream` session, renders a Drama 3 voice the same way. The job types, params, events, retake ladder, `band`, take lanes, interior-pause cap, FLAC output and `/v1/voices` rows are the same code. What changes is the voice id, plus a reference clip for a zero-shot voice. Read the row, not the engine name:

1. `GET /v1/voices`: take `needs_reference`, `sample_rate`, `sampling`, `pace` and `max_chars` from the voice's row, as for Higgs. Do not hard-code 24000.
2. `needs_reference: true` (`drama3-zeroshot`): send `params.reference` on `load-voice` exactly as for Higgs's `zeroshot` voice (`{"data": "<base64 WAV>", "transcript": "<the words spoken in it>"}`, at most 30 s and 32 MiB). `needs_reference: false` (a fused fine-tune): send none (`reference_not_allowed`). The fine-tune's voice is in its weights.
3. `load-voice`, then `tts` with `take`, `chunks`, and, if you retake, `retake: true` and your own `band`. Nothing else is Drama 3 specific.

## What is the same

| Thing | Higgs | Drama 3 |
|---|---|---|
| Jobs | `load-voice`, `tts`, `unload-voice`, `/v1/tts/stream` | the same |
| Row field for "needs a clip" | `needs_reference` (true for `kind: zeroshot`) | the same field and rule |
| Reference rules | one clip, 30 s, 32 MiB, transcript required | the same checks (`reference_required`, `reference_malformed`) |
| Retake ladder | `retake`, caller's `band`, `take` lanes | the same worker code. The default band when you send none is 14.5 to 20 chars per second |
| Interior pause cap | 1.5 s, `pause_cuts` on `chunk` events | none unless the voice states its narrator's longest pause (`crucible voices pause-cap <voice> <seconds>`): pauses up to it are left alone, longer ones are rendered again and then trimmed to it, in `pause_cuts`. `stall_guard_s: 0` turns this off too |
| Chunk text | markup `[break]`, `[pause]` and the like stripped, nothing else rewritten | the same |
| Streaming | one chunk at a time on the card | the same |
| Placement and measuring | declared estimate, a `crucible measure --kind tts` record | the same; a zero-shot voice is measured with a shipped reference |
| Row fields | `pace`, `max_chars`, `sampling`, `edges`, `fingerprint`, `memory_bytes_estimate` | the same fields |

## What differs

| Thing | Higgs | Drama 3 |
|---|---|---|
| Sample rate | 24000 Hz | **44100 Hz** (`sample_rate` on the row, `sample_rate` on the `done` event). FLAC chunks are 44.1 kHz; do not resample by assumption |
| Where it runs | PC and Mac | **the Mac only**. On the PC the row says `backend_supported: false` and a load is refused `engine_not_available_here`, until CRU-56 |
| Batching | up to the voice's serving width (`serving.max_num_seqs`) | **one at a time** (`[tts.drama3] max_num_seqs` is 1 and cannot be raised). `width` has no effect; a stream's width is 1. Send chunks in order; a second waits for the first |
| `serving` on the row | the server narrator starts, with `stall_guard` | `null`. Drama 3's guards are job options: `stall_guard_s` (a pause over 3 s inside the speech) and `truncation_guard` (a chunk too short for its text), both on by default |
| Default sampling | 0.8 / 0.95 / 50 | zero-shot **1.0 / 0.9 / 4097** (audio.cpp's own; 4097 means no top-k cut). A fine-tune carries its own from its `voice.json` (the first one is 0.8 / 0.95 / 30). On the Mac top_k above 30 does nothing past the first draw: the repetition-aware redraw is compiled in at 30 |
| `max_chars` | 600 for the zero-shot voice | 300 for `drama3-zeroshot`, `pace.target_chars` 300. A fine-tune's `pace.safe_min_chars` and `safe_max_chars` come from its `voice.json` `band_chars`; empty until someone measures one |
| `chunk_gap` | measured per fine-tune | `null`: nothing measured; the assembler states its own gaps |
| Fade edges | 10 / 25 ms, measured | 10 / 25 ms, **declared and not yet measured** at 44.1 kHz (`edges` on the row) |
| Control tags | `<\|group:name\|>` from an allow-list, anything else refused | **no allow-list and no check**: text goes in as printed. Never send a Higgs `<\|emotion:..\|>` or `<\|prosody:..\|>` token: Drama 3 does not know it and will say it or derail. `allowed_controls` is `null` on the row |
| Direction tags | Higgs vocabulary tokens | bracketed words in the text, such as `[sighs] Fine.` or `[laughs] Well, maybe.` [O1]. The model card lists no inventory, so test a tag before relying on it |
| Multi-speaker | not available | `<\|speaker:0\|>` to `<\|speaker:15\|>` in the text, up to 16 characters in one chunk [O1]. Text with no speaker tag is read as `<\|speaker:0\|>`. A zero-shot voice has one reference, so every speaker in a chunk is shaped by that one clip; a fine-tune has no reference at all |
| Built-in voice | `higgs-default` (token voice) | none. `kind` is `zeroshot` or `checkpoint` |
| Context | HIGGS_CONTEXT_LENGTH, 4096 tokens | `[tts.drama3] context_length`, 4096 acoustic frames (about 21.5 a second). A reference clip uses part of it |
| Memory | about 12 GB on the Mac | declared 32 GB for `drama3-zeroshot` (measured 28.5 GiB, RTF about 0.72), 34 GB for a fused fine-tune. The load is refused where the card cannot hold it |
| Speed | | real-time factor about 0.6 to 0.7 on the Mac Studio, so a 740 character chunk takes about 30 s |
| Unload during a load | | audio.cpp ignores the stop until its load finishes; an unload during the first minute can take a few minutes to take effect |

## Settings (`PUT /v1/settings/tts/drama3`)

Drama 3 has a `[tts.drama3]` table like `[tts.higgs-v3]`: `memory_bytes_estimate` (with `estimate_basis` and `estimate_note`), `max_num_seqs` (fixed at 1), and `context_length`. `mem_fraction` and `serving_env` are sglang-omni levers and are refused for Drama 3. `crucible init` writes the table on a Mac, and the first `PUT /v1/settings/tts/drama3` on a Mac that has none starts it from what this build declares. A voice reads the table when it loads. A box with no table keeps the numbers the voice states.

## Fine-tunes

A fused fine-tune is installed on the Mac with `crucible voices install-fused <absolute export directory> --id <id>`. The export's `voice.json` says its `status`. `status: test` installs a screening voice that loads by name and is never offered (not in `/v1/voices`, `/v1/catalog`, or an automatic pick). Any other status installs an ordinary voice with `kind: checkpoint` and `needs_reference: false`, listed like a Higgs fine-tune. Its sampling comes from the export, and its `pace` from `band_chars`.

## Writing the text

- Keep a chunk to its row's `max_chars` (300 for the zero-shot voice). The server renders one chunk as one generation, so the retake ladder judges the whole chunk.
- Prepare text the way you do for Higgs: Crucible expands nothing and rewrites no numbers. Spell out what you want said.
- Send each retake with the next `take`: a different seed lane. Drama 3 stalls (long silences, loops) are documented upstream and seen on some checkpoints, and so are chunks that stop early; Crucible renders both again on its own (`stall_guard_s`, `truncation_guard`), and the `done` event's `truncation.still_short` names any chunk to listen to.
- Reference clips: 5 to 30 s of clean single-speaker speech with a word-exact transcript, as for Higgs [R3]. The model card's own example is 3.9 s [O1].
