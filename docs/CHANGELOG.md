# Crucible changelog

What changed in each release, newest first. Every change adds a line under
**Unreleased** as it lands; `scripts/ship.sh` refuses to cut a release with nothing
there, renames the section to the version it cuts, and puts it in the GitHub release
notes.

## Unreleased

## 3.11.107 — 2026-12-25

- **The Mac's page reader no longer loses lines when it reads pages together, and no longer hoards memory.** dots' text half now runs in float16 like its picture half: in bfloat16 it could drop or invent a line beside damaged print when pages shared a batch. Over 28 book pages it lost nothing that float32 kept and got stuck on the same three pages. mlx-vlm left a full copy of every open page's memory behind each time a page joined or left the batch, and MLX kept about 2.4 GB for every new page size; 12 pages at once now peak at about 12 GB, where they passed 20.

## 3.11.106 — 2026-12-25

- **The Mac reads pages with dots faster, and a stuck page can be stopped.** Pages of different sizes now share a batch, each is answered when it is done instead of with its whole batch, and a waiting page takes the place of a finished one. mlx-vlm's text model for dots never masked a batch's padding, which is why mixed sizes used to come out wrong. The picture step runs in float16: about 22 s a page instead of 32 on the M1 Ultra, and eight times closer to float32. 25 book pages took 42 s each, with stuck ones cut off at 5,000 tokens. Some pages come out worded differently than before, for better and for worse; the same number got stuck (10 of 25). A page can be streamed (`stream: true`), and hanging up frees its place.

## 3.11.105 — 2026-12-23

- **The page reader's old name, `dots-ocr`, is gone.** It was an alias of `dots-mocr`, kept until the apps that asked for it by name had been updated. Send a page to `POST /v1/ocr` and name no model, or ask for `dots-mocr`; a request for `dots-ocr` is now refused.

## 3.11.104 — 2026-12-23

- **A Drama 3 voice can state its narrator's longest pause, and longer ones are trimmed back to it.** `crucible voices pause-cap <voice> <seconds>` sets it (`off` removes it), on the PC and the Mac, and reinstalling the voice keeps it. The stall guard then leaves pauses up to that length alone, where it used to render again anything over 3 s; a longer pause is rendered again, and trimmed if it is still too long. Measured from Third Reich's narrator, who really does pause for up to 5.1 s. A job with `stall_guard_s: 0` is neither rendered again nor trimmed.

## 3.11.103 — 2026-12-23

- **Drama 3 now catches chunks that stop early and renders them again.** Higgs had this guard; Drama 3 never ran it, because it needs a measured pace and no Drama 3 voice has one. In three renders of one 1,793-chunk book, up to three chunks each were cut short (one gave 3.7 s for 439 characters). A chunk read over 1.3 times faster than the voice's own pace is now rendered again, up to three times. The pace comes from the voice's anchors, then from the book as it renders. A cut chunk is never used as the example for the next one. The job's result lists what was redone and what is still short (`truncation`). It judges length, not words, so a few words missing from a long chunk still pass. `truncation_guard: false` turns it off for a job. Live streaming stays unguarded.
- **Apps can now ask Crucible to read a page without naming a model: `POST /v1/ocr`.** Send a page image (PNG or JPEG, base64) and get its regions in reading order, each with a category, a box in the image's own pixels, and its text. Crucible chooses the page reader and supplies its prompt and limits. `ocr` also works as the `verb` of `GET /v1/resolve`, a queue session and `load-model`, and as `crucible api ocr --image page.png`. A model can still be named. The SDK has `client.ocr({ image })`.
- **The page reader is now dots.mocr, the successor to dots.ocr.** On 29 test pages (German books, Fraktur and Hungarian newspapers, two to six columns) it got fewer characters wrong than dots.ocr (0.04% against 0.21% on transcribed German pages, 1.0% against 2.3% on an article in a full 1932 newspaper page), skipped less, and ran at the same speed. Its id is `dots-mocr`. `dots-ocr` still works and gets the same model. Each machine downloads it once (about 6 GB; 3.2 GB on Windows without WSL), and the old model's folder can then be removed.
- **A page may be 16,384 tokens long, up from 8,192.** Full newspaper pages took up to 11,500 and were cut off. Apps that read the limit from `pages_engine` follow on their own. On Windows without WSL the page reader's context is 32,768, up from 16,384, to hold it.
- **Reading pages on the Mac no longer freezes its screen.** The screen is drawn by the same GPU, and drawing waited for a page's whole picture step: up to 11.7 s a page on the M1 Ultra. The page reader now does the same arithmetic in pieces with a gap after each. The longest wait measured was 0.03 s on a book page, 0.08 s on a full newspaper page and 0.2 s with 12 pages at once. The text is identical, and a page takes about 8% longer.

## 3.11.102 — 2026-12-20

- **A decide over a long text no longer swells the Mac's engine by 15 GB.** Each of its reads (the state's steps, every item's forward) left its scratch in MLX's buffer cache at a size the next couldn't reuse, until the request ended. Briefcase's 60 items over a 13k-token state took qwen3.5-9b from 18 to 42 GB. Each step now gives its scratch back. Answers are unchanged.

- **The API reference's Throughput table now says how to get the speed Crucible already has.** New rows cover: decide with `items` (one request per text; the kept state as a prefix; `cached_tokens`; requests take turns on mlx-lm), keeping a model loaded across a run of jobs (a queue session or a lease; wait for `opened` before sending items), and Drama 3 (send no `width`; the PC's vocoder overlap).

## 3.11.100 — 2026-12-19

- **Drama 3 on the PC sends a chunk while the previous one's audio is still decoding.** On sglang each chunk spent ~2.7 s of its ~11 s after its codes existed, in the vocoder and the transfer, and its lane sent nothing meanwhile. With history `none`, `anchor`, or `anchor+recent` with `history_chunks: 0`, a chunk now goes out as soon as an earlier take's codes exist, never more than `width` generating at once (`[DRAMA3] lane N: sent chunk X on chunk Y's codes`). Every request is built as before, so the output doesn't change; modes that feed the previous take into the next chunk keep their strict order. A job's `vocoder_overlap: false` turns it off. The Mac is unchanged.

## 3.11.99 — 2026-12-19

- **A session's preloaded Drama 3 voice is the one its jobs render on.** A queue session's `load-voice` starts the voice at the machine's `[tts.drama3]` settings; a job that asked for anything else in the engine's launch (on the PC, `stall_guard_s: 0` against the setting's 3.0) restarted it, so the voice loaded twice (1–2 min). A job now renders on the running engine when it can serve the job: a narrower `width`, a lower `context_length` floor, or another `stall_guard_s` (sent with the batch). Another engine, weights or `history_codes`, a wider width or a higher floor still restarts it.
- **`GET /v1/queue/sessions` lists the open and queued queue sessions.** It answered `405`; it now lists the open one first (with `last_activity` and the `idle_deadline` it would close idle at) and the queued ones in line order, so a session whose client died can be found. A queued session's `waiting_for` names the open session holding the lane (`code: "session_open"`, its `session_id`, `client` and `act`), and `GET /v1/queue` carries it as `open_session`.

## 3.11.98 — 2026-12-19

- **A lease keeps a TTS voice loaded between jobs.** `POST /v1/holds {"model": "<voice id>"}` used to answer `404 unknown_model`; it now holds the voice on the card between back-to-back `tts` jobs (no reload, 1–2 min saved per job for Drama 3 on the PC), still stepping aside when another client needs the card. An `unload-voice` job ends the leases on its voice.
- **A queue session can open on a TTS voice.** `POST /v1/queue/sessions {"model": "<voice id>"}` used to answer `404 unknown_model`; it now loads the voice for the session (a `load-voice` job, the session's `load_job`), opens once it is loaded, and keeps it until the session closes. `verb`, `max_params_b` and `context_tokens` are refused beside a voice (`400 not_a_text_model`).

## 3.11.95 — 2026-12-19

- **Drama 3 on the PC no longer fails number-dense chunks.** A chunk whose spelled-out text was long (a book index: "Aldbourne, 43-56, 59-60…") asked sglang for more than its 2048-frame limit and was refused with HTTP 400, reported only as "No audio generated" (79 of 1973 chunks of a Band of Brothers render). Each request is now capped at the server's limit, about 95 s of audio, and the log says when it was capped.

## 3.11.94 — 2026-12-19

- **`GET /v1/voices` answers again.** 3.11.92 returned HTTP 500 for the voice list (a row carried `anchor_layout`, a field the row shape didn't know), which stopped BookForge renders that list voices first. Jobs were unaffected.

## 3.11.92 — 2026-12-18

- **Drama 3: a voice can take its anchors as system-block references (`[voice] anchor_layout`).** Fish's own Drama 3 layout (tech report Fig. 7/8) puts voice references in the system turn and earlier takes in user/assistant turns, and finetuning is retraining voices (deathstalker's `ds3` first) in exactly that layout. `anchor_layout = "references"` on a voice puts the anchors that `anchor` / `anchor+recent` feed (the same first `anchors` of them) in the system block as `[Reference 1]`, `[Reference 2]`…, in order, and the recent takes stay turns, oldest first. `"history"`, the default, is today's layout: a voice that doesn't state the key sends byte-identical requests. Any other value is refused when the manifest loads. `crucible voices anchor-layout <voice>` shows it, and `crucible voices anchor-layout <voice> references|history` sets it. A reinstall of the voice keeps it, and `GET /v1/voices` shows it as `anchor_layout`. It works on sglang (PC), on MLX (Mac) and on Drama 3 streams. audio.cpp refuses it by name. The anchors still count toward the PC's fixed context, and only recent takes are trimmed. The log says `N anchor(s) as references + M of K recent take(s)`. `done.render_options.anchor_layout`, `done.history_use.anchors.layout` and `done.history_use.recent.anchor_layout` report the layout.

## 3.11.91 — 2026-12-16

- **Drama 3 streams take `anchors` and `history` (CRU-90, Owen 2026-12-16: "extension gets one anchor and no history. it needs speed, not quality").** `POST /v1/tts/stream` and the SDK's `stream({history, anchors})` accept `history` `none` or `anchor` and `anchors` (a number or `all`); left out, a stream gets 1 anchor and history `anchor` when the voice stores one, else `none`. `previous`, `anchor+previous` and `anchor+recent` are refused on a stream (it keeps no earlier takes), and a Higgs voice refuses both fields by name. The open answer and `/v1/activity` show `render_options`: each value, where it came from, and how many anchors the voice has and every row gets.

## 3.11.90 — 2026-12-16

- **Drama 3 anchors and history default to 3 and 3, and 0 anchors is allowed (Owen, 2026-12-16).** `history_chunks` now defaults to 3 (was `max`). `anchors` may be 0: `anchor+recent` with 0 anchors feeds the recent chunks alone (`anchor` still needs 1). That fits BookForge's planned 0/1/2/3 switches for each.

## 3.11.89 — 2026-12-16

- **Drama 3: several real anchors per voice, and `history: anchor+recent` (CRU-88).** An A/B (Owen, 2026-12-16) found 3 real anchors plus about 5 recent chunks clearly beat 1 anchor plus the previous chunk. A voice now keeps any number of anchor clips, most preferred first (`[[voice.anchor]]`, each clip at most 30 s; one `[voice.anchor]` table still works). `crucible voices set-anchor <voice> <wav> --text "..." --add` (or `"add": true` on `PUT /v1/voices/{id}/anchor`) appends one; without `--add` the voice keeps just the new clip. `anchor+recent` gives every chunk the voice's real anchors, then the most recent accepted takes of its lane, oldest first. A generated take never becomes an anchor. Two new options, each a job param or a `[tts.drama3]` setting: `anchors` (how many anchors to feed, a number or `all`, default 3; `anchor` uses it too) and `history_chunks` (how many recent takes, a number or `max`, default `max`, at most the last 16). On the PC the context stays at `context_length`, so the oldest recent takes are dropped until the chunk fits; the anchors always stay, and a chunk they leave no room for fails with the numbers. `done.render_options` shows both with their source, and `done.history_use` shows the anchors used (and whether the voice had fewer than asked) and the recent takes used per chunk (min, median, max, how many chunks were trimmed). Each chunk's count is in the log.
- **`resemble-denoise` no longer shifts 30 s windows out of sync.** Resemble's chunk merge (`resemble_enhance.inference.merge_chunks`) placed every 30 s chunk after the first by a mel cross-correlation over its 1 s overlap. The chunks come from one timeline, so the true offset is always 0, but on a quiet or noisy overlap the guess landed anywhere within ±0.5 s and moved the whole chunk. Length stayed exact, so nothing caught it. ContentStudio measured 45 such stretches in a 2 h 51 m mic track, each 26–30 s at a constant lag up to ±500 ms, with about 1 s of doubled audio at each seam. The worker now sets that offset to 0 (`worker_resemble.zero_merge_offsets`). Checked on the PC's rvc env: on quiet overlaps that differ, the stock merge picked +15, +115 and −354 ms, and the patched merge picks 0 every time.

## 3.11.87 — 2026-12-13

- **Drama 3 on the PC loads beside the desktop again.** A mistborn-drama3 render was refused needing 22.2 GiB with 22.2 GiB free (Owen, 2026-12-13). sglang sizes its KV cache to whatever card is free when it loads, so the measured peak Crucible weighed was only what happened to be free the last time. Drama 3 on sglang is now weighed by its floor (`ttsplan.DRAMA3_SGL_FLOOR_BYTES`, 22.4 GB: weights, vocoder, decode graphs, one full 8192-row context of KV, plus margin), and its measured card peak is not used; host memory is still weighed. A load whose KV cache cannot hold one full context stops at once as `insufficient_memory` with the figure (`sgl_served._refuse_short_kv`), instead of failing mid-book. Output is unchanged: only the KV cache's size moves.

## 3.11.85 — 2026-12-13

- **`resemble-denoise`: Resemble Enhance's denoiser as a model of the `denoise` job (CRU-79).** One mono FLAC of the speech with the noise taken out, on both backends (CUDA on the PC, MPS on the Mac) and on the CPU. Only the denoiser stage runs (`resemble_enhance.enhancer.inference.denoise`); its generative `enhance` stage is never imported or called, because it distorted the owner's voice. The separators are unchanged.
  - New params, `device` (`"gpu"` the default, or `"cpu"`) and `rate` (`"input"` the default, or `44100`). `"gpu"` is CUDA on cuda-linux and MPS on mlx-darwin; there is no `"auto"` and no fallback, so with the card busy a `"gpu"` job waits in the queue like any GPU job and never drops to the CPU. `rate: "input"` returns the input's own rate and exactly its frame count (checked in the worker and again in the job: `denoise_length_changed`); `rate: 44100` returns the model's rate and length. A stereo input is averaged to mono. Any rate or format ffmpeg decodes is accepted as input.
  - `device: "cpu"` takes nothing from the card: its worker is a process of its own that cannot see the GPU, nothing is made resident, no card memory is weighed or reserved, and the card is not cleared after it. It runs beside a GPU job on the side lane with no memory, peak-measurement or GPU-utilization weighing (`[jobs] side_lane`, on by default), and a chat in flight does not make it wait. So it runs during a stream, when the GPU must stay idle. Limit: the side lane holds one job beside the lane's, and only for the job types the side lane already serves; a CPU job that arrives while an LLM or a voice holds the lane's other slot waits for the lane.
  - `stems`, `hop_s` and any `format` but `flac` are refused by name for `resemble-denoise`, and `rate` and `device: "cpu"` for the separators (`denoise_param_unsupported`).
  - Weights: `ResembleAI/resemble-enhance` at revision `4e3510ce4a8391159f665903544c5150bee7b2cb` (713 MB, MIT, sha256-pinned); `crucible denoise pull resemble-denoise` places them and the library is pointed at that copy, never at its own git download.
  - Env: the `rvc` env gains resemble-enhance 0.0.1 (installed `--no-deps`, its deepspeed pin is not wanted) with pandas, matplotlib, omegaconf, tabulate and celluloid pinned beside it, and the install places a stub `deepspeed` package (inference never uses it). An existing rvc env needs `crucible install rvc` run again.

## 3.11.84 — 2026-12-13

- **A reinstalled voice keeps its anchor (CRU-77).** install-lora and install-fused over an existing voice id used to drop its stored anchor, so History Automatic quietly rendered with history off (deathstalker-drama3 on 2026-12-12 and 12-13). Writing a voice's manifest now keeps the anchor the earlier manifest recorded, as long as its clip is still in the voice's folder with the same sha256, and install-lora says so.
- **Anchors through the API (BF-16).** `PUT /v1/voices/{id}/anchor` with `{text, wav_base64}` stores or replaces a voice's anchor clip, as `crucible voices set-anchor` does, and `DELETE` drops it. Owen, 2026-12-13: anchors never differ between machines, so an app sets the same clip on each server. TS SDK: `setVoiceAnchor()` and `clearVoiceAnchor()`.
- **Zero-shot speakers are voices (Owen, 2026-12-13).** A zero-shot speaker is now a voice entry on the base model's weights with its reference clip stored on it, as he put it: "ref clips for zero shot can be added to crucible as model entries, just like a normal model, but the have the model set to the base model instead of a fine tune". `crucible voices add-zeroshot <id> <clip.wav> --text "..." [--base drama3-zeroshot] [--display ...]` creates one. It uses the base's own weight store (`weights_of`), so nothing is pulled twice. It loads and renders with no clip from the request, so `needs_reference` is false. A load's own `params.reference` still overrides the stored clip, so any zero-shot voice still takes a caller's clip. `crucible voices remove <id>` removes a voice this machine added (manifest and stored clip, never weights or adapters), and `DELETE /v1/voices/{id}` now removes the stored clip too.
- **Voice identity as fields (BF-16).** `/v1/voices` rows add `adapter` (the Drama 3 LoRA's sha12, or null) and `base_revision`. The same voice on two machines has the same id and adapter, and the base differs per machine by design. TS SDK: `adapter` and `baseRevision`. The docs now spell out what null means: a null `chunk_gap` means not measured, and a null `reference_seconds_cap` or `allowed_controls` means the engine's own value applies.

## 3.11.82 — 2026-12-12

- **Drama 3: an adapter trained on the Mac over the MLX 4-bit build runs over that build (finetuning FT-18).** An adapter whose `trained_against` is `mlx-4bit` gets no trained base under it on the Mac: install-lora skips building one, and the worker loads none and says why. install-lora refuses it on the PC, whose int4 base it never saw. Adapters trained against the PC's int4 checkpoint are unchanged.

## 3.11.80 — 2026-12-12

- **TypeScript SDK: the Drama 3 levers and voice anchors.** `voices()` reads a voice's stored `anchor` (`seconds`, `sha256`, `transcriptPreview`; null without one), so a client can choose `history: 'anchor'` from the row. Render options gain `history: 'anchor'`, `stallGuardS` and `mlxWeights`. The voices unit test now expects `historyModes` and `targetChars` too; it had failed since they were added.

## 3.11.79 — 2026-12-11

- **Drama 3's default history is now `none` (Owen).** A job or `[tts.drama3] history` that says nothing renders every chunk alone; it was `anchor+previous`. Owen, 2026-12-11: "i wont be using history or anchor. theyre slower and make it worse in my opinion".
- **Drama 3 history `anchor`: every chunk rendered from a real recording of the narrator (CRU-75, Owen).** `anchor+previous` fed the model its own earlier takes, which carried mistakes forward and forced lanes. `anchor` feeds every chunk one real clip as its only earlier take: no previous take, no lanes, nothing generated is ever accepted into history, and the chunks render as wide as `width` allows, like `none`.
  - Set it per job (`history: anchor`) or as `[tts.drama3] history`. The clip is the job's `previous` seed with role `anchor`, else the voice's stored anchor clip, else the job is refused `anchor_missing` (the message says how to set one).
  - A voice keeps an anchor in its own folder: `crucible voices set-anchor <voice> <wav> --text "<exact transcript>"` copies a wav (30 s at most) to `<voices dir>/<voice>/anchor.wav` and records its transcript, seconds and sha256 under `[voice.anchor]`; `crucible voices clear-anchor <voice>` removes it. Allowed on checkpoint, adapter and zero-shot voices (`clips` stays refused on the first two). `GET /v1/voices` shows it as `anchor` (`seconds`, `sha256`, `transcript_preview`) and lists `anchor` in `history_modes`. CLI only; there is no upload endpoint.
  - A curated zero-shot voice is a zeroshot manifest with stored `clips`; `anchor` works on it too.

## 3.11.77 — 2026-12-11

- **Drama 3 on MLX: `mlx_weights int4` runs every voice on the PC's exact int4 layers (Owen).** Zero-shot on the community 4-bit build grew angrier chunk by chunk, as the deathstalker adapter did over it before the trained base. `int4` lays the trained base (the int4 checkpoint's GPTQ dense linears, held exactly, and its bf16 tower) over the 4-bit build for every voice, not only adapter voices; the experts stay the build's 4-bit. Needs the trained base built (`_trained_base/<key>`, already there wherever an adapter voice is installed).

## 3.11.76 — 2026-12-11

- **Drama 3 on MLX can run 8-bit weights, to hear them against the 4-bit (Owen).** A per-job switch with a machine default, off by default.
  - `mlx_weights` (`4bit`, the default, or `8bit`) on a tts job, or `[tts.drama3] mlx_weights` (with `mlx_weights_note`) for the machine; the job wins. `render_options.mlx_weights` shows the value and its source (null off MLX). A resident voice running the other weights is reloaded; a zero-shot voice is refused by name, since only `load-voice` carries its clip.
  - `load-voice` takes no render options, so it loads with the machine's `[tts.drama3] mlx_weights`; to A/B a zero-shot voice, change the setting and load it again.
  - The 8-bit build is `mlx-community/fish-audio-drama-3-8bit` (about 42 GB), pulled to `~/.crucible/voices/drama3-mlx-8bit/mlx-darwin/` by `crucible install tts --narrator-engine drama3-mlx --mlx-weights 8bit`. Asking for it unpulled says so and names that command. The 4-bit pull is unchanged.
  - Adapter voices (LoRA over the trained int4 base) refuse 8bit by name: an adapter trained on int4 drifts on another base. Fused-overlay voices run on 8-bit.

## 3.11.75 — 2026-12-11

- **Drama 3 re-renders a chunk that stalls (CRU-74; Owen: "re-render at a different setting if theres a pause over 3 seconds").** On by default, on every Drama 3 backend (audio.cpp, MLX, sglang).
  - A chunk whose longest pause inside the speech (lead and tail silence do not count) is over `stall_guard_s`, 3 seconds by default, is rendered again, up to twice: first at a new seed, then at the same sampling with temperature no higher than 0.8. The first take under the threshold wins; if none is, the take with the shortest longest pause. The anchor is guarded too.
  - `[tts.drama3] stall_guard_s` (with a `stall_guard_s_note`) sets the machine default and the job's `stall_guard_s` overrides it; 0 turns it off. `render_options` shows the value and its source. A resident voice started with another value is reloaded.
  - The log says every stall and what was kept (`[DRAMA3] stall guard:`). Send-on-codes has already handed the first take's codes to the lane's next chunk, so a retake replaces the audio only; the log says when that happened.

## 3.11.74 — 2026-12-10

- **Drama 3 adapter voices are ordinary voices, and swap in place (Owen, 2026-12-10).** Owen: "list adapters as regular models on bookforge ... crucible should also be capable of hot swapping the adapters".
  - `install-lora` takes `--production`, `--display` and `--like <voice>` (carries display, pace, caps and guards). On the Mac it builds the trained base itself when it is missing.
  - A job or stream asking for another adapter voice on the same base, backend, options and pin swaps the adapter between requests, without reloading the base. Ranks up to the reserved capacity (max of 16 and the first adapter's) are zero-padded. Anything else is a full reload.
  - Mac: wrappers' A/B replaced on the MLX thread while the batcher is idle. PC: backbone factors copied into the same buffers (CUDA graphs stay valid) and the tower re-merged from kept bf16 weights in place; the LoRA runtime is v4.
  - A stream holds its voice for its whole life; switching voices closes it and opens another, which swaps.
  - `crucible voices retire-fused` lists fused builds a verified adapter replaces; it deletes nothing.

## 3.11.72 — 2026-12-10

- **Drama 3 adapters on the PC capture their CUDA graphs.** The LoRA runtime put the backbone's factors on the device of the backbone's first parameter. That is the embedding table, which the host-embed patch keeps on the CPU, so CUDA graph capture failed ("mat2 is on cpu").
  - The factors now go where the adapted linears are (runtime v3).
  - A new `sglang-omni-drama3-lora-runtime` check refreshes an env that was patched with the old runtime.

## 3.11.71 — 2026-12-10

- **The PC's Drama 3 base pulls from `fishaudio/drama-3-int4`.** The pinned revision a6f58869 exists there and not on `akhaliq/drama-3-int4`, so `crucible voices pull drama3-zeroshot` failed with a 404 and `install-lora` had no base to sit over.

## 3.11.70 — 2026-12-10

- **Drama 3 adapters on the Mac run over the base they were trained on (Owen, 2026-12-10).** Over the Mac's own 4-bit base an adapter sounded "aggressive": that base's dense weights are about 11.5% away from the int4 ones the LoRA was trained against.
  - `python -m crucible_higgs.engine.drama3.trained_base build <voices>/_trained_base/<key>` builds a shared "trained base" once per base pin. It range-reads only the 208 linears from the pinned `fishaudio/drama-3-int4`.
  - Dense linears are kept in MLX 4-bit, using the checkpoint's own fp16 scales and -8·scale biases. This is exact: GPTQ group 128, symmetric, no act-order.
  - The tower is kept in bf16, as in the int4 checkpoint.
  - An adapter whose export names that pin loads it under the LoRA. Without it the adapter runs as before and the log says so.
  - Fused voices are unchanged.

## 3.11.69 — 2026-12-10

- **Drama 3 on MLX: send-on-codes no longer fails every lane chunk.** MLX hands over a take's codes as a numpy array, and the lane truth-tested it ("The truth value of an array ... is ambiguous"), so every chunk after the anchor failed with retake:false. It now checks for codes by length. The job's history note also names its lane scope and a resume by gaps.

## 3.11.64 — 2026-12-10

- **A Drama 3 book can resume by gaps (Owen, 2026-12-10).** Send only the missing chunks, with one `previous` seed `{role: anchor}` for the book-wide anchor and, per gap, `{role: previous, before: <gap start>}`.
  - Each gap starts a lane from its own seed, and no anchor chunk is rendered.
  - A long gap splits into more lanes to fill the width. A split lane's first chunk gets the anchor alone, and no lane crosses from one gap into another.
  - Refusals: `history_seed_not_in_job`, `history_seed_not_a_gap_start`, `history_seed_input_missing`.
  - Without an anchor seed, the job's first chunk is the anchor, and `done.lanes[].anchor_note` says so.
  - `done.lanes` shows mode `gaps`, `anchor_seeded`, `primed_lanes` and each seam's `gap_start`.
  - The engine's history and lanes log lines now count the book's own chapters (they said "1 chapter(s)" in book scope).

- **Drama 3 on the Mac (MLX) sends a lane's next chunk on the previous take's codes, as the PC does.** A row's codes go to the lane the moment it retires, before the codec decodes them. Later chunks are prompted with those codes, so the output is unchanged. It runs under the same conditions: one take per chunk (`retake: false`, or `pace_guard` `log`), history from the generated codes, and never for an anchor.

- **Fixed: Drama 3's send-on-codes failed every lane chunk with HTTP 400 on the PC (3.11.58).** The codes key rode `stage_params`, which sglang-omni's speech service refuses for Drama 3 before the model code sees it. The `drama3-codes-key` patch (v2) now carries the key as a marked reference, which the preprocessor drops. Checked against the 0.2.0 speech layer's own field validation.

- **Drama 3's send-on-codes also runs for a batch sent with `retake: false` (BookForge sends it), not only for a voice with `pace_guard` `log`.** In both cases nothing can retake a take.
- **Drama 3 reads square brackets as parentheses.** Fish's models take `[...]` as a stage direction, so an editorial "[the]" or "[communism]" was acted on or skipped instead of read. After narrator's own markers are stripped, any square brackets left go to the model as parentheses (Owen, 2026-12-10: "trade out square brackets for parentheses if they ever appear in a book").

## 3.11.58 — 2026-12-10

- **Drama 3 on the PC sends a lane's next chunk as soon as the previous take's codes exist, without waiting for its audio (Owen, 2026-12-10).** That wait was about 2.6 s a chunk, the vocoder's decode, measured on owens-pc.
  - A new env patch, `sglang-omni-drama3-codes-key`, lets the request name its codes file. The narrator applies it at load.
  - The take becomes the lane's previous from its codes, and its audio is written when it arrives. Every prompt is the one the audio would have given, so the output is unchanged.
  - It only runs where nothing can replace a take afterwards: `pace_guard` `log`, history from the generated codes, and never for an anchor.

- **Drama 3 anchor+previous renders in book-wide lanes by default (Owen, 2026-12-10).** The job's first chunk is the one anchor, and the rest splits into `width` lanes. Each lane runs in order with the anchor plus its own previous take, carried across chapter boundaries inside the lane.
  - **At least as many chapters as lanes:** whole chapters are grouped into lanes, balanced by characters, so every seam is a chapter start. If one lane would carry more than 1.5x the average, the plan splits by chunks instead.
  - **Fewer chapters:** lanes are cut by characters at chunk boundaries. A seam moves to a chapter start within 10% of a lane's share, else to a paragraph start.
  - `lane_scope` (`book`, the default, or `chapter`, the old plan of an anchor and lanes per chapter) is a `[tts.drama3]` setting and a job option.
  - `done.lanes` reports `scope`, `mode` and each seam's `chapter_start` and `paragraph_start`.
- **Drama 3 on the PC defaults to width 6 (Owen, 2026-12-10).** A 3-chapter, 36-chunk anchor+previous job ran at 9.71x realtime at width 6, against 6.80x at width 4, within the card.

## 3.11.56 — 2026-12-10

- **Drama 3 keeps the batch full across chapters (Owen, 2026-12-10).** In an anchor+previous job, a chapter's lanes now start the moment its own anchor is accepted, instead of after every chapter's anchor. Any free worker takes the next ready lane from any chapter. The lane plan is unchanged, so every chunk is prompted exactly as before; only the order of the work moves.

## 3.11.54 — 2026-12-10

- **Drama 3 on the PC renders about 10% faster: sglang-omni's async decode is on (CRU-56).** The next decode step launches before the host has collected the last one, so the per-step scheduler work is hidden behind the GPU. The model, sampling and frame graph are unchanged.
  - Measured on owens-pc with the 2700 int8 voice and the 12-chunk Mutineers' Moon ch. 8 bank at width 4: a decode step at 4 rows went from 13.3 to 11.8 ms (one row: 11.2 to 9.2 ms), and the job from 7.15x to 7.90x realtime. Every chunk rendered, none hit the frame cap, and the pace stayed at 14.8-17.6 chars/s (14.1-18.1 before).
  - Width 6 (no history) ran at 9.38x, but it fills the card (24,012 of 24,564 MiB) and anchor+previous prompts don't fit six at once in the KV pool, so the width stays 4.

## 3.11.53 — 2026-12-10

- **On the PC, a Drama 3 chapter's history goes back as the codes its takes were generated from (CRU-56).** The server no longer re-encodes those takes on the CPU, which cost about 35 s a chunk on owens-pc and made anchor+previous render at 1.7x realtime against 7.2x without history.
  - A new env patch, `sglang-omni-drama3-codes-out`, writes each request's codes for narrator to read. The narrator applies it at load.
  - `history_codes` (`generated`, the default, or `reencode`) now works on sglang as it does on MLX.

- **`PUT /v1/settings/tts/drama3` works on a PC that predates Drama 3 there (CRU-56).** It used to be refused as `engine_footprint_unset`, because `crucible init` never wrote that table on cuda-linux. The first lever change now starts the table from the PC's numbers: width 4 and a context floor of 8192.

- **Every Drama 3 voice renders at Fish's own sampling (CRU-71).** That is temperature 1.0, top_p 0.9 and the main token uncapped (top_k 4097). On mlx and sglang the codebook heads cap at 30. Owen, 2026-12-10: "I want to use fish sampling across the board for everything. Old sampling can just be Higgs sampling".
  - `crucible voices install-fused` now writes Fish sampling, instead of copying the training run's 0.8/0.95/30 from voice.json.
  - audio.cpp applies one top_k to the main token and the heads, so 4097 uncaps its heads too. The worker logs this, and `render_options.sampling.top_k` carries a note saying so.
  - Higgs voices keep their own sampling.
- **A chapter's anchor that hits the frame cap is rendered again, up to 3 tries in all (CRU-71).** Owen, 2026-12-10: "Re-render it". If every try caps, the chapter fails and nothing renders on a broken anchor; the reason is in `done.lanes[].anchor_failed`. `done.lanes` reports `anchor_tries` and `anchor_capped` for each chapter. This applies to every engine, whether a chapter renders in lanes or in order.

## 3.11.50 — 2026-12-10

- **Drama 3 on the PC keeps history takes up to 180 s long (CRU-56).** sglang-omni refuses references over 60 s, and the history takes ride the references. A 73 s anchor take made every later chunk of the chapter fail with `400 reference audio lasts 73.0 s` on owens-pc.

## 3.11.49 — 2026-12-10

- **A Drama 3 load on the PC applies any missing Drama 3 env patch before it starts sglang-omni (CRU-56).** The stall guard already works this way. 3.11.48 refused the PC's first load with `ENV_UNPATCHED: crucible drama3-history`: the env predates the release that added that patch, and nothing applied it.
- **Drama 3 no longer lists the sgl020 env three times on the PC.** It runs in Higgs's sgl020 env, so `every_env` no longer adds it again under Drama 3.

## 3.11.48 — 2026-12-10

- **Drama 3 renders on the PC (CRU-56).** A `tts` job on a Drama 3 voice now runs on a cuda-linux machine, on sglang-omni 0.2.0 in the `tts-higgs-v3-sgl020` env. Before this, the PC refused it.
  - It uses the flags CRU-57 measured: int4 experts, an int4 or int8 dense backbone, the vocoder on the card in windows, and the input embedding in host memory.
  - The render options work as on the Mac: history (none, previous, anchor+previous), lanes with `min_lane_chunks` and `paragraph_start`, sampling, width (sglang's running requests, default 4), and the context floor.
  - `render_options.engine` is `sglang` with source `machine`.
  - sglang-omni takes no seed, so `render_options.seed` is null and says so, and a PC take can't be reproduced.
  - History re-encodes the earlier takes' audio on the server's CPU, and there is no anchor-prefix reuse.
  - A new env patch, `sglang-omni-drama3-history`, lays the chapter's anchor and previous take out as user/assistant voice turns, the layout audio.cpp and MLX use. The worker sends those takes on the request's references, with their text marked.
  - `drama3-zeroshot` gains a cuda-linux arm: `akhaliq/drama-3-int4`, pinned.

## 3.11.46 — 2026-12-10

- **Drama 3 on MLX now feeds a chunk's history (the chapter anchor and the previous take) as the codes those takes were generated from, instead of re-encoding their audio (CRU-67).** Owen compared the two by ear: "F sounds fine to me". The prompt keeps audio.cpp's turn layout.
  - The job skips about 33 s of re-encoding, and its prefill drops from about 100 s to 66 s.
  - Speed, on owens-mac-studio, width 8, D overlay, 48-chunk anchor+previous job: 3.17x realtime before, 3.53x now.
  - `[tts.drama3] history_codes = "reencode"` or `params.history_codes` switches back. `render_options` shows the value and its source.

- **A GPU tracker on every machine: any program can mark the GPU as in use and say who it is (CRU-67).** Owen: "its just a method of keeping track of who's using what and when". A mark blocks nothing.
  - **Marking:** `POST /v1/gpu/marks` takes `{who, why?, pid?, pid_space?, until?}`. `PUT` refreshes a mark, and `DELETE` releases any mark, whoever set it.
  - **Seeing it:** `GET /v1/gpu` shows the marks next to Crucible's own use (resident, claim, update hold, running jobs) and a `free` flag. The same picture is mirrored to `~/.crucible/gpu.json`, and the desktop app shows "Marked in use".
  - **Liveness:** every `[gpu] check_s` (default 30) the server releases marks whose process has exited. On a PC, Windows pids are checked by the Windows host, with no console.
  - **Waiting:** `POST /v1/gpu/waiters` joins a line. The `/v1/gpu/events` websocket pushes `gpu_free` to the head of the line, and mark events to everyone.
  - **CLI:** `crucible gpu`, `crucible gpu mark|release|wait`.

- **A resident zero-shot Drama 3 voice is no longer unloaded because a job asked for a different width or context floor (CRU-68).** Those now run inside the resident engine. Asking for another engine is refused as `voice_options_differ` instead, since a zero-shot voice can only come back through `load-voice` with its clip. The `voice_kind_unsupported` refusal now says how to keep the voice across jobs: open a queue session and run load-voice inside it. Without a session, the end of a job still takes the voice off the card, as it does for every model.

- **A Drama 3 fine-tune on MLX now runs with its overlay's backbone at 8 bits and its tower at bf16 by default (CRU-67).** Owen chose this by ear: "D sounded fine to me. we can keep D for speed". 4 bits sounded rough, and bf16 sounded best.
  - `[tts.drama3] overlay_bits` takes 8, 4, or 16 for bf16, and `overlay_scope` takes `backbone` or `all`.
  - A job overrides either with `params.overlay_bits` and `params.overlay_scope`, so bf16 is one switch away.
  - Speed, on owens-mac-studio, width 8, a 48-chunk anchor+previous job: bf16 2.37x realtime, this default 2.79x, all 8-bit 2.87x.
- **Drama 3 on MLX turns each finished chunk into audio on a second thread, so the other chunks keep generating meanwhile (CRU-67).** With the default overlay, the same job went from 2.79x to 3.23x realtime. Set `DRAMA3_MLX_DECODE_THREAD=0` to turn it off.

- **Drama 3 anchor+previous history renders faster: the chapter's anchor is reused, and a chapter fills the batch in lanes (CRU-65, CRU-66).**
  - **Anchor reuse:** the anchor's codes are encoded once per file. On MLX, the prompt through the anchor turn is prefilled once per chapter and copied for each chunk: same rows, same order.
  - **Lanes:** with a width above 1, each chapter renders its anchor first. The rest splits into contiguous lanes balanced by characters, and each lane renders in order with the anchor plus its own previous take; a lane's first chunk gets the anchor alone. `previous` history never splits a chapter.
  - **Minimum lane length:** `[tts.drama3] min_lane_chunks`, default 3, overridable per job. Lanes of 4 are preferred where they still fill the width (Owen: "3-4 chunks is fine").
  - **Paragraph starts:** a chunk may carry `paragraph_start: true` (BookForge marks it). A seam then moves to a paragraph start that lies within a third of a lane's share of the balanced cut and keeps the minimum lane length.
  - **Report:** `done.lanes` gives each chapter's anchor, lanes and seams (`{at, paragraph_start}`), and `render_options` gives `min_lane_chunks`.

## 3.11.29 — 2026-12-09

- **Drama 3 renders with anchor+previous history by default, and fine-tunes pack toward 400 characters under a cap of 500 (CRU-63).** Owen, 2026-12-09, replacing decision #585: "overall better prosody. i think this is the right configuration for drama. anchor+history enabled, chunks about 300 - 500 chars each". The history default is still a setting (`[tts.drama3] history`), and a job can send `none` or `previous`. `crucible voices install-fused` writes `target_chars` 400 and `max_chars` 500 unless the export or a flag says otherwise. Each chunk's context is sized to cover the anchor, the previous take and the chunk.

## 3.11.27 — 2026-12-09

- **Every Drama 3 render setting is now a machine default you can change through Crucible, and a tts job can override each one (CRU-63).** Owen: "if they arent activated, it just renders without either".
  - **Machine defaults:** set in `[tts.drama3]`, changed with `PUT /v1/settings/tts/drama3`, each with a note.
    - `serving_env`: the engine. `"mlx"`, or unset for audio.cpp.
    - `max_num_seqs`: the MLX batch width, 1 to 16, whichever engine is the default.
    - `context_length`: a floor.
    - `history`: none by default.
    - `temperature`, `top_p`, `top_k`, with a `sampling_note`.
  - **Job overrides:** `params.engine` (`mlx` | `audiocpp`), `params.width`, `params.context_length`, `params.history` and `params.sampling`. `done.render_options` reports each value and its source: job, setting, voice or default. A resident voice started on another engine, width or context floor is reloaded first.
  - **History is off unless a job or the machine turns it on.** A voice's manifest no longer sets it, `install-fused` stops writing it, and /v1/voices lists the `history_modes` a voice takes.
  - **Context is sized per chunk.** The context covers the history's audio and text, the chunk and its frame cap. audio.cpp restarts its server larger only when a chunk needs more than it runs; MLX has no fixed context. Only memory limits it, so a 1,483-character chunk or anchor history no longer needs a config edit.
  - **top_k differs by engine.** On mlx it caps the main token, and the codebook heads take min(top_k, 30). On audiocpp one top_k caps both. 4097 is every main-token candidate.

## 3.11.26 — 2026-12-08

- **Drama 3 no longer trims long interior pauses unless its voice asks (CRU-63).** The 1.5 s interior-pause cap is a Higgs protection, and Owen's ruling is that none run on Drama 3 until tests show they help. A Drama 3 voice turns it back on with `[voice] pause_cap_s = <seconds>`. Higgs keeps `NARRATOR_MAX_INTERIOR_PAUSE_S` (1.5 s) as before.

## 3.11.25 — 2026-12-08

- **`crucible voices install-fused --target-chars` replaces a band an earlier install left (CRU-62).** A voice packs to a band or to a target, never both, so re-installing deathstalker-drama3 with `--target-chars 550` was refused while its manifest kept the old 300–1000 band. Now the target replaces the carried band and says so. A band the export's own voice.json states, stated together with a target, is still refused.

## 3.11.24 — 2026-12-08

- **Drama 3 renders with history: each chunk is generated with its chapter's previous accepted take, text and audio (CRU-62, decision #585).**
  - **The job:** a tts chunk takes `chapter`, and a job takes `history`: `none`, `previous` or `anchor+previous`. Within a chapter the chunks render in order; history never crosses a chapter. `previous` resumes a chapter part-way: its last accepted take, as text plus an input file (an upload or a held artifact). The `done` event names the history used.
  - **The voice:** `[voice] history` is the default a job uses when it states none, and /v1/voices shows it with `target_chars`. `crucible voices install-fused` writes history `previous` (or `--history`), `--target-chars`, and `--max-chars` with `--max-chars-basis`. A re-install keeps the cap, the pace and the history the voice already states. A local manifest may now state `max_chars_basis` (measured or placeholder).
  - **audio.cpp:** earlier takes go in as `options.previous_takes`, a JSON string (a top-level `previous_takes` is ignored). A voice with history starts its server at a context of at least 6144.
  - **Not tied to Higgs:** `[voice] pace_guard = "log"` lets a Drama 3 voice render one take per chunk at its own sampling, with no retakes and no take-ladder rungs, and only log its pace. The default is unchanged (`retake`).
  - **MLX:** each row's prompt carries its earlier takes the way audio.cpp lays them (each take's audio re-encoded by the codec, as a user/assistant turn). Up to `max_num_seqs` chapters render side by side, each in order. A fine-tune voice on MLX is now refused by name when its overlay is missing. Before, it silently rendered the base model's voice.

## 3.11.22 — 2026-12-08

- **`crucible install tts --narrator-engine drama3-mlx` works on a Mac: Crucible pins Python 3.12 for mlx-darwin (CRU-60).** The batched Drama 3 env is built on 3.12, the version its mlx-audio 0.6.8 pins were proven on; 3.11 refused it with `interpreter_not_pinned`.

## 3.11.20 — 2026-12-08

- **Drama 3 can run batched on the Mac through MLX, several lines per forward pass (CRU-60). The default is unchanged: audio.cpp.** `[tts.drama3] serving_env = "mlx"` runs Drama 3 inside the narrator worker through mlx-audio 0.6.8's fish_drama3 model, in its own env (`tts-drama3-mlx`, so Higgs and Orpheus keep mlx-audio 0.4.8). Its weights are mlx-community/fish-audio-drama-3-4bit, pinned; `crucible install tts --narrator-engine drama3-mlx` builds the env and pulls them. On this backend `max_num_seqs` (1 to 16) is the batch width. Rows join a running batch and retire on their own, and each is decoded with the fp32 codec the moment it ends. At width 1 the tokens and audio match mlx-audio's single-sequence `generate` exactly for a fixed seed. On owens-mac-studio, 16 lines of ~130 characters gave 1.57x realtime at width 1 (audio.cpp on the same lines: 1.52x), 2.39x at width 2, 3.25x at width 4 and 4.28x at width 8, with peak memory 26.4 to 27.0 GiB. The deathstalker-drama3 2100 fine-tune rendered chapter 8 (9 chunks of 341 to 742 characters) at width 4 at 2.05x, 28.7 GiB peak, and Crucible's ASR heard 996 of 996 words, with spelling-only differences. A fused fine-tune's bf16 overlay is laid over the MLX base at load: `install-fused` now keeps `overlay.safetensors` beside the fused GGUF, and the voices document names it.

## 3.11.14 — 2026-12-08

- **Drama 3 is configured like Higgs, so an app renders it by changing the voice id (CRU-59).** A Mac now has a `[tts.drama3]` table (`crucible init` writes it; the first `PUT /v1/settings/tts/drama3` starts it on a Mac without one) with `memory_bytes_estimate`, `max_num_seqs` (fixed at 1: audio.cpp serves one session) and `context_length` (4096 frames, passed to the server). `mem_fraction` and `serving_env` are refused for Drama 3. The table sizes the engine's own voices; a box with none keeps the numbers the voice states. A fused fine-tune's `voice.json` `band_chars` (`[min, max]`) becomes its `pace` safe band, and a fine-tune whose status is not `test` installs as an ordinary listed voice. A new guide, `GET /v1/prompting/drama3.md`, linked from `load-voice`, `tts` and `/v1/tts/stream`, says what is the same as Higgs and what differs: 44.1 kHz, `needs_reference`, no batching, no stall guard, tags and `<|speaker:N|>`.

- **Drama 3 int4 on the PC can run its vocoder on the card, at about 9x realtime across 4 streams instead of about 1x (CRU-57).** A new env patch for sglang-omni 0.2.0, `sglang-omni-drama3-windowed-vocoder`, decodes the codec in small windows. The codebooks and the codec's transformer run over the whole clip. The conv half runs in windows with 16 frames of left context, matching a whole-clip decode to float rounding. It is off unless `--vocoder.factory.decode_window_frames` is set. Measured with the vocoder in the engine's process, fp32, at engine fraction 0.865: 3.7x, 5.7x and 9.2x realtime at widths 1, 2 and 4, at least 0.78 GB free, no spill. Crucible's drama3 backend doesn't use it yet. A bf16 fused fine-tune leaves no room for it, so those keep the CPU vocoder. A fused fine-tune with int8 GPTQ dense (`dense.bits = 8`, no patch needed) does fit: with the vocoder's conv half on the card it measured 3.0x, 4.5x and 6.1x realtime at widths 1, 2 and 4, with at least 1.07 GB free.

- **`crucible voices install-fused` accepts a relative export path (CRU-54).** The installed `crucible` command changes to the Crucible home before it starts, so a relative path was read from there. It is now read from the directory you ran it in. If the export still isn't found, the error asks for an absolute path.

## 3.11.11 — 2026-12-08

- **A job can name a test voice again (CRU-54).** In 3.11.10 a load-voice job naming a `test = true` voice was refused with `unknown_model`: the list a job's model is checked against had dropped test voices along with the app-facing lists. That list keeps them now. The catalog, the capability candidates and /v1/voices still never offer them.

## 3.11.10 — 2026-12-08

- **Fused Drama 3 fine-tunes install on the Mac with `crucible voices install-fused <export> --id <id>` (CRU-54).**
  - **What it builds:** the voice's GGUF is the pulled `drama3-zeroshot` base with the export's tensors swapped in by name at F16. Every other tensor is copied byte for byte. The result is cached under `voices/_fused/` by base revision and overlay sha256.
  - **Refused by name:** a different base, an overlay that does not match its sha256, and a RAS or prompt other than the ones audio.cpp compiles in. A top_k above 30 is flagged, not refused.
  - **Test exports:** an export marked `status: test` installs as a test voice (`test = true`). It loads when a job names it, but it never appears in the catalog, the capability candidates (so it is never the automatic pick), or the /v1/voices and /v1/models lists.
- **`drama3-zeroshot` now declares 32 GB, down from 40.** That is Crucible's measured 28.5 GiB plus margin.
- **The Mac's audio.cpp install now includes the Drama 3 converter, patched with `--dense-type {f16,q8_0}` (CRU-54).** It is placed beside its model spec under `tools/audiocpp/`. With `--dense-type f16` the dense backbone matrices stay unquantized, which a fused fine-tune's base needs. The patch is recorded against upstream v0.9.7's file and refuses to apply to any other version of it. An install from before this places the converter on its next run.

## 3.11.8 — 2026-12-08

- **On a Mac, measuring a Drama 3 voice now counts its audio.cpp server, and its build is named correctly (CRU-54).** Crucible reads a narrator's process group with `ps` on macOS, which has no /proc. Before, only the narrator process itself was counted, which missed the ~37 GB server. The same lookup lets a Mac stop wait for anything left in the group. A measurement's build now names the audio.cpp pin instead of mlx-audio.
- **Drama 3 renders about 10 % faster on the Mac (CRU-54).** audio.cpp now samples on the GPU. Six chunks measured 0.707 → 0.635 of real time, with byte-identical audio.
- **Fish Audio Drama 3 int4 fits on the PC's 3090 Ti (CRU-55).** A new env patch for sglang-omni 0.2.0, `sglang-omni-drama3-host-embed`, keeps Drama 3's 0.96 GiB input embedding table in host memory and only its 4097 candidate rows on the card. Outputs are unchanged. The other half is flags: `--preprocessing.factory.device cpu --vocoder.factory.device cpu` put those stages on the CPU, which `--*.gpu none` alone never did. Crucible doesn't serve Drama 3 on the PC yet.
  - **Vocoder:** a second patch, `sglang-omni-drama3-decode-only-vocoder`, keeps only the decode half of the codec in the vocoder stage: 704 MiB instead of 1.87 GB, with bit-identical output. An fp32 vocoder still doesn't fit on the card, so on the PC it stays on the CPU, at about 1x realtime across all streams together.

## 3.11.2 — 2026-12-08

- **Fish Audio Drama 3 is a narrator engine on the Mac (CRU-54).** A new voice, `drama3-zeroshot`, clones from a reference clip in the request, like Higgs's `zeroshot`. It runs in audio.cpp's server, which `crucible install tts` and `crucible env tools` now place on the Mac, and it uses Higgs's retake ladder, batch stream and pause cap.
  - **Weights:** a pull fetches only the one 25.6 GB GGUF it runs from Jmica/Drama-3-GGUF. A voice block's new `files` key names that file.
  - **On the PC:** the voice list, a load and `crucible install tts --narrator-engine drama3` all say that Drama 3 is not available on this PC yet, and why.
  - **Measuring:** `crucible measure` can now measure a zero-shot voice, using a synthetic espeak-ng reference that ships with Crucible.
  - **Automatic pick:** the automatic tts pick never chooses a voice that needs a reference clip. Without this, the 40 GB Drama 3 row would have become the Mac's default voice.

- **Higgs can be served from sglang-omni 0.2.0, behind a setting that is off (CRU-53).** Nothing changes until `[tts.higgs-v3] serving_env = "sgl020"` (with a `serving_env_note`) is set: Higgs stays on its 0.1.4 env.
  - **The env:** `crucible install tts --narrator-engine higgs-v3-sgl020` builds `tts-higgs-v3-sgl020` from the new `sgl020-cuda-linux` recipe, the engine the Fish models run on. Its CUDA compiler is pinned to the runtime's 13.0, without which flashinfer cannot build its kernels on a 3090 Ti.
  - **The stall guard:** a v3 edition of the guard for 0.2.0's code, picked by the installed version; 0.2.0 has no stall handling of its own. The 0.1.4 env keeps v2, byte for byte.
  - **S2-Pro on a 3090 Ti:** an env patch lets 0.2.0 start Fish Audio S2-Pro on an SM86 card, which it refuses by default.

## 3.10.5 — 2026-12-07

- **Nothing Crucible starts on a PC opens a console window (CRU-51).** Console windows had been taking the focus away from whatever was in front, a game included.
  - **Update now:** it used to start `powershell.exe` from WSL, and Windows gives such a program a console window of its own. It now starts the Windows host's own `pythonw.exe`, which has no console, and that starts the update helper with `CREATE_NO_WINDOW`. The helper's progress window still shows.
  - **How the guest finds it:** the Windows host writes the path to its `pythonw.exe` into the guest at every start (`host-installation.json`). A guest without that file, because its host is older, falls back to the old launch and logs that it did.
  - **Repair:** the window's Repair button also runs without a console now.

## 3.10.4 — 2026-12-07

- **The side lane counts a voice the running job loaded itself (CRU-48).** Once the voice has finished loading and its engine has taken its memory, an RVC or transcription job can run beside that job. Before, only a voice that was already loaded when the job started counted. Separately, nothing runs beside the lane's job while an app holds an open queue session.

## 3.10.3 — 2026-12-07

- **A Mac now measures RVC and transcription workers (CRU-48).** These workers are never resident, so their memory was never read, and the measurement came back empty. On a Mac the figure is now how far available memory fell while the job ran.

## 3.10.2 — 2026-12-07

- **The per-process allowance is measured on a Mac too (CRU-48).** An empty RVC worker now starts PyTorch on Metal, which is how RVC and transcription workers run there. Before, it tried MLX in an env that has none, so the measurement failed.
- **`crucible card` says 0.00 GB when nothing is counted**, instead of "not measured".

## 3.10.1 — 2026-12-07

- **What is on the card, and what each part counts for (CRU-48, step C).**
  - `GET /v1/activity` has a `budget`. It counts the resident model, every running job (on the lane or beside it) at its peak measured here, and the per-process allowance against the card's room.
  - The window's Activity page shows the same under Memory ("On the card", "Two jobs at once").
  - The new `crucible card` command prints it.
- **Measuring an RVC voice asks for the input's sample rate**, because Opus can't hold the 40 kHz some voices write (448e40e0).

## 3.9.0 — 2026-12-07

- **Two jobs can run at once when they fit (CRU-48, step B).** An RVC or ASR job can now run beside the job already running instead of waiting for it. Owen, 2026-12-07: "if the user wants to load two models at once, and theyll both fit at the same time, they should be able to".
  - **When it runs beside:** both jobs have a peak measured on this machine, what is free on the card leaves room for that peak plus one per-process allowance, and the GPU hasn't been near 100% busy in the last few seconds. Otherwise the job waits its turn, as before.
  - **Unmeasured jobs:** a job with no measured peak never runs beside another.
  - **The allowance** is measured, not guessed: `measure` with `kind` `allowance` starts an empty GPU worker and records what it took.
  - **RVC voices** can now be measured (`kind` `rvc`).
  - **Seeing it:** `/v1/activity` shows the side lane under `slots.side` and both jobs under `running`.
  - **Turning it off:** `[jobs] side_lane = false`.

## 3.8.6 — 2026-12-07

- **`release-update.sh` ends by naming the machines that now offer Update now**, and the release each runs. It no longer says a machine will offer one when it already runs the release.

## 3.8.5 — 2026-12-07

- **On a PC the "Updating Crucible" window now shows.** Windows hid it because its helper starts hidden; it now appears on top without taking the keyboard.
- **After an update on a PC, Crucible's window opens again by itself** if it was open, and says "Crucible is updated to X". Before, it stayed closed until it was started by hand.
- **The left-hand menu's button reads "Check for updates" or "Update now"**, on one line, centred, in the menu's own font. The version and what's new are in the question it opens.
- **On a PC the update log now says how an update ended (CRU-47).** It used to stop at `started`.
  - The new version writes `finished` once, when it first starts.
  - A failed install writes `failed`, with the installer's exit code and the end of its output.

## 3.8.3 — 2026-12-07

- **Check for updates and Update are real buttons**, rounded and as wide as the left-hand menu, with their words wrapped to fit. On the Mac the words no longer spill out of the menu.

## 3.8.2 — 2026-12-07

- **The apps catalog lists Foundry**, so Foundry's own Update now button can find its releases. The catalog is the shared list at owenmorgan.com that Crucible, BookForge, Briefcase, Content Studio and Foundry all read.

## 3.8.0 — 2026-12-07

- **"Check for updates" is always in the left-hand menu.** Crucible runs all the time, so you ask instead of waiting for a restart. A newer release goes straight to the Update now question; otherwise it says this is the newest. When an update is found, the button turns into the pulsing "Update to X".

- **updatekit reads the catalog as app-updater does, and downloads like it (CRU-43).**
  - **Catalog:** a home may say its `kind` (`github`, `gitea` or `static`), and an app may list its own `homes` in order. A static home is a `releases.json` on any web server, and its download addresses may be relative to it. The checker notes an unknown kind or home and never refuses a catalog over them.
  - **Downloads:** they go through a `.part` file. Only 30 s of silence ends an attempt; the whole body has no time limit. A retry resumes with `Range`, but only when the 206 starts exactly where the file stopped. 5xx, 429 and broken connections are retried within a budget.
  - **Checksums:** a mismatch says whether the bytes arrived wrong or were stored wrong, and gets one fresh download before the refusal names both hashes.
  - **Release lists:** they ask for 10 releases and are sent with their ETag, so an unchanged list is answered 304 from the kept copy. A check names the newest release it skipped, and why (`skipped`).
  - **Crucible:** it checks for updates at start and when asked, and no longer every six hours (Owen: "check at every start and when asked, never on a timer"). It clears old downloads at start. An update whose release is the version now running reads as finished, whatever its log says.
  - **Publishing the catalog:** it copies to a temporary name and moves the file into place, and its read-back waits up to 90 s, failing with a plain sentence rather than a traceback.
- **Crucible now shows that it is updating, and says so when it is done (CRU-46).** Owen, 2026-12-07: "can we give the user a progress bar or some other indication that its doing something".
  - **PC:** a small window says "Updating Crucible to X. It reopens by itself." with a moving bar, from the click until the new version answers. A failed install shows its reason in that window.
  - **Mac:** a notification when the update starts and another when it ends.
  - **Opening Crucible mid-update:** the window says "Crucible is updating to X and reopens by itself" instead of starting.
  - **After an update the person pressed:** the window comes to the front once with "Crucible is updated to X" and what's new. Nothing comes forward when nobody pressed anything.
  - **The release cut:** it removes the sdist's staging folder that Windows sometimes left in the repo root, which made the next cut refuse a dirty tree.

## 3.5.4 — 2026-12-07

- **A measurement that is running when Update when done is chosen now finishes (CRU-45).** A task's own later steps (loading the model, running its job) came back through Crucible's doors and were refused under the waiting update's hold, so the task failed. Each running task now holds a secret that its own steps send back, and only those steps pass the hold. Another app on the same machine still waits with `503 server_updating`.

## 3.5.3 — 2026-12-07

- **The Mac window scrolls with the trackpad again.** Two-finger scrolling did nothing, because the Mac sends it as a different kind of event from a mouse wheel. Wheel scrolling on both machines now moves the same distance per notch.

## 3.5.2 — 2026-12-07

- **A cancelled measurement no longer leaves its voice, image or music model on the card (CRU-33).** A cancel or refusal after the model loaded, but before its job ran, now sends the kind's unload job. On owens-pc, a cancelled sigma run had left 17.5 GB resident and unclaimed.
- **Update now waits for the work to finish instead of refusing (CRU-45).** On a busy server the window asks "Crucible is busy with <the work>. Update when it finishes?", with the buttons Update when done and Not now.
  - Choosing Update when done sends `POST /v1/update/install` with `{"when": "idle"}`. Crucible then takes no new work (apps wait under the updating hold), lets the work already running finish, and starts the install by itself.
  - Nothing is stopped or cancelled.
  - The sidebar button reads "Updating after this job". Pressing it offers to cancel, which is `DELETE /v1/update/install`.
  - `GET /v1/update` shows `pending`. The update log records `waiting` and `waited`.
  - Owen, 2026-12-07: "we dont want it to force quit to update and kill jobs. maybe we can queue the update to start after the last job finishes?"

- **The Update now question is Crucible's own dialog**, in its light or dark theme: what's new in a few plain bullet points, that Crucible restarts by itself, and on a PC that Windows and WSL update together. No install commands or markdown. If Crucible is busy with a job, it says so instead of doing nothing.

## 3.3.2 — 2026-12-07

- **ship.sh ends by naming the one next step**, `./scripts/release-update.sh --release X`, instead of the separate deploy, promote and app re-pin commands.

## 3.3.1 — 2026-12-07

- **Update now no longer freezes the window.** Clicking it hung the Crucible window ("not responding") before its question appeared; the question now comes up and the update starts on Yes.

## 3.3.0 — 2026-12-07

- **Measuring now covers transcribers, embedding models and rerank models, and voice, music and image rows go stale when their engine changes (CRU-33).**
  - A transcriber (`kind` `asr`) gets a 20-second clip of speech and then a fixed minute. Both clips ship with Crucible. The speed figure is the real-time factor, and it includes the worker starting the model.
  - An embedding or rerank model is loaded and given a batch of 16 passages, then 64, through `/v1/embed` or `/v1/rerank`. The speed figure is items per second.
  - Every such run records the build of the engine it ran under. For a model a chat engine serves, that is the pinned llama.cpp or vLLM; otherwise it is the engine's env recipe. Once Crucible places a different build, the row in `GET /v1/measurements`, on the Measurements page and in `crucible measure` is marked stale, with the reason.
  - `crucible measure --kind` takes `asr`, `embed` and `rerank`.

## 3.2.1 — 2026-12-07

- **Update now appears as soon as you open Crucible.** The window asks for a newer release when it opens and each time it is shown again, instead of waiting for the server's 6-hour check. It never checks on a timer of its own.
- **One command releases Crucible:** `./scripts/release-update.sh` cuts the release, installs it on this machine, promotes it, and checks that it is the latest; every other machine then offers it with Update now.

## 3.1.0 — 2026-12-07

- **Measuring this machine can download the models it needs (CRU-31).** The Measurements panel has a "download what's needed" tick box, and `crucible measure --climb` has `--download`; both are off by default. With it, the climb also takes models this machine does not have, and pulls each into Crucible's model store when it reaches it. The question asked first says how many models it may download, about how many GB, and roughly how long at 40 MB/s. Without it the climb is unchanged. The task's `only` narrows a climb to the model ids it names.

## 3.0.0 — 2026-12-07

- **Crucible is 3.0.0, and from here its version is computed from its commits (CRU-44).** It is `<major>.<features>.<fixes>`, the scheme BookForge, Content Studio and Briefcase use. A commit whose subject starts `feat:` raises the middle number and zeroes the last; any other commit raises the last. The major moves only when Owen says so. `./scripts/ship.sh` with no argument cuts the computed version, and `python scripts/bump.py --from-commits` prints it. Owen, 2026-12-07: "i dont change the numbers by hand. they should be updated automatically based on whether its a feature or a bug fix".

## 2.0.80 — 2026-12-07

- **A voice that has never served on this machine is weighed at what its engine really took serving (CRU-35).** On owens-pc every Higgs voice declares 19e9 at its serving width of 12. sigma took 22.4e9 serving a batch there. A measuring run, which renders one chunk at a time, took 17.4 GiB. So a voice that had never served was weighed 3.4 GB light on a 24 GB card. Now every voice of an engine is sized by the most any of them took serving here (the card, or a Mac's one pool), or by a measuring run's figure if that is larger. It is never sized below the config's figure. `/v1/voices`, the fit and the measuring climb all read it.

## 2.0.79 — 2026-12-07

- After Update now, `GET /v1/update` reads an update as finished once its release is the version running. On a PC the runner that logged it goes down with the old server. The Windows installer now starts in `%TEMP%`, not in the WSL path, which Windows' cmd cannot use as its directory.

## 2.0.78 — 2026-12-07

- `GET /v1/update` also says, in `said`, what the last check found in words: for example, that no release yet carries this machine's installer and SHA256SUMS.

## 2.0.77 — 2026-12-07

- **"Update now" (CRU-38).** Owen, 2026-12-07: "push a release to github, pull up the crucible ui on mac and windows, see an update now button, hit it, and itll update crucible on pc and wsl if im on pc or on mac if im on mac".
  - When a newer release is out, the desktop app's left sidebar shows "Update to X.Y.Z", pulsing in Crucible's ember at the MW3 launcher's 2 s pace. The operator page's Status panel shows the same button, with a steady colour for reduced motion.
  - A click shows the releases' notes and asks. Then `POST /v1/update/install` takes the updating hold, or refuses and names what is working.
  - It downloads the release's installer, checks it against SHA256SUMS and starts it detached: on a PC the Windows install as a hidden Windows process, which also updates WSL; on a Mac `install.sh`. Crucible restarts through its service.
  - The page follows `GET /v1/update`'s `install` and reconnects on the new version. A failure shows why, with the installer's own output, and the server takes work again at once.

- **Crucible says when a newer release is out (CRU-37).** It checks the apps catalog at start, every six hours, and on demand: the Status panel's "Check for updates", or `POST /v1/update/check`. It sends nothing that names the machine. `GET /v1/update` (`crucible api update`) gives `current`, `latest`, `available`, each newer release's notes, `checked_at` and `error`. A failed check is retried quietly and says why. A server running from a git checkout says so and offers nothing. On a PC the Windows installer is what is checked for, since the Windows install also updates WSL. The catalog addresses can be set in config.toml under `[update] catalogs`. updatekit now rides in Crucible's wheel.

## 2.0.76 — 2026-12-07

- **updatekit: one update library for Owen's Python apps (CRU-40).** Owen, 2026-12-07: "just write an update library that can be shared between python apps".
  - It lives in `updatekit/`, self-contained and standard library only, with no Crucible imports.
  - It reads the apps catalog, `catalog/apps.json`, to be published at `https://owenmorgan.com/apps/catalog.json`. BookForge's updater reads the same file. It finds the newest full release carrying this platform's file and `SHA256SUMS`, downloads the file, and refuses it unless it matches `SHA256SUMS`.
  - It runs the install in a detached process with the app's own hooks, logging `started`, `finished` or `failed`.
  - Adding an app is one catalog entry (docs/catalog.md). `python -m updatekit catalog check` checks the file, and `python catalog/publish.py` publishes it.
- Every release now carries `SHA256SUMS`, listing every other asset. Promoting a release checks that it lists them all and that its wheel line is right.

## 2.0.75 — 2026-12-07

- The measuring watchdog decides that an engine is held at its memory cap from the engine's own memory (everything but its page cache), not from the cgroup's total. A throttled engine sits just under its cap and so was seen late.

## 2.0.74 — 2026-12-07

- The measuring watchdog stops an engine that the kernel has held above its memory cap for 3 s. On owens-pc, vLLM sat throttled at a 3 GiB cap for two and a half minutes while its own count stayed under the watchdog's cap. Cache being reclaimed never keeps an engine above its cap, so a large model's load is not stopped for it.

## 2.0.73 — 2026-12-07

- **A measuring run's memory cap slows an engine instead of killing it (CRU-41).** Owen, 2026-12-07: "i want to find a way to measure without that risk ultimately". The risk is a SIGKILL of a process holding CUDA under WSL.
  - On Linux the cap is now the engine cgroup's `memory.high` at the watchdog's cap. Past it the kernel reclaims cache, then throttles the engine, and never kills it. `memory.max` is unset and swap is 0.
  - When the watchdog sees the engine over its cap, it lifts the throttle and sends SIGTERM, so the engine shuts itself down unhindered. Every stop stays SIGTERM, never SIGKILL.

## 2.0.72 — 2026-12-07

- Fixed: the first capped measuring run after a server restart could start its engine without its hard memory cap (`[Errno 16] Device or resource busy`). A process the server had just started was still in the service's own cgroup; it is now moved and the controller set again.

## 2.0.71 — 2026-12-07

- **An engine whose main process dies no longer leaves the rest of it holding the card (CRU-42).** On owens-pc, a memory-cap kill took vLLM's API server and left its EngineCore running with 10.5 GB of the card while Crucible showed nothing loaded.
  - Stopping an engine or a worker whose main process has already gone now sends SIGTERM to the rest of its process group, resending until they end (never SIGKILL). It then waits for the card's memory to show free.
  - Processes the service started that no longer lead back to the server appear in `GET /v1/activity` as `orphans`. `crucible doctor` reports them as `orphan_engine`, naming the `kill` to run.

## 2.0.70 — 2026-12-07

- `crucible measure --hard-cap-bytes N` (`hard_cap_bytes` on the task) sets the kernel's hard cap on the engine by itself. It is for testing the cap (CRU-26): with the watchdog's cap set high, the cgroup's own out-of-memory kill is what stops the engine.

- A Mac's llama-server is named in embedding and rerank fingerprints by its Metal build (`llama-server-b13002-metal`). Before, it was named by the Windows release (CRU-29). No stored vector changes: a Mac embeds and reranks on mlx-lm, and the PC and Windows names are unchanged.

## 2.0.69 — 2026-12-07

- A Mac now says whether its server is the one launchd runs: launchd marks its agent's server with `XPC_SERVICE_NAME=com.crucible.serve`. So `crucible doctor` and an upgrade find a server started outside the agent on a Mac too.
- When a deploy finds a server outside its service on a machine that already runs the release, it now says what to run: `crucible local stop`, then `crucible local start`. Nothing is installed inside a machine that is already current, so nothing there could end the stray.

## 2.0.68 — 2026-12-07

- **A Crucible server started outside its service no longer blocks upgrades silently (CRU-30).** Found on owens-pc, 2026-12-06: a `crucible serve` started by hand held port 7100, the service exited on start, and every upgrade failed to stop the server through the service. Two releases waited an hour.
  - `GET /v1/ping` now says the serving process's `pid` and whether its service runs it (`supervised`).
  - `crucible doctor` reports `stray_server`: "a Crucible server is running outside its service (pid N, started by hand?)".
  - `scripts/deploy.sh` says so before installing. After an install that still finds one, it fails at once instead of waiting.
  - An upgrade (`crucible local shutdown`) ends such a server with SIGTERM when nothing is loaded or running on it, never SIGKILL, so the service can take the port back. If the server is busy, the upgrade refuses and says why.
  - A Mac does not answer `supervised` yet.

## 2.0.67 — 2026-12-07

- Fixed: a voice measured on a machine at more than its voices state now reaches `GET /v1/voices` and the fit check for every voice of its engine, packaged and pinned alike. On 2.0.66 the measured size was added in a way that the pinned voices' own check refused (a measured basis carries no estimate note), so those voices dropped out of `/v1/voices`. The packaged ones never saw the measured size at all.

## 2.0.66 — 2026-12-07

- **A voice is sized by what it was measured to take on this machine, when that is more than the config says (CRU-34).** On owens-mac-studio a Higgs voice took 16.2 GiB, where the config declared 11.3 GiB for every one. Once a voice of an engine has been measured here (`crucible measure --kind tts`), every voice of that engine is sized by that reading: its card, the fit check and the climb's ranking. The basis says `measured` and the note names the voice. A smaller reading never lowers the figure, because a measuring run renders one chunk at a time and the server batches several.
- In the Measurements table, a model is inferred to fit only from one of its own engine. Before, YuE2 on the Mac was inferred from Stable Audio. Each voice, music and image measurement now records its engine.

## 2.0.65 — 2026-12-07

- Within voices, images and music, a model whose manifest states no more memory than one that was measured to fit is now inferred to fit. Before, the seven Higgs voices, which all state 17.7 GiB, were compared with the 17.3 GiB that sigma really took, so none was inferred.

## 2.0.64 — 2026-12-07

- **Voices, image models and music are climbed and inferred like chat models (CRU-32).** In the Measurements panel each kind has its own "Measure these" button, which says how long it takes and asks first; `crucible measure --climb --kind tts|image|audio` and `{"type": "measure-climb", "kind": ...}` do the same. The kind's installed models are ranked by what their manifests say they need. The climb starts at the largest that fits what is free and goes up while each fits with room to spare, or down while each does not, measuring each at its two sizes. Every model of the same kind that needs no more than the largest one that fit took is then marked fits (inferred), naming that model.

## 2.0.63 — 2026-12-07

- **A measuring run's engine starts under a hard memory cap (CRU-26).** Owen, 2026-12-06: "installing wsl requires admin access anyway, right? if the user cant install wsl because they dont have admin access then theyll have to use it on windows and well have to find a more careful way about doing it".
  - **Linux and WSL:** the service unit now says `Delegate=yes`, so the service's own cgroup belongs to the user it runs as. The WSL setup and every upgrade write the unit with root, and nothing needs root afterwards. A measuring run starts its engine in its own child cgroup with `memory.max` and no swap. The first such run moves the server into a `server` leaf, as cgroup v2 requires, so its cgroup then reads `/system.slice/crucible.service/server`.
  - **Windows (llama-windows, no admin needed):** the engine goes into a Job Object with a job memory limit. The system refuses an allocation past it, so the engine fails instead of being killed.
  - **The watchdog still acts first:** the cap sits 1 GiB above the watchdog's, so the watchdog's SIGTERM always comes first. A cgroup's out-of-memory kill is a SIGKILL, and it has not been shown that SIGKILLing a CUDA engine under WSL leaves the VM well, so the cap is the second layer.

## 2.0.62 — 2026-12-07

- **Measuring covers voices, music and image models (CRU-28).** Owen, 2026-12-06: "we need to figure out how to do that for the higgs voice models too. and yue2, and the image generators". `crucible measure --kind tts|image|audio <id>` (or `"kind"` on the measure task, or the Measure button on its row in the Measurements panel) loads the model through its own load job. It then runs one representative job at two sizes, with the guards on:
  - a voice speaks one sentence, then a short paragraph, one chunk at a time;
  - an image model makes a 768x768 image, then a 1024x1024 one;
  - Stable Audio makes 10 s, then 30 s;
  - YuE2 sings one verse, then a verse and a chorus.

  It records the memory each size took, what one more second or megapixel costs (or that it costs nothing measurable), the load and job times, and the speed: the real-time factor for speech and music (seconds of work for each second of audio, timed with the model already loaded), and seconds per image for pictures. These go in `measurements.json` and `GET /v1/measurements` (`other_rows`). If a guard stops the larger size, the smaller size is kept.

## 2.0.61 — 2026-12-07

- The Measurements table shows a model whose load the card's arithmetic refused in the last climb as "computed not to fit", not as untested.

## 2.0.60 — 2026-12-07

- When Crucible refuses a measuring load because the card can't afford its context (`context_over_limit`, `insufficient_kv_cache`), the refusal is now reported by its code. Measuring this machine counts it as computed not to fit and steps down to the next model. Before, it showed as a bare HTTP 400 and stopped the climb.

## 2.0.59 — 2026-12-07

- Measuring this machine skips embedding and reranking models, which answer no chat. They still show in the Measurements table, and can be marked fits (inferred).

## 2.0.58 — 2026-12-07

- **Measure this machine: a Measurements panel in Crucible's page, and `crucible measure --climb` (CRU-27).** Owen, 2026-12-06: "there should be a testing mode that the user consents to and says basically 'yes, now is a fine time to test'", and "anything under the biggest model we measure is guaranteed to fit". The panel shows each model and form on this backend with what it is computed to need and its status: fits (measured here), does not fit (a guard stopped it), fits (inferred), or untested. A fits (inferred) model needs no more than the largest measured fit took, and the row names that model. Measured rows also show memory, largest context, speeds, recall and the cache read from disk, with the date, engine build, driver and weights. "Measure this machine" first says how long the card will be busy and asks. Then it measures the installed models one at a time at their served context. It starts with the largest that Crucible's arithmetic says fits and goes up while each fits with room to spare (the margin, 10 % by default), or down while each does not fit. Stop ends the model in hand and keeps every result. `POST /v1/tasks {"type": "measure-climb", "consent": true}` does the same and is refused without `consent`; `GET /v1/measurements` returns the table. Each measurement now also records the OS and GPU driver. A new driver or a changed weights revision marks it stale, as a new engine build does, and the panel offers to measure it again.

## 2.0.57 — 2026-12-07

- **`crucible measure` separates what a model must hold from cache it can give back (CRU-25).** A model's host memory on Linux is now its anonymous and shared memory (`Pss_Anon` + `Pss_Shmem`), without the file pages the kernel drops and reads back. This counts for its footprint, the fit check and the measuring guard's cap. Before, Qwen4's load counted 14.5 GB of file pages while llama.cpp read the GGUF through its mapping to fill the card, close to tripping the cap. Each measurement also keeps `cache_bytes` (file pages resident after the chat) and `mapped_bytes` (how much of its weight files the engine keeps mapped and reads from disk as needed: the page cache it benefits from). Both are shown in `card.measured_memory`, and neither counts as required. Qwen4's engram reads about 11.2 GiB here. A Mac's footprint already leaves file pages out, so it records neither; Windows still counts them.

## 2.0.56 — 2026-12-07

- `crucible measure` holds the model for the whole run (`POST /v1/holds`). Before, Crucible unloaded it after its first chat, so every speed step started the engine again and the reading speed timed a load: qwen3.5-9b on owens-pc "read" 43.9 tok/s. With the speed steps on, the load they run on has room for a recall of about 30,000 tokens: vLLM's only load is at 32,768 tokens (its pool is the same size at any context), and llama-server's larger load is at 32,768 unless `--context` says otherwise.

## 2.0.55 — 2026-12-07

- **`crucible measure` also measures speed and recall (CRU-23).** After the memory steps, on the same load (the climb's larger one, or vLLM's only one), it measures writing speed for one 400-token answer with thinking off, the total for 4 written at once (or as many as the engine admits, which the figure's note says), prompt reading speed and a three-fact recall check (facts at 10, 50 and 90 % of a document of up to 30,000 tokens, smaller when the load's context is). This follows Owen's bench of 2026-12-05/06. It goes through the chat door an app uses, with the guards on. The figures are kept in `measurements.json` and stand on this machine's card in `GET /v1/models` (`write_alone`, `write_at_4`, `read`, `recall`) before the manifest's, each with its machine, date, engine build and weights. If a guard stops the engine during these steps, the memory and the speeds already taken are kept. The steps stop after 10 minutes. `--no-speed` (or `"speed": false` on the task) skips them. docs/MODELS.md still shows only the manifests' figures.

## 2.0.54 — 2026-12-06

- **A measurement taken under an older engine build is marked stale (CRU-24).** Owen, 2026-12-06: "theres a lot of software now that's making models significantly more efficient". When Crucible places a newer vLLM, mlx-lm or llama.cpp than a run on this machine was measured under, `GET /v1/models` shows that run's `card.measured_memory` (and `card.measured_limit`) with `stale: true` and a `stale_reason` naming both builds. `crucible measure --stale` lists those runs and measures each again. A stale run's terms still stand in this machine's fit: they are this machine's own reading, a newer build is usually no bigger, and refusing a load on a guess is worse. A manifest card figure may now state the `engine_build` it was taken under; docs/MODELS.md marks it `stale` when that build's version is not the one Crucible pins for the backend. Each new run also records which weights it loaded (repo, revision and files, as `weights`), so a later release can tell a changed model from the one measured.

## 2.0.53 — 2026-12-06

- **`crucible measure` climbs: two loads give the fixed cost, the cost of a token of context and the largest context that fits (CRU-22).** Owen, 2026-12-06: "context has been cracked largely. it isnt really the thing that's dragging models down anymore ... so context might not be the lever we need. or at least not the only lever". So the climb is short: a load at 4,096 tokens and one at a larger context (`--context`, default the smaller of the model's own and 16,384), with the guards on both; the difference is the cost of a token, the rest the fixed cost (weights and overhead, the main figure), and the largest context is what fits within 5 % of what was free, capped at what the model serves. `--confirm` loads once at that computed maximum; `--single` keeps the old one-load measurement. A vLLM engine preallocates its pool by `--gpu-memory-utilization`, so its card use is the same at any context (qwen3.5-9b: 21,712,863,232 B at 4,096 and 21,711,814,656 B at 16,384); one load is enough, and its cost per token and fixed cost come from the engine's own log ("reserved ... for KV Cache", "GPU KV cache size"). The terms are kept in `measurements.json` and shown in `card.measured_memory.terms`; for an engine that allocates by context (llama-server, mlx-lm) and a gap the card's reads can resolve, they stand in this machine's fit and admission in place of the manifest's memory terms (`manifests.use_measured_terms`), and the printed snippet is a full `[memory]` table. A guard that stops the second load keeps the first.

## 2.0.52 — 2026-12-06

- Stopping or unloading a model now ends the requests Crucible has open to it first; a caller gets `engine_stopped` (503) instead of both sides waiting on each other. Found live: a measuring run's guard ended vLLM mid-chat and the run hung for ten minutes until the service was restarted.
- `crucible measure`: a stopped run ends promptly and is recorded as a limit, even when the engine is still shutting down; the guard never SIGKILLs an engine that may hold CUDA.

## 2.0.51 — 2026-12-06

- **A measuring run cannot take the machine down (CRU-21).** Owen, 2026-12-06: "i dont want to OOM the user's system while trying to measure". While `crucible measure` has a model loaded, a watchdog reads the engine's host memory and the machine's every 250 ms and ends the engine (SIGTERM resent every 10 s; a Mac engine is SIGKILLed after 120 s, an engine that may hold CUDA never is) if it passes a cap (what was free when the run began, less 2 GiB or a tenth; `--cap-bytes` sets it, for testing), if free memory falls under a floor (15 % on a Mac, 8 % elsewhere; `--free-floor`), if swap grows by 512 MB, or if a Mac reports critical memory pressure. A cgroup `MemoryMax` was tried first and is not available to a user's Crucible on owens-pc's WSL (no user systemd bus, `/sys/fs/cgroup` root-owned and not delegated); the watchdog is the same code on every system. A run it ends is a result: the card keeps "did not fit at context N: stopped by <guard> at <bytes>" (`card.measured_limit` in `GET /v1/models`), nothing is left resident, and `crucible measure` exits 3. A run is refused `409 measure_spill_risk` while `GGML_CUDA_ENABLE_UNIFIED_MEMORY` is set, the one switch that lets a CUDA engine spill VRAM into system memory. The Mac summary says "unified memory" where a PC says "card".

## 2.0.50 — 2026-12-06

- **`crucible measure <model> [--form F] [--context N]` measures what a model really takes on this machine (CRU-20, first piece of CRU-16).** Owen, 2026-12-06: "we should have a measurement tool that will actually measure whats available at that moment and fill in the model card to find out what it actually uses ... we cant judge by its size whether itll fit necessarily". It is also `POST /v1/tasks {"type": "measure", "model": ...}`. The server loads the model through its own load job, serves one chat of about 1,000 tokens in and 200 out (thinking off) through the chat door while reading the card and the model's host memory twice a second, unloads it, and keeps peak minus the baseline taken just before the load, with the machine, date, engine build and launch flags, in `measurements.json` beside `footprints.json`. `GET /v1/models` and `GET /v1/resolve` carry it as `card.measured_memory`, so this machine's own figure stands before the manifest's. The manifest's memory terms stay the fit source: one figure at one context cannot be split into weights and a per-token cost. It is refused `409 machine_not_idle` while anything is resident or queued, and `409 measure_will_not_fit` when the card's own arithmetic says the load needs more than is free; a failed load or chat leaves nothing resident. On owens-pc, qwen3.5-9b at 16,384 tokens took 19.9 GiB of the card against the manifest's 19.5 GiB.

## 2.0.49 — 2026-12-06

- **Every model and quantization has a card, shown in one generated table and in the API (CRU-15, with CRU-13).** Owen, 2026-12-06: "we should probably create a table of measured values for every model, and we can compare that table of measured values (dense or moe? how much ram does the 4 bit use? how much ram does the 8 bit use? etc) against what the user has available on their gpu", and "a model card in each model file. and maybe we should have a separate model card for each quant". Every manifest now says `architecture = "dense"` or `"moe"` (required; an MoE also states `active_params_b`, which Qwen4-35B-A3B gives as 3), and a backend block or form can carry a `[backends.<kind>.card]` of writing speed alone and four at once, prompt reading speed and long-context recall, each with its basis, machine and date. The cards are filled from what `docs/MEASUREMENTS.md` and the manifests already record (Qwen4 on both machines, the 9B and 27B 4-bit on the PC, the 27B 8-bit on the Mac); the rest stays blank. `docs/MODELS.md` is the table, generated from the manifests and checked by `scripts/check-generated.sh`. `GET /v1/models` rows (and each form in them) and `GET /v1/resolve` carry `architecture`, `active_params_b` and the `card` for the backend and form.

## 2.0.48 — 2026-12-06

- A llama-server model with several slots now gets a context pool that holds every slot's request. A session that asked `qwen4-35b-a3b` (4 slots sharing one pool) for 2,048 tokens a request was started with a 2,048-token pool in all, so its 4 requests in flight shared it. Found by BookForge's first Qwen4 run, 2026-12-06. The pool is now the request's need times the slots, capped at the model's maximum; a full load (Claude Code's 204,800 on the PC) is unchanged. Apps keep stating one request's need.
- Qwen4 on the Mac now runs 4 requests at once over its shared 1,048,576-token pool, as on the PC. Owen, 2026-12-06: "maybe MoE models should be treated differently ... maybe we should reduce MoE batches to something that works best for MoE". Measured on the Mac: 4 at once wrote 95 tokens/s in total against 45 for one request; free memory stayed at 14 % or more, the same as one slot at 1M. A mixture-of-experts model gains less from batching than a dense one (the 9B on vLLM: 48 alone, 527 at 16), so Qwen4 gets 4 slots where dense models get 16.

## 2.0.47 — 2026-12-05

- **Apps can ask for the largest model, and `generate` now gives it.** Owen, 2026-12-05: "this sould be a shared method of request between bookforge, briefcase, and all the other apps i run with models. it should be able to request the largest available model, which is now the 35b. instead of defaulting to the 27b i want it to pull the 35b if it requests the biggest". `generate`'s goal is now "the largest that fits" instead of 27B: with no model and no ceiling it picks the largest text model the machine holds, which is Qwen4-35B-A3B on the PC and the Mac, and the next largest that fits elsewhere. A `max_params_b` still caps it. The SDK's `maxParamsB: 'largest'` asks for it explicitly; on the wire that is no ceiling (plus `verb: "generate"` where a request names no verb), so an older server answers with its own default. Raw HTTP may also send `max_params_b: "largest"` on the chat door and `GET /v1/resolve`.
- **A model removed on a machine stays removed.** Owen, 2026-12-05: "some people who use crucible might still want the 27b. it should just say the package isnt available. like if they called cogito 14b. thats not available on the system, so it should tell them that". `DELETE /v1/catalog/model/<id>` (`crucible api catalog-remove model <id>`, `crucible remove model <id>`) now records the removal in config.toml as `[catalog] removed_models`. Install-on-submit never pulls a removed model back: a request naming it is refused `409 model_not_installed`, "not installed on this machine", naming `crucible models pull <id>` (`details.removed_here: true`). The automatic picks (generate's largest, decide, rerank, every capability row) skip it, and the capability record is re-decided at once; a person's own `local_models` choice of it still stands. `GET /v1/catalog` still lists it with `removed_here: true` (SDK `CatalogRow.removedHere`). An explicit install, `crucible models pull <id>` or a `pull` task, installs it again and clears the mark. Dispatch decision #377.
- **`GET /v1/resolve` hands the app the picked model's context limit:** `context` with `tokens` (the most it may use here), `starts_at` (what it loads with), `limited_by` and `basis`, read from the model's `/v1/models` row; the SDK's `ResolvePreview.context`. Owen, 2026-12-05: "lets configure it to hand the context limit to the calling app so it knows ... use the numbers we found in our test". Qwen4 reads 204,800 on the PC and 1,048,576 on the Mac (both measured). Ask for the largest, read `context.tokens`, size the work to it (docs/WHICH-MODEL.md).
- Qwen4-35B-A3B is in `generate`'s, `decide`'s and `rerank`'s lineups ("lets make sure the 35b is available for all verbs that it fits"). `decide` keeps its 9B goal, so its automatic pick stays `qwen3.5-9b` (Owen: "decide stays with the 9b. its much faster"), and `rerank` keeps its dedicated model first.
- Qwen4 on the PC serves four requests at once over one shared 204,800-token context (`--parallel 4 --kv-unified`), so an app's several-at-once calls run together and one long conversation (Claude Code) still has the whole context. Measured on owens-pc: 4 at once wrote 187.6 tok/s in total (one alone ~98); a 177,661-token conversation in the pool recalled 3 facts of 3, reading 3,254 tok/s; 22.8 GB of the card, which fits since the PC's desktop reserve went from 3 to 2.5 GiB (Owen, 2026-12-05). The Mac stays at one slot until four are measured there.

- A llama-server model now takes as many requests at once as it was started with (`--parallel N`), as vLLM's and mlx-lm's already did from their own flags. Before, Crucible sent every llama-server model two requests at a time whatever its slots, so a model started with more slots never batched. Found measuring batching on owens-pc, 2026-12-05: sent straight to its port, Qwen4 with 16 slots wrote 290 tokens/s across 16 cleanup requests (22.1 s), against 527 for the 9B on vLLM (12.1 s); at 4 at once Qwen4 led (190 against 175), at 2 by half again (139 against 92). Every shipped llama-server model still runs one slot, so nothing changes for them today. `[llm.concurrency]` can now lower a llama-server model's slots too.

## 2.0.46 — 2026-12-05

- A chat or Messages request that is not streamed no longer fails while the model is still reading a long prompt. Crucible waited at most 900 s for a local engine's first byte; on the Mac on 2026-12-05 Qwen4 was 546,816 tokens (60 %) into reading a 900K-token prompt when that limit cut the request off with a 502 and the engine dropped the work. A local engine's whole answer is now waited for as long as it takes, as a streamed one always was; the caller hanging up still ends it. Found by the main session reading the Mac's engine log.
- **Models no longer sit in memory unless something is using them: residency leases.** Owen, 2026-12-05: "itll sit on 22 gb until the user unloads it in crucible OR until that claude window comes down. or until it finishes its task in bookforge. the goal is to never have a stray model sitting in memory unless its intended by the user", and "if the calling program closes then it should bring the model down". An app keeps a model between its calls with a lease (`POST /v1/holds`, renewed every minute or so; in the SDK `client.holdModel(model)` renews it for you). The model comes down when the app releases it, when the app closes or crashes (the renewals stop and the lease lapses within 3 minutes), or when the user unloads it (`POST /v1/jobs {"type": "unload-model", "model": ...}`, which ends every lease). A lease never blocks other work: anything waiting for the card or memory takes it. 2.0.44's fixed 15-minute warm hold after a Messages request is gone; it also never ended on the PC (Qwen4 sat on the card from 01:41 to 10:49 on 2026-12-05) because a timer thread was meant to end it, and a lease's end is now driven from the server's event loop. `claude-qwen` and `claude --qwen` hold their model for as long as the Claude Code window is open.
- Qwen4-35B-A3B on the Mac is now measured at its full context: a 916,434-token document with three facts at 10, 50 and 90 % was recalled word for word through the Mac's Crucible, after 31 minutes of reading it (498 tokens/s on average); it then wrote 19.2 tokens/s at that depth, and 51.6 on a short chat. It holds 40.5 GB of the Mac's wired memory, plus its 11.5 GB n-gram table in the file cache (2.0.45 declared 39 GB).

## 2.0.45 — 2026-12-05

- **Qwen4-35B-A3B now runs on the Mac too, at its full 1M-token context.** Owen, 2026-12-05: the context limit "has to be as high as possible"; at 200K a long Claude Code task kept compacting halfway and starting over, and the PC's 3090 Ti tops out near 205K. The Mac holds the model's whole native context, 1,048,576 tokens, with an 8-bit context cache in its unified memory (about 39 GB). Crucible on the Mac now runs GGUF models on llama.cpp's Metal build (b13002, ggml-org's own, on the `tools` release with the libraries it loads); every other Mac model stays on MLX. `crucible install llm` on the Mac places it. Do not load it beside another big model there: past about 48 GB the Mac thrashes rather than failing.
- A Messages request's model now leaves the card when its 15-minute warm hold runs out. In 2.0.44 the hold's timer never cleared it on the PC: Qwen4 stayed loaded from 01:41 to 10:49 on 2026-12-05, 23 GB of the card, until it was unloaded by hand. The hold now ends from the server's own event loop, the way every chat's model is cleared.
- Correction to 2.0.44's "about three times as fast as the 27B": measured on owens-pc on 2026-12-05 through Crucible (streamed, the same 400-token answer, thinking off), qwen3.8-27b-4bit on vLLM writes 46.3 tokens/s and qwen4-35b-a3b 97–98, so about 2.1 times as fast; the first word comes after about 60 s against about 20 s when the model has to load.

## 2.0.44 — 2026-12-05

- New model: **Qwen4-35B-A3B** (`qwen4-35b-a3b`), released 2026-12-03, on the PC's 3090 Ti with 200K tokens of context. Owen, 2026-12-05: "create the 35b package in crucible so the 35b exists within crucible". It is a 35B mixture of experts with 3B active per token, so it writes about three times as fast as the 27B in about the same card memory: measured on owens-pc, 84.6 tokens/s on a short chat and 42.6 at 178K tokens, and 22.2 GB of the card at the peak of a 177,719-token read, in which three facts placed at 10, 50 and 90 % were recalled word for word. Its 20B n-gram table stays off the card and is read from the file (it sits in WSL's file cache, not process memory), and its context is held in a 4-bit cache, which is what lets 200K fit. It is asked for by name (family `qwen4`, in no verb's lineup). It runs on llama-server; the Mac cannot serve it yet.
- Claude Code (and the Anthropic SDKs) can now use a Crucible model: `POST /anthropic/v1/messages` and `/anthropic/v1/messages/count_tokens` answer Anthropic's Messages API for a model on llama-server, waiting in the line and loading the model like a chat. Point Claude Code at `http://<host>:7100/anthropic` with the token as `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_CUSTOM_HEADERS="X-Crucible-Api: 1"` (docs/internals/api.md, "The Anthropic Messages door"). Asked for by Owen so his Mac and Victoria's laptop can run Claude Code on the PC's card. The model stays loaded for 15 minutes after each request, so Claude Code's next turn does not wait for a reload; anything else that wants the card (a job, a chat for another model) ends that at once.
- Crucible's llama.cpp is now **b13002** everywhere (the cuda-linux build on the `tools` release, and ggml-org's Windows builds), the first tags that know the released Qwen4. B-Side, the embedding model and the reranker were re-checked on it on the PC. Embeddings written on the PC now carry the new build in their fingerprint, so a corpus embedded before this release is embedded again (docs/RETRIEVAL.md); no app pins one today. A host replaces its llama-server at its next `crucible install llm` or GGUF load.
- A model's manifest can ship its own chat template (`[template]`, a `.jinja` in `models/templates/`, llama-server only). Qwen4's is its GGUF's own with one line changed, so a content part of an unknown type (Claude Code's `tool_reference`) is written out instead of failing the request with HTTP 500.

## 2.0.43 — 2026-11-28

- A stopped Crucible on Windows no longer keeps waking WSL. With the engine stopped, each status request from the tray had the orchestrator read the guest's pairing line through `wsl.exe` to check the request's token, which booted WSL again seconds after `wsl --shutdown`, so WSL could not be shut down (to compact its disk, say) while the orchestrator ran. A stopped engine's token is now read from the pairing file the host already keeps. Found by Owen, compacting WSL's disk.

## 2.0.42 — 2026-11-27

- `GET /v1/queue` and `/v1/activity` no longer fail while an item waits for host memory. 2.0.41 added the `memory_busy` wait, but the queue's answer named only `accelerator_busy` and `keeping_calls_together` as a waiting code, so listing such an item was a 500. Found reviewing 2.0.41 with BookForge.

## 2.0.41 — 2026-11-27

- Crucible now weighs a model by what it actually took on this machine, on the card and in host memory, not only by its declared estimate. Owen, 2026-11-27: "how much each model ACTUALLY takes in practice rather than in theory? can we update those numbers to be more accurate?" and "its also using 23 gb of regular memory ... that should probably be part of the calculation too". Every resident model is read every 5 s, on every kind of machine: how far the card's used memory rose from just before its load (on a PC, under WSL or on Windows itself), and what its processes hold in host memory by the system's own count (Pss on Linux, the physical footprint on a Mac, the working set on Windows). On a Mac, where the card and host memory are one pool, that footprint is the model's one figure. A residency that served work keeps its peaks in `footprints.json` in Crucible's home. The next load of the same model and shape is weighed by the largest of its last 3 served runs, even below the estimate, and the sentence says so. Host memory is now weighed too, once measured: short of it, a load waits (`memory_busy`, "Waiting for room in memory: ..."), and more than the machine has in all (under WSL, WSL's share) is `insufficient_host_memory`. Measured on owens-pc: dots-ocr held about 12 GiB of the card (vLLM's own log: 6.16 GiB weights, 3.5 GiB peak activation, 2.34 GiB KV cache) and 6.5 GiB of host memory. Until a model has served here, it is weighed by its estimate and host memory is not weighed.
- On a PC, another program on the graphics card no longer stops a model the free memory can hold. Owen, 2026-11-27: "dots doesnt require that much memory. it could have run with starcraft on in the background". dots-ocr waited ten minutes on owens-pc while StarCraft II held about 2.8 GiB past the desktop's allowance and 18.3 GiB was free; it needs 12 GiB. A cuda-linux load now goes ahead whenever free memory holds its estimate. Other programs' memory counts only when it leaves too little room, and then the load waits for it (`accelerator_busy`). The wait now says so plainly: "Waiting for room on the graphics card: dots-ocr needs 12.0 GiB and the card has 9.1 GiB free of 24.0 GiB. Other programs hold the rest: ... Checked again every 5 s until ...", where it led with "waiting for the accelerator". A model that would not fit even if every other program let go is still `insufficient_memory` by name.

## 2.0.40 — 2026-11-19

- A queue session's handle now says the context its model started at: `session.context` in the SDK, read from the open ticket (`context` on `POST /v1/queue/sessions` when it opens at once) or from the `opened` event when it waited. Before, a client had to `GET` the session's state after opening to learn it. Asked for by BookForge, which sizes its work to the figure.

## 2.0.39 — 2026-11-19

- The docs now say how to check a YuE2 instrumental for a voice, and that a separator does not fix one. Owen, 2026-11-19: "the vocal sep is a reliable way of finding out if a seed has vocals in it, but it shouldnt be used to actually remove vocals". API-CLI.md, AUDIO.md and the `denoise` notes in API.md say: run `vocals-roformer` to find out whether a seed sang (its `(vocals)` stem is silent when nothing was), render a seed that sang again with another seed, and never keep a separator's instrumental stem in place of the render. Removing the voice with a separator does not fix the track.
- The docs no longer suggest a vocal separator to take a voice out of a YuE2 instrumental. Owen, 2026-11-19: "the vocal sep is a reliable way of finding out if a seed has vocals in it, but it shouldnt be used to actually remove vocals". A client following API-CLI.md's chaining example ran `vocals-roformer` on a fresh instrumental to remove its vocals. Now API-CLI.md, AUDIO.md and the `denoise` notes in API.md say: run the separator to check whether a seed sang (its `(vocals)` stem is silent when nothing was), render a seed that sang again with another seed, and never keep a separator's instrumental stem in place of the render.
- A session's `context_tokens` (`contextTokens`) is now the context its model starts at, not a floor under the model's default. Owen, 2026-11-12: "lets measure every time. We dont need 16k if the paragraphs are all small". Foundry measures each book: on The Mysterious Stranger, Simplify needs 5,166 tokens, cleanup 7,604 and triage 2,358. In 2.0.38 the model still started at its 16,384 default whenever that fit. Now a model loaded for the session starts at the figure (at least 2048), and a card that cannot give that much is refused `insufficient_kv_cache` by name. A resident model started at that context or more is kept rather than reloaded smaller. On the 27B the smaller context buys requests in flight rather than memory: the pool is whatever the card leaves after the weights, about 36 blocks on owens-pc. That holds 1.3 requests at 16,384 tokens and 2.7 at 5,166. `load-model`'s `min_context` is unchanged.

## 2.0.38 — 2026-11-11

- A queue session can now state the least context its model needs: `context_tokens` on the wire, `contextTokens` in the SDK's `session(...)`. The model loads at its default, or at the stated need when that is more, or at the most the card affords below that, but never under the need. A model already resident at less is loaded again. A card that cannot give that much ends the session `insufficient_kv_cache`, naming the number, so it never opens on a context its requests would outgrow. A need with no model, verb or ceiling to start at it is refused `context_without_model`. `load-model` takes the same floor as `params.min_context` (`minContext` in `loadModel`). Beside a `context` it is refused `invalid_params`. Asked for by BookForge, whose Simplify sends a paragraph at a time and needs a few thousand tokens, not the model's 16,384.

## 2.0.37 — 2026-11-11

- A vLLM load squeezed under its model's default context now loads, where before vLLM could refuse it. BookForge's Simplify on owens-pc (2026-11-11) got qwen3.8-27b-4bit planned at 11,317 tokens in a 1.0 GiB pool, and vLLM refused it: "the estimated maximum model length is 10192". The plan priced KV at 86,251 B a token plus 1,024 tokens of slack. vLLM actually allocates whole blocks: 784 tokens of 49 MiB on that model, plus 6 state blocks for every request and one null block for the pool. Every vLLM manifest now states its layout as `kv_blocks = { tokens, bytes, state_blocks }`, read from config.json and matched against each model's own engine log. The plan sizes the pool exactly as vLLM's start-up check does. A vLLM block that states a per-token rate is refused by name. Side effect: the ceilings vLLM models report are now exact, and higher, because the old rate overcharged long contexts (the 27B on a 24 GB card goes from 33,945 to 38,416 tokens).

## 2.0.36 — 2026-11-06

- `docs/API.md` no longer changes when FastAPI does. FastAPI 0.162 added two optional fields to its own `ValidationError`, so the generated-docs check failed on every push while nothing of Crucible's had moved. The reference states the fields every version requires.

- On WSL the server gives back the guest's file cache as it builds up. A model load read 4.9 GB into it, on top of the card's and the engine's own memory, and it stayed after the job: on an 8 GB laptop at 47 GB of Windows commit, one `qwen3-asr-0.6b` file reached within 0.8 GB of the commit limit and Claude Code killed the command waiting on it. `pagecache.CacheWatcher` looks every 10 s and releases unmapped cache over 1 GiB, whatever left it. The next load of a model reads from disk instead of memory.
- `crucible doctor --verify-only` and `--repair` no longer fill the file cache with what they hash. On the same laptop a check of 74.5 GiB left 12.5 GB in the guest and 2.1 GB free on Windows, and another program's command was killed for low memory.
- The `crucible` command, the Mac app and tray, and the Windows controller start in Crucible's home instead of the server's site-packages, as the service already did. `python -c` in another env put that folder first on its path, so `doctor --verify-only` reported a healthy `align` env as broken (huggingface-hub 1.32.0, the server's).

## 2.0.35 — 2026-11-05

- CI's server jobs stop after 90 minutes. A full run takes under an hour; a hung test used to run to GitHub's 6-hour default before anything failed.
- The tts envs no longer install narrator. The Higgs worker has been Crucible's own since the move, so the recipes drop the narrator pin and pin what the worker imports (`num2words`, `docopt`) outright. The Mac recipe is now a freeze of the working Mac env without narrator and `snac`; it keeps `torch`, which mlx-audio needs to read a voice's bf16 codec tensors. Removing a requirement is a rebuild: each machine's tts env needs `crucible install tts --narrator-engine higgs-v3 --force` once.
- The test of YuE2's Mac causal-attention check runs wherever torch is installed. It executes a slice of the worker and was missing the `contextlib` import that slice uses, so it failed in every env that had torch, and CI, which has none, skipped it.
- Crucible's tool downloads (ffmpeg, the speech detector, llama-server, zig) wait out a release host's bad moment instead of failing. They go through the resumable fetch, about five minutes of tries, and say each wait, in a job's `warming` events and in `crucible install`. A single 504 from GitHub used to fail a transcription job with `speech_detector_unavailable`. A 404 still refuses at once. Tests can no longer download a tool.
- CI runs the Higgs worker's tests. The `test` extra now carries `num2words`, `regex` and `soundfile`; without them `tests/higgs_worker` collected one test, which skipped. A test holds that list to the worker's. Tests that need MLX or a POSIX launch still skip by name.
- The Windows host's door reads every POST's body, whether its route wants it or not. `/restart`, `/quit` and `/local/*` answered with it unread, and a socket closed that way sends a reset that can destroy the answer before the client reads it.
- `@crucible/bootstrap` reads the configs real machines hold. Its TOML reader refused arrays over several lines, inline tables, multi-line strings and dates, all of which the server's `tomllib` reads, and it blamed the file ("the server would refuse it too"); `readLocalConfig` failed on owens-pc's own config, which stopped install detection and repair there. Checked against `tomllib` on four real configs and the manifests: the same. `hostToken` takes the pairing first and the host's config second, as `crucible/controller_client.py` does: where the engine lives in WSL the Windows config holds `[orchestrator]` and no token, and every BookForge server row read `host_no_token` for it. `repair({scope: {verifyOnly: true}})` changes nothing on this machine either: a broken runtime or a stopped service is reported (`server: 'broken'`, `service: 'stopped'`, `task: null`, `detail`), not cured. Cancelling a repair stops at the next file or subject, and a fetch stopped part way leaves its stamp, so the next repair sees what it lost.
- `GET /v1/voices` says how each voice's chunks join: `edges: {pads, fade_in_ms, fade_out_ms}`, the engine's numbers (Higgs v3: false, 10, 25) or the `edge_fade_ms` a voice states instead, so an assembler reads them and keeps no copy. `crucible/narratorengines.py` holds them, and a test holds them equal to the worker's constants.
- A server can verify what it has installed and put back what is broken: `POST /v1/tasks {"type": "repair", "scope"?: {envs, weights, verify_only}}`, and `crucible doctor --repair` / `--verify-only`. An env is judged by its stamp against its recipe, its smoke import, and every file against its package's RECORD (a path two packages own is healthy if it is either's; a file an env patch rewrites is left to the patch check; `pip check` is not used, because recipes install with `--no-deps` on purpose). A subject's weights are judged file by file against the hub at the pinned revision; a hub that cannot be asked makes the subject `unverified` and deletes nothing. A broken env is rebuilt; a broken weight file alone is deleted (with its copy in the Hugging Face cache) and fetched again, and either counts as repaired only once it verifies again. A subject whose pull finished and which has since lost a file counts as broken, and one that cannot fetch a single file is fetched whole; a separator and the RVC base are judged by the pins in their manifests. An RVC voice stays `unverified`: its manifest pins the archive, not the files unpacked from it. `scripts/repair_e2e.py` proves the cure on a throwaway home. What is in use is read but not replaced: it waits up to 30 minutes, then fails `subject_in_use`, and nothing on the card is evicted. The first `repair` event says how many bytes it will read, `progress` counts them, and a file unchanged since it was last vouched for is not hashed again (`~/.crucible/repair-verified.json`). `@crucible/bootstrap` gains `repair()`, for what a server cannot repair from inside itself: it puts back the release a runtime's stamp names when that runtime will not answer, starts the service, then runs the task. The result is on the task as `result`: `healthy`, `checked`, `broken`, `repaired`, `failed`, `unverified`, `bytes_hashed`, `bytes_skipped_verified`.
- The built-in Higgs voices (`higgs-default`, `zeroshot`) take their serving width from the machine's `[tts.higgs-v3]` footprint, as every pinned voice already did. `engines/higgs-v3/base.toml` carried `max_num_seqs = 16` for both, so on owens-pc, set to 12 since the fp32 vocoder, a book narrated with either started the engine 16 wide, the width measured spilling to shared memory (2026-11-02); the fine-tunes were already at 12. A base row that states its own `[serving]` is now refused as a second owner. On a box with no `[tts.higgs-v3]` the two stay listed (the catalog and capability read what the engine ships) with no serving width, and loading either is refused `engine_footprint_unset` by name. `PUT /v1/settings/tts/higgs-v3` now governs every Higgs voice. Also: two tests still expecting 16 after bcbd1e3 expect the box's 12.
- An `insufficient_kv_cache` refusal now names the term that binds. When the card's free memory sets the engine's budget, it says what the desktop and other processes hold, how far over the desktop's allowance that is, the 0.94 GiB vLLM's own CUDA context takes, and how much free memory the load needs at that context. Before, it always said "the desktop's allowance is 1.00 GiB, so the engine's budget is 5.44 GiB", which blamed the allowance for a budget that came from free memory (Victoria's RTX 3070 Laptop, 2026-11-04: qwen3.5-4b-8bit, "This card affords 0 tokens", with her desktop holding 1.63 GiB). `crucible doctor` now reports `desktop_over_reserve` when the ladder's card rung saw the desktop hold more than its reserve, whatever the reserve's basis. Her reserve was a 5-second sample of an idle desktop (0.00 GiB, kept as the 1 GiB floor), and the ladder had seen 1.6-1.9 GiB since 2026-10-24 without anything saying so.
- A dropped download is continued, not restarted. `interpreter.fetch` (the Ubuntu WSL image and every env's pinned interpreter) writes to `<file>.partial`, keeps it through a failed try and a killed install, and asks for the rest with a Range request: 30 tries 10 s apart, a 404 or a full disk ending it at once, the kept bytes named in the refusal. The image's socket timeout drops from 3600 s to 120 s, so a stalled connection is retried instead of hung on for an hour. Env builds upgrade the venv's pip to at least 25.1 and run every pip with `PIP_RESUME_RETRIES=30`, `PIP_RETRIES=10` and `PIP_TIMEOUT=60`, so a torch wheel dropped at 2 GB resumes from 2 GB inside the same install (pip keeps no partial between installs; a rerun starts that one wheel again). The server pack (the ~30 MB interpreter and the wheel) is still fetched whole and hashed.
- BookForge's module (`modules/bookforge.toml`) now lists `qwen3-asr-1.7b` beside `whisper-large-v3-turbo`. Sentence align hears the book with Qwen3-ASR and asks Whisper only for a second opinion, so a server set up from the module had the second-opinion model and not the one every align job loads first; that one was installed on first use.
- On cuda-linux, `crucible init` now writes `[tts.higgs-v3] max_num_seqs = 12` instead of 16. On owens-pc (RTX 3090 Ti), 2026-11-02, a Higgs fine-tune at 16 in flight with narrator's fp32 vocoder held 22,290 MiB and spilled ~0.45 GiB to shared memory, the WDDM paging measured in September as 4-10x slower. 12 is chosen to fit and is not yet speed-measured. The `memory_bytes_estimate` stays 19e9, now noted as known low: the 16-wide reading (23.4e9) would refuse loads whenever the desktop holds more than ~2.4 GB. Existing machines keep their own `[tts.higgs-v3]`; owens-pc was set to 12 through `PUT /v1/settings/tts/higgs-v3`. The built-in `higgs-default` and `zeroshot` voices still carry 16 in `engines/higgs-v3/base.toml`, whose `[voice.serving]` is shared by both arms.
- The Higgs narration worker is Crucible's own code. `crucible/engines/narrator.py` used to run BookForge's `narrator.serve` out of the tts env; it now runs `python -m crucible_higgs.serve`, a package under `crucible/jobs/tts/higgs/` that ships in the wheel and is put on the worker's `PYTHONPATH` (that directory holds the package and nothing else). It was moved from narrator at dc05e7e7, the sha the tts recipes pin, Higgs only: the NDJSON worker, the engine protocol and registry, Higgs v3 on both arms (SGLang-Omni/vllm-omni served, MLX in-process) with its launch scripts, and the three pieces of narrator's text layer it reads. The wire, the seed lanes, the guard and retake ladder, the frame cap, the interior-pause cap, the stream path and every environment variable the adapter writes are unchanged. Orpheus and the Higgs v2 scaffold stayed behind: `NARRATOR_ENGINE` must name `higgs-v3` (an unset one used to mean Orpheus), the `ORPHEUS_STREAM_*` knobs are gone (the load warmup keeps the 1/8/16 shapes they defaulted to), a load with no `voice` is refused by the engine instead of becoming Orpheus's `leah`, and a same-voice re-load of a live worker is now the no-op both Higgs arms define instead of an AttributeError that tore the engine down. A tts env no longer has to contain narrator: its headline package is `sglang-omni` (cuda-linux) or `mlx-audio` (mlx-darwin), and the install smoke imports `numpy, num2words, regex, soundfile`. The recipes still pin narrator, unused; envs are not rebuilt by this change. narrator's serve and Higgs tests came along as `tests/higgs_worker/`, run in the tts env's interpreter.

## 2.0.34 — 2026-10-29

- On mlx-darwin, a tool call a Qwen writes before it closes its thinking is now a tool call. Stock mlx-lm 0.31.3 left its reasoning state only on `</think>`, so qwen3.5-9b on the Mac, in round two of a tool loop with thinking on, had its `<tool_call>` block read as thinking: finish `stop`, no `tool_calls`, empty `content`, the call as text at the end of `reasoning` (bookforge pc 1, 2026-10-29, 2 of 2 runs). A new self-applied patch, `mlx-lm-tool-call-ends-reasoning`, lets `<tool_call>` end the reasoning, as vLLM's qwen3 reasoning parser does; only a request that sent tools has a tool state, so one without tools is unchanged.

## 2.0.33 — 2026-10-29

- The capability classes `clean`, `translate`, `simplify` and `analysis` are retired (Owen, 2026-10-25): the apps (BookForge, Foundry) choose their own text models now, their cleanup, translation, simplification and analysis go out as plain chat (verb `generate`, 27B goal) or to `decide` (9B), and sending a job to Claude is the app's per-job choice (it names `anthropic/<id>` as the model). They leave `crucible/classnames.py` (named instead in `RETIRED_CLASSES`, with the date and reason), the capability record, `GET /v1/capability`, `GET /v1/settings` (`routes` is `generate` alone, the one routable class; `local_models`), `GET /v1/info`'s `verbs`, `GET /v1/resolve`, the chat door's `verb` (`generate` alone) and `foundry-lineup.json`'s `classes`; `modules/bookforge.toml` and `modules/foundry.toml` now need `generate` and `decide` in their place. A request naming one is refused with the sentence that it was retired to the apps, by name: the chat door's and a session's `verb` as `unknown_verb`, a Settings write as `route_not_routable` / `local_model_not_selectable`, `?class=` as `unknown_capability`, and a module's need as a refused module. An act is still the app's own label, so `X-Crucible-Act: clean` and a session's `act: "translate"` work as before. **Upgraded servers keep working:** a config.toml that still names them in `[local_models]`, `[routes]` or the `[capability]` record's rows has them dropped on load (said once on the server log, naming each one dropped), and the starting server writes the file back once without them; every other setting is kept, and a name that was never a class is still refused. The SDK's docs and test fixtures follow.
- A local Qwen's thinking comes back apart from its answer on cuda-linux: vLLM is started with `--reasoning-parser qwen3`, so the thinking is the reply's `message.reasoning` (`delta.reasoning` streamed) and `content` is the answer alone, as on mlx-darwin, where mlx-lm already split it. Before this the PC handed the thinking back inside `content`, ending in `</think>`. The flag is derived from a new manifest table, `[reasoning] format = "qwen3-think"` with a `basis`, the way `[tools]` derives the tool-call parser (`crucible/reasoningformats.py`); every Qwen 3.5 and 3.8 chat model declares it (read from each template on disk, 2026-10-29), the B-Side model does not (no vLLM block, served thinking off). A manifest stating `--reasoning-parser` itself is refused `reasoning_flags_stated`. Thinking off changes nothing (the parser starts in the answer; decide always states it off). With thinking on, three things change on vLLM: a `response_format` grammar now waits for `</think>`, so the model thinks and then answers the JSON in `content` (mlx-lm still answers at once); a run that spends `max_tokens` thinking comes back with `reasoning` and no `content`; and vLLM's own `thinking_token_budget`, passed through by the door, now caps the thinking. llama-server and mlx-lm are told nothing new (llama-server answers the thinking as `reasoning_content`).
- Every backend speaks one thinking field, `reasoning` (Owen, 2026-10-29: thinking for any model goes into its own variable). llama-server writes its thinking as `reasoning_content` and reads a turn's thinking back only under that name (b10970 common/chat.cpp), so the chat door renames it both ways: its replies, whole and streamed, to `message.reasoning` / `delta.reasoning`, and an assistant turn's `reasoning` to `reasoning_content` on the way in (`reasoning_field` on the engine class, applied in api/proxy.py). Before, a llama-windows or GGUF model's thinking came back under a name the SDK does not read, and a turn's thinking sent back was dropped. Crucible's mlx-vlm server (qwen3.5-9b-vl on the Mac) now splits `<think>…</think>` into `reasoning` as mlx-lm does: it starts in the thinking when the prompt opened a think block, thinking off is all content, and a run that ends thinking answers empty content; it was handing the thinking back inside `content`.
- A top-level `thinking` member on the chat door is refused `400 thinking_field_unknown` before anything loads. No engine reads it, so a body that sent `"thinking": false` to qwen3.8-27b-4bit left thinking unstated and the 27B thought anyway (2026-10-29). Thinking travels as `chat_template_kwargs.enable_thinking`, which is where the SDK's `thinking` sends it; for `anthropic/<id>`, `reasoning_effort` is the knob. docs/API-CLI.md's cleanup advice, which said to send `"thinking": false` in the body, now says `chat_template_kwargs`.
- Claude's thinking comes back as a summary (Owen, 2026-10-29: "lets turn on summaries"). An `anthropic/<id>` chat to a model that thinks by default (Fable 5 and 5.1, Mythos 5 and 5.1, Opus 5.5 and 5, Sonnet 5.5 and 5, Haiku 5.5; a new `adaptive_by_default` column in `ANTHROPIC_MODEL_RULES`) is sent `thinking: {type: adaptive, display: summarized}`: the thinking it runs anyway, with a readable summary in place of the default empty text, billed the same. The other models are sent no `thinking`, as before, and `{type: disabled}` is never sent. The thinking blocks' text is `message.reasoning` (`delta.reasoning` per `thinking_delta`, streamed); the signature is never shown. A turn that thought carries `message.content_blocks`: its thinking, redacted_thinking, text and tool_use blocks in Claude's order, exactly as written (streamed: assembled, in the finish chunk's delta). An assistant message that sends them back has them sent as the turn's content verbatim, in that order, once its `content` and `tool_calls` match them (an edited turn is refused `content_blocks_mismatch`, never rebuilt), so a tool loop keeps Claude's thinking even where Opus 5.5 and Sonnet 5.5 think between their calls; Crucible stores none of it. The door takes `content_blocks` off every message of a chat to any other model, and an assistant's `reasoning` is accepted and not sent to Claude.
- The TypeScript SDK reads a chat's thinking: `ChatResponse.reasoning` (`message.reasoning`, null when none) and `ChatResponse.contentBlocks` (`ClaudeContentBlock[]`: a Claude turn that thought, as written; empty otherwise); `chatStream` hands each `delta.reasoning` to the new `onReasoning` and the finish chunk's blocks to `onContentBlocks` once, after the last delta (`chat` refuses both). An assistant turn sends back `reasoning` and `contentBlocks` (as `reasoning` and `content_blocks`, the blocks checked to be a Claude turn's types and otherwise untouched). A reply that thought and then only called tools (`reasoning`, `tool_calls`, `content: null`) is now an answer; it was refused as thinking that never reached its answer.

## 2.0.32 — 2026-10-25

- An act is the app's own label (`X-Crucible-Act` on chat and decide, `act` on `POST /v1/queue/sessions`): any lowercase word of letters, digits and hyphens, at most 32, shown on the bench as sent. It no longer has to name a capability class, and a malformed one is refused `invalid_act` (was `unknown_act`, against the class list). This comes first because the text classes are retiring to the apps (Owen, 2026-10-25), and BookForge and Foundry keep naming their acts `clean`, `translate`, `simplify` and `analysis`. A session's model choice moves to its own `verb` field, as a chat's: the verb's registered model, capped by `max_params_b`. Without one, the act still chooses when it names a sized verb, and `generate` does when a ceiling is sent beside any other act. The SDK's `session()` and the CLI's `api session open` take `verb`.

## 2.0.31 — 2026-10-25

- `GET /v1/openai/models` names every model each configured upstream serves, not only the ones a class route names, so an app can offer Claude per job from one GET (bookforge pc 1, 2026-10-25). Each row is `<upstream>/<id>` with `upstream`, `routed_for` (empty when no route names it), `listed` and `facts`: the `tool_choice` values Crucible sends on, and for an `anthropic/<id>` model its rule row (`reasoning_efforts`, `sampling`, `structured_output`), or null where Crucible has no rule and forwards the chat as sent. A new top-level `upstreams` says, per configured upstream, when its list was read and why it could not be read again. Each vendor's list is kept for 10 minutes, and a key or URL change reads it again at once. A vendor that does not answer is weather: its last list is served marked `stale`, with the error, and one that never answered lists only what a route names. The TypeScript SDK reads it as `upstreamModels()`. No test reaches a real vendor: both bases point at a closed port unless a test points them at the fake upstream.

## 2.0.30 — 2026-10-25

- The chat door takes OpenAI tool calling on local models: `tools` and `tool_choice` go in, and the model's calls come back as structured `tool_calls` (finish_reason `tool_calls`), never as `<tool_call>` text. A model's manifest declares the format its chat template writes (`[tools] format`, with a `basis`), and each engine is started to read it: vLLM `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, llama-server `--jinja`, mlx-lm its tokenizer's parser. Every Qwen 3.5 and 3.8 chat model declares `qwen3-xml`, the Qwen3-Coder XML form its template writes (read from each template on disk, 2026-10-25); the B-Side lyrics fine-tune declares none. `tools` sent to a model with no format is refused `tools_unsupported`, naming the models that have one; `tools` beside a `response_format` is refused `tools_with_response_format`; a manifest that states a tool flag itself is refused `tool_flags_stated`. Crucible stores no tools and keeps no state: the app runs them and sends each result back as a `role: "tool"` message (docs/internals/engines-and-capability.md, "Tool calling", has a two-round example).
- mlx-lm no longer lifts a tool call out of a request that sent no tools. Stock 0.31.3 entered its tool state on the model's `<tool_call>` token whatever was sent, so with no tools the call was dropped and the answer came back `finish_reason: "tool_calls"` with no content (Briefcase on the Mac, qwen3.5-9b, 2026-10-25). A new self-applied patch, `mlx-lm-tools-only-when-sent`, leaves the token as text unless the request sent tools, as vLLM and llama-server do.
- `POST /v1/decide` and `GET /v1/resolve?verb=decide` take `max_params_b`, as chat does: it only lowers this server's pick for `decide`, and the response's `model` names the one chosen. Beside `model` it is refused `model_with_ceiling`, beside `images` `invalid_request`. On the PC, a ceiling of 9 keeps qwen3.5-9b and a ceiling of 4 picks qwen3.5-4b (bookforge pc 1's request). The TypeScript SDK's `decide` and `decideItems` take it as `maxParamsB`.
- The TypeScript SDK sends and reads OpenAI tool calling on chat: `ChatOptions.tools` (`ChatTool`) and `toolChoice` (`ChatToolChoice`) go out as `tools` and `tool_choice`; `ChatMessage` is now a union whose assistant turn takes `toolCalls` (sent `tool_calls`) and a null `content` beside them, and whose new `tool` turn takes `toolCallId` (sent `tool_call_id`). `ChatResponse.toolCalls` (`ChatToolCall[]`, empty when none) reads `message.tool_calls`, and `ChatResponse.content` is `string | null`, null only when the model called tools and wrote no text. `chatStream` assembles `delta.tool_calls` fragments by `index` and hands the finished calls to the new `onToolCalls` once, after the last delta; `chat` refuses `onToolCalls`.
- The chat door carries OpenAI tool calling through the `anthropic` and `ollama` upstreams, translating the format both ways (apps running a tool loop against `anthropic/<id>` or `ollama/<tag>`; Owen approved 2026-10-25). Both refused `tools`, `tool_choice` and `tool` messages by name, so an app could not use tools on either. Crucible stores no tools and keeps nothing between rounds: the app sends its tools and the whole conversation each round, runs the tools and drives the loop. Anthropic: `tools` are Messages API tools (`parameters` is `input_schema`, `strict` crosses), `tool_choice` `auto`/`none`/`required`/named is `{type: auto}`/`{type: none}`/`{type: any}`/`{type: tool, name}`, an assistant's `tool_calls` are `tool_use` blocks after its text, and a run of `tool` messages is ONE user turn of `tool_result` blocks (the Messages API answers every call in the next turn); `tool_use` blocks come back as `message.tool_calls` (`arguments` a JSON string, `content: null` when it only called tools), `stop_reason` `tool_use` is `finish_reason` `tool_calls`, and a stream's `content_block_start`/`input_json_delta` are OpenAI's indexed `delta.tool_calls`. A forced `tool_choice` (`required`, a named function) on a model that removed forced tool use (Fable 5.1, Mythos 5.1, Opus 5.5, Sonnet 5.5; a new `forced_tool` column in `ANTHROPIC_MODEL_RULES`) is refused `400 upstream_param_unsupported` instead of forwarded into a 502. Ollama: `tools` go to `/api/chat` in its function shape, calls go back with `arguments` as an object, a `tool` message carries `tool_name` (the name of the call it answers); answers' calls get `arguments` as a JSON string and Ollama's id or `call_<n>`, and `finish_reason` `tool_calls` (Ollama says `stop`); `tool_choice` other than `auto` is refused `400 upstream_param_unsupported` (`details.upstream: "ollama"`: Ollama has none) and `strict: true` `400 upstream_field_unsupported`. Still refused by name on both: `parallel_tool_calls`, `functions`, a tool other than `type: function`, a message `name`, any member of a tool, function or call outside OpenAI's form; malformed calls (`arguments` not a JSON object, a `tool_call_id` no earlier call made, a `tool_choice` naming no declared tool) are `400 invalid_request` by field. docs/API-CLI.md "The anthropic upstream".

## 2.0.29 — 2026-10-25

- A deploy and an update bring every job-type env installed on the machine to its recipe: a new installer step, `env-sync` (`crucible env sync`), before `env-patch-llm`. An upgrade installs a new wheel, whose recipes may pin a different package, but rebuilt no env, so when narrator's pin moved to dc05e7e7 (2.0.24) the Mac's tts env stayed on the old narrator and every Higgs voice there read `loadable: false` until `crucible install tts` was run by hand (2026-10-25). It rebuilds through `crucible install`'s own path (only what moved is installed), leaves envs that are not installed alone, and fails the update by name (`env_sync_failed`) when an env cannot be brought to its recipe.

## 2.0.28 — 2026-10-25

- A queue session that leaves the line after its own load finished, before it opened, now takes that model off the card. The line cancelled a load still running, but one already DONE was left resident with nothing holding it: on owens-pc (2026-10-25) BookForge quit while its pronunciation guide's session waited on qwen3.8-27b-4bit, the load finished, the session was gone, and the 27B sat on the card until it was unloaded by hand (bookforge pc 1's report). The line hands every removed waiting session to `sessionqueue.settle_a_left_sessions_load`, which settles the card (on a thread, as SessionCloser.end does) only when the session's own load ended DONE and the resident is still the session's model; the settlement unloads nothing else holds, so an operator's load and a session still wanting the model keep it.

## 2.0.27 — 2026-10-25

- A local voice (a home manifest whose arm names a `path`, as a trainer's screening voice does) has a catalog row (`source` `local:<path>`, installed when its directory holds the files; pull and remove are refused by name as before), so the catalog and the tts candidates agree again. On 2026-10-25 training's omv10b-869 on the Mac was skipped by the catalog but offered by tts, and `GET /v1/settings` failed `500 catalog_incomplete`, blanking every client's pickers (Briefcase's LLM picker showed no models). And one class's disagreement no longer takes the document down: a candidate with no catalog row is left out of its own class's `local_model_choices`, said on the server log and under the new `choice_problems[<class>]` (`code`, `message`, `details`), and every other class draws. The SDK reads `SettingsDocument.choiceProblems` (`ChoiceProblem`).

## 2.0.26 — 2026-10-25

- Two Owen Morgan Higgs voices replace `owen` (Owen approved 2026-10-25): `owen-audiobook` (om_v10d ckpt-931, trained on God's People and Was Hitler an Atheist) at `owenmorgan/owen-audiobook-higgs-v3`, and `owen-youtube` (om_v10b ckpt-948, the same plus UJW) at `owenmorgan/owen-youtube-higgs-v3`, both private and following their `crucible` tag. Each repo's crucible-voice.toml carries its own ladder's facts (2026-10-25, 280 renders, PC sglang path): pace 16.37 and 16.49 chars/s, band 200-500 (0/116 in band), cap 1000 (the longest training row), sampling 0.8/0.95/50; not yet laddered on mlx-darwin. `owen` (owen-morgan-higgs-v3) is retired: its pin, seed revision and test fixture are gone; Crucible no longer knows `owen`, so its weights become an orphan folder, `<home>/voices/owen`; it was deleted on the PC and the Mac with the release, and any other machine deletes that folder by hand. The owen-morgan-higgs-v3 repo is deleted.

## 2.0.25 — 2026-10-25

- The Higgs prompting guide (`GET /v1/prompting/higgs-v3.md`) is current: the float32 codec decode and the hiss it ended (2.0.24) with its detector; Owen's ruling on which voices an app may use for its own work (`sigma` or an Owen Morgan voice as rendered; `deathstalker` only as a source converted with RVC); and how to render short lines (barks, dialogue), which sit below every fine-tune's measured band: one chunk per line, retake by `take`.

## 2.0.24 — 2026-10-25

- The hiss on every Higgs voice rendered on the PC is gone: narrator (BookForge dc05e7e7) starts sglang-omni with `--vocoder.factory.dtype float32`. sglang-omni's vocoder stage defaults to bfloat16 and narrator never set it, so the codec turned codes into audio in bf16, against the codec's own float32 config and its warning that its decode is unstable in bf16. Measured 2026-10-25 on identical Mistborn codes through sglang's own codec: bf16 lays a flat floor 15-18 dB above fp32 across 4-11 kHz (difference -64 dBFS under -29 dBFS speech); fp32 matches the Mac (MLX) and plain-PyTorch renders, and Owen confirmed it by ear. The tts env's narrator pin moves on both backends (the Mac's decode was never affected; it moves in lockstep).

## 2.0.23 — 2026-10-24

- A transcription's width (pieces at a time, Qwen3-ASR on vLLM) is planned from the smaller of the job's budget and the card's free memory as read at load, so a desktop holding more than its allowance narrows the width instead of failing the load `insufficient_memory`. On Victoria's 8 GiB laptop (2026-10-24) the desktop held 1.6-1.9 GiB against a 1.0 GiB allowance, and the six pieces planned from the allowance needed 6.7 GiB where about 6.1 GiB was free. The allowance still caps it: a freer card never widens the plan.
- Under WSL, an install, a pull or a module hands the guest's file cache of what it wrote back to Windows when it ends (`crucible/pagecache.py`: `sync`, then `posix_fadvise(DONTNEED)` on every file under the Crucible home and the pip, uv and Hugging Face download caches; no root, nothing stopped). On Victoria's laptop the VM held 7.6 GB after installing ASR, 0.9 GB of it processes, and her Godot and Blender jobs were killed for low memory; dropping the cache took it to 2.66 GB. Tasks say it in the server log, `crucible install` and `crucible models pull` print it. Measured on owens-pc's WSL: 504,317 files (375 GiB) in 24 s. A Linux box or a Mac keeps its cache.

## 2.0.22 — 2026-10-24

- Installing a package is one press (Owen, 2026-10-24: "click install package, and itll activate it in wsl and download the models. the user can pick which models they want to download"). The desktop app's Packages > Install opens a checklist of the package's models, each saying whether it runs on this card and why, with the one this server would use ticked; Install sends ONE `module` task that builds the env, downloads the ticked models and turns the type on, with one progress under the row. Before, Install built the env only and each model was a separate Download under Models. `GET /v1/capability/plan?job_type=` answers `models` (`id`, `usable`, `recommended`, `lines`) for it. On the command line the two steps stay (`crucible install <package>`, then `crucible models pull <id>`), and a pull whose package is not installed or not on now ends by saying so and naming the install command, instead of leaving the model unusable without a word.

## 2.0.21 — 2026-10-24

- Windows: Crucible starts at login from a `Crucible` value under the user's Run key (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run`), running `pythonw.exe <host>\launchers\crucible-tray.pyw`, instead of a `Startup\Crucible.lnk`. Python writes the value (`winreg`) and the launcher file itself, so registering starts no shell, and nothing runs code from a command line. On Victoria's laptop (2026-10-24, 2.0.20) Microsoft Defender blocked the old way as `Trojan:Win32/Commando.A!ml`: an inline `powershell -Command` writing a Startup shortcut to a hidden `pythonw.exe -c "<code>"`. The install stopped at `install-desktop` (`host_no_pack ... [WinError 5] Access is denied`) and the tray, which writes its login entry at every start, was blocked at every login. An install removes the old `Startup\Crucible.lnk`; `orchestrator --remove-startup` and `crucible uninstall` remove the value and any old shortcut. The Start Menu item runs a launcher file too (`launchers\crucible-app.pyw`).

## 2.0.20 — 2026-10-22

- A touch ends a queue session's 90 s `unused` window (Owen, 2026-10-22): an app with work of its own between opening and its first request touches the session, and from then on its `idle_s` runs from the last touch; a crashed app stops touching and still lets go, `idle`, at its `idle_s`. Found by Foundry's page reader on the PC: it opens its session so dots-ocr loads while it renders the book, a 968-page render took ~90 s, and the session was closed `unused` 32 s after a touch, unloading dots-ocr under the rendered book. `first_work_deadline` is null once the session is touched; the `unused` message names the touch.

## 2.0.19 — 2026-10-20

- A text model loaded without a stated context (a chat, a queue session, `load-model` with no `params.context`) now loads at the most this card affords when its manifest default does not fit, instead of being refused `insufficient_kv_cache`; it is refused only under 2048 tokens. The fit is made again on the card read after the eviction, and the engine starts at the smaller of the two. A stated `params.context` is still held to. The load's `done` reports `context` and `context_default`, and a queue session reports `context` (its `opened` event and `GET /v1/queue/sessions/{id}`), so a client sizes its work to what loaded. Found by Briefcase on the PC (2026-10-20): `generate` with `max_params_b` 27 picked `qwen3.8-27b-4bit`, which fits the verb's working context, and its load at the 16384 default was refused where the card afforded 14_247. The TypeScript SDK reads `QueueSessionState.context`.

## 2.0.18 — 2026-10-19

- Lip-dub on the Mac: `ltx-2.3-dubit` (Lightricks' Dub-It IC-LoRA on LTX-2.3, beta) re-makes a `video` job's one input, a reference video of a person talking, so they say the line the prompt quotes in a voice like theirs; the clip is the reference's length (rounded down to 8k+1, at most 193 frames, longer refused `video_reference_too_long`, never cut) at its exact frame rate, `reference_strength` sets how strongly it holds the picture, and `done.video` reports `reference` (frames used, rate, sound level) and `lora`. The transformer always streams. The PC refuses it `backend_unsupported`; references are sniffed (MP4, MOV, WebM/Matroska) and one without sound or picture is refused by name. A companion file already in place with its pinned sha256 is now kept by a pull rather than fetched again. The TypeScript SDK takes `reference` and reads `VideoResult.reference`/`lora`; prompting guide `ltx-2.3-dubit`.

## 2.0.17 — 2026-10-19

- A `video` job on the Mac can be made to a supplied soundtrack (audio-to-video, LTX-2's frozen-audio mode): send a WAV, FLAC, MP3 or Ogg as an input, alone or beside a start picture, and the picture is made to it (lips in sync with speech) with the sound kept exactly as sent and muxed as the clip's audio. Inputs are told apart by their bytes, so names are free. With no length the clip is as long as the soundtrack (rounded down to the frame grid); a shorter clip uses its first part and `done.video.soundtrack` says how much (`total_s`, `used_s`); a longer one is refused `video_soundtrack_too_short`. Both passes hold the audio frozen and run plain Euler (the 2.5 pack's ancestral first pass is switched off for it). The PC refuses a soundtrack `audio_to_video_unsupported` before anything loads (the manifest's per-arm `audio_to_video`). Modes `audio-to-video` and `image-audio-to-video`; the TypeScript SDK takes `soundtrack` and reads `VideoResult.soundtrack`. docs/VIDEO.md and the LTX-2.5 prompting guide say how to prompt it.

## 2.0.16 — 2026-10-18

- The API reference makes the prompting guides obvious: a "How to prompt each model" section near the top lists every guide with its models and link, and every job type and model route (chat, decide, embed, rerank, the TTS stream) says which guide is its own (**How to prompt it:**). The `/docs` page follows those links. The Jobs section no longer says the image job's prompting lives in docs/IMAGE.md.

## 2.0.15 — 2026-10-15

- Prompting guides, one per model or family (15): what each model's trainers and users say it expects, every claim cited and marked official or community. `GET /v1/prompting` lists them and `GET /v1/prompting/{name}.md` serves one, by guide name or any model id it covers; the files are `crucible/prompting/*.md`. The job docs' "Writing a prompt" sections now point at them (Owen's 2026-09-28 image lessons moved into the Qwen-Image guide). Doc fixes the research found: YuE2 runs on the Mac (AUDIO.md's table said no); YuE2's cfg 1.2 is an experiment, not a recommendation; the SDXL sampler is DPM++ 2M SDE Karras, as the code builds, not DPM++ SDE; Stable Audio Medium's cuda figure is the measured 6.8 GB; Qwen-Image's 1 MP cap is a memory budget, not where it draws best.

## 2.0.14 — 2026-10-13

- `key` / `meter` / `bpm` (2.0.13) refused every real yue2-infer: the worker's check for how tokens are drawn read `generate_tokens.__code__`, which on a real install is torch.no_grad's wrapper, not the body that calls `distribution`. It now reads the unwrapped function (`inspect.unwrap`), and the test stand-in is wrapped the same way, so the check is tested as it runs. Found on the first live run (the Mac, 2026-10-13: jobs 20aa3ef6, 53f7b49a).

## 2.0.13 — 2026-10-13

- yue2-3b songs take `key`, `meter` and `bpm` (Victoria asked 2026-10-13): a planned song's score header, fixed before YuE2 plans the rest. Measured on her laptop, minor-key tags came out major about half the time, 3/4 tags gave 6/8 in 5 of 22 and 76-84 BPM tags gave Q 124-145; the client (B-Sides) parses its own tags and sends explicit values, and Crucible reads no style text. `key` is one of ABC's 15 major and 15 minor keys as the yue2-music skill's tools spell them (no modes), `meter` `n/d` (1-16 beats over 2, 4, 8 or 16), `bpm` an integer 40-240; bad syntax is `400 invalid_params` naming the field, any of them beside `score` `400 audio_param_conflict` (a cover's score has its own header), and Stable Audio refuses them `audio_param_unsupported`. The worker writes the fixed `M:`, `Q:1/4=` and `K:` lines into the one scoring pass as those header lines begin (YuE2's native layout puts them at lines 2, 4 and 7): `yue2_worker.forced_header` replaces `yue2.sampling.distribution` for the one `pipe.plan` call (the installed package is not edited), limits each step of a fixed line to its one token and hands the stock distribution the rest, so `L:`, the voices and the body are the model's, written after the fixed fields, and the SymbolicPlan is `pipe.plan`'s own. One prefix, one prefill, one decode - no re-plan, no retry; a score that ends before a fixed line is recorded, not retried. An instrumental moves its melody to the instrument under the fixed header. `[audio] low_vram` scores through the same call. `done.audio.header` is `{key, meter, bpm}` as fixed (null where not sent) with `score`: the K, M and Q the rendered score states (every YuE2 song; null for Stable Audio); a kept request carries `settled.header`. yue2-3b's manifest takes them and its playground page lists them. The TypeScript SDK: `AudioOptions.key` / `meter` / `bpm`, `AudioResult.header` (null from an older server). docs/AUDIO.md "Key, meter and tempo"; `scripts/check-yue2-header-live.py` renders one song with key Em, meter 3/4, bpm 76 and reports the score's K, M and Q.

## 2.0.12 — 2026-10-12

- Inline PowerShell (`-Command` / `-EncodedCommand`: the Start Menu and startup shortcuts, the LAN rules) is no longer started with `-ExecutionPolicy Bypass`. The policy governs script files, not inline text, so the flag did nothing; on owens-pc (2026-10-12) Windows began refusing to start powershell.exe with it beside the shortcut script (`[WinError 5] Access is denied` at process creation), which failed `install-desktop` and the 2.0.11 deploy. `install.ps1` runs (`-File`, and the SDK running a downloaded install.ps1) keep it: there it is needed.

## 2.0.11 — 2026-10-12

- yue2-3b songs take a written CFG negative branch (Owen approved 2026-10-12): `negative_tags` and `negative_lyrics` (either alone; the one not sent is empty). With them the composing pass's negative is the song's own SongRequest with those tags and lyrics in place of its own - the same score (the plan's exact abc ids on both branches), cot, seed and cfg - instead of YuE2's stock negative (its instruction and the score alone); the positive branch is unchanged, and neither sent is the stock negative exactly as before. The words are the client's (B-Sides'); Crucible composes none. They need cfg above 1 (at cfg 1 no negative branch runs): sent with cfg 1, or with no cfg (yue2-3b's default is 1.0), they are refused `400 audio_param_conflict` with `{param, cfg}`; Stable Audio refuses them `audio_param_unsupported`. Any YuE2 song takes them: planned, a planned instrumental (built for the fixed score after the transfer) and a cover. The worker substitutes yue2-infer's `negative_prefix` for the one `generate_semantic` call (`yue2_worker.written_negative`; the installed package is not edited and its plan-prefix check still runs), refuses a yue2-infer that builds its negative another way, and refuses a negative that leaves the song no room in YuE2's context `negative_too_long` (the worker stays loaded). `done.audio.negative` is `{tags, lyrics}` or null, `done.audio.negative_prefix_tokens` the negative branch's length (null at cfg 1 and for Stable Audio), and a kept request carries `settled.negative`. Both are in the manifest's `takes` and on yue2-3b's playground page. Measured outside Crucible on the 3090 Ti, one seed each at cfg 2.0: Tool hummed either way, BB went from sung words to humming. The TypeScript SDK: `AudioOptions.negativeTags` / `negativeLyrics`, `AudioResult.negative` / `negativePrefixTokens` (null from an older server). docs/AUDIO.md "The negative branch"; `scripts/check-yue2-negative-live.py` renders one song stock and written at cfg 2.0.

## 2.0.10 — 2026-10-12

- `modules/storyboard.toml` and its generated `modules/storyboard.module.json`: the Storyboard app's module (asr, align, image, video; qwen3-asr-1.7b, qwen3-aligner, qwen-image-2.1, ltx-2.5-distilled), posted as a `module` task like B-Sides'.
- The `anthropic` upstream serves the current Claude models (Owen approved 2026-10-12, for Storyboard's `anthropic/<id>` chats). A `response_format` `json_schema` is now the Messages API's own structured output, `output_config.format` `{type: json_schema, schema}`, instead of a forced `structured_answer` tool, which Opus 5.5 and Fable 5.1 refuse with a 400 and which conflicts with thinking. `json_object`, which was silently dropped, is refused `400 upstream_param_unsupported` (the Messages API has no schema-less JSON mode). `reasoning_effort` (OpenAI's member) is sent as `output_config.effort` (`low`, `medium`, `high`, `xhigh`, `max`, each as itself; `none` and `minimal` have no equivalent and are refused). One table, `ANTHROPIC_MODEL_RULES`, keyed by model-id prefix and read from Anthropic's documentation, says per model whether it takes sampling parameters, structured output and which effort levels: a `temperature` (other than its default 1), `top_p` or `top_k` sent to a model that takes none (every current model but Opus 4.6, Sonnet 4.6, Opus 4.5, Sonnet 4.5, Haiku 4.5) and an effort it lacks are refused `400 upstream_param_unsupported` with `{upstream, param, model, rule, value | takes}` instead of being forwarded into a `502`; a model no row names is forwarded and Anthropic answers. Every member the translation does not read is refused `400 upstream_field_unsupported` by name, as the Ollama path does (`seed`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `tools`, `tool_choice`, `n` above 1, a system message after the conversation began, `tool` messages, a message `name`, other content parts, an image `detail`, a `json_schema.description`, ...), and what has a faithful form is translated: `max_completion_tokens` is `max_tokens` (said `request` in `X-Crucible-Sampling`; a `max_tokens` that is not a positive integer is refused, where it was replaced by 4096), leading `developer` messages join `system`, `image_url` parts become image blocks (a `data:` URL as base64, an http(s) address as a URL Anthropic fetches), `user` is `metadata.user_id`. An unsent `max_tokens` is still 4096, as `X-Crucible-Sampling` says. A stream with `stream_options.include_usage` ends with OpenAI's usage chunk from `message_start` and `message_delta`; usage counts the cache in `prompt_tokens` and reports `prompt_tokens_details.cached_tokens`. Stop reasons: `model_context_window_exceeded` is `length`, and a reason with no OpenAI word is relayed as Anthropic's (it was `stop`). An Anthropic stream that ends before `message_stop`, or with an `error` event, now gets an error frame and no `[DONE]` (it got `[DONE]`, so a cut answer read as whole). docs/API-CLI.md "The anthropic upstream"; `scripts/check-anthropic-live.py` is the first live run (three small calls through a server that already holds the key).
- A chat to a billed upstream (`anthropic`, `openai`) is sent again only when no connection was made (`ConnectError`, `ConnectTimeout`), so no byte of it can have reached the provider; a connection lost after that is `502 upstream_unreachable` saying it was not resent. It was sent up to five times on any lost connection, which contradicted the 429 refusal's "never retries a billed request" (that message now says what is true). Ollama's chats keep the lost-on-the-wire retry.
- The TypeScript SDK: `ChatOptions.reasoningEffort` (sent as `reasoning_effort`), `ChatOptions.onUsage` for `chatStream` (asks for `stream_options.include_usage` and hands over the usage chunk after the last delta; a stream that ends without one throws `CrucibleProtocolError`; `chat()` refuses it), and the codes `UPSTREAM_FIELD_UNSUPPORTED` and `UPSTREAM_PARAM_UNSUPPORTED` with their details types.

## 2.0.9 — 2026-10-12

- An install task for a job type whose env is already built no longer refuses `409 job_type_installed`: it skips the build and turns the type on through the same `enable <type>` steps a module takes (every type the env serves, so `install rvc` also turns on `denoise`), then the take-up, and ends `done`; with the type already on, every step is skipped. On owens-pc (2.0.8) a video job was refused `job_type_disabled` with the video env on disk, the install that refusal named was refused too, and only `crucible jobs enable video` by hand got out. Install-on-submit now does the same for a built env whose type is off instead of handing the refusal back. `job_type_installed` is gone from the server and the SDK.

## 2.0.8 — 2026-10-12

- `yue2-3b-instrumental` is removed (Owen, 2026-10-12: "lets remove the adapter/fine tune and go back to base for everything"). Through 2.0.7 on the same scores and seeds it sang more, not less: Iron Lanterns 37.5 s of voice, and real spoken words where yue2-3b only hummed (jobs eea1405a vs 37d6f141). Every song is yue2-3b again; b-sides.toml no longer names it. A server that pulled its adapter keeps the 0.14 GB file under models/yue2-3b/<backend>/instrumental-lora until it is removed by hand.

## 2.0.7 — 2026-10-12

- A new audio model, `yue2-3b-instrumental` (Owen signed off 2026-10-12; PC only): yue2-3b's weights plus Mothersuperior's instrumental adapter (`YuE2-instrumental-cot-full-loras` at `947f2f4b`, the bfloat16 file, sha256 `e408fd31…`, rank 64 on the 7 attention and MLP linears of all 28 layers), so a YuE2 instrumental stops inventing a singer (B-Sides measured 80 s of voice down to 7.5 s on Iron Lanterns, 13.5 s to 0 s three of three on a soul/Hammond piece). The rule is the manifest's (`[backends.cuda-linux.adapter]`, `applies_to = ["compose"]`): the score is planned on the base and its melody moved to the instrument as before, then `W += B @ A` is folded in place into the copies on the card for composing and synthesis only - and into every copy that arrives while it is folded, which is what keeps `[audio] low_vram` right - and afterwards each weight is pointed back at its host home, so the base is restored exactly, also when composing raises; never on disk, no second copy of any weight, 0.14 GB of host memory for the adapter. It takes what a yue2-3b instrumental takes with `instrumental: true` on every request; anything else, a sung cover included, is `400 instrumental_only` with `{param, sung_model}`. The worker re-hashes the adapter at load; `done.audio.adapter` records its repo, revision, sha256 and `applied_to: ["compose"]` and the server fails the song `worker_failed` if the worker's account differs from the manifest; `done.audio.weights_of` names the base (both null for every other model, yue2-3b's behaviour unchanged). An audio manifest can now say `weights_of` (pulling it with the base present downloads only its own companions, into the base's folder; removing the base is refused `weights_shared` while it is pulled; its catalogue row has `shares_weights_of` and `expected_bytes` = its own companions when the base is here) and `instrumental_only` (the playground's switch is fixed on). Switching between yue2-3b and yue2-3b-instrumental reloads the worker: residency keys on the model id. B-Sides' module adds it as a subject (docs/AUDIO.md "yue2-3b-instrumental"; `scripts/check-yue2-instrumental-live.py` is the first render on a card).

## 2.0.6 — 2026-10-11

- `denoise` takes `hop_s` (Owen, 2026-10-11, on B-Sides' vocal strip: "i can still hear the voice peeking through... i can totally tell where its being removed"): the seconds between the starts of two of the separator's windows, a float from 0.5 up to the separator's own default (8 for every one), refused `400 denoise_hop_out_of_range` with `{hop_s, min, max, model}` outside it. A job that sends none runs at the manifest's `hop_s`, as before. The hop is set on the resident model for each separate request rather than at load, so one loaded separator serves jobs at different hops with no reload; the worker refuses a model audio-separator does not load as a Roformer (whose MDXC path reads the same `overlap` as a count). The `done` event's `separated` adds `hop_s`, `hop_s_default`, `window_s` (the model's window, from its config) and `windows_said`, and the event adds `primary_is` and `secondary_is`, what each stem is. `NO_PARAMS` names the three params. Which stem is primary is now read off the LAST parenthesised label of each stem's name, so an input already named `song_(Instrumental)_…` (a chained instrumental) is not counted twice.
- Three new separators, pinned from `Politrees/UVR_resources` at `929e057b` with sha256-checked checkpoints and configs: `instrumental-roformer-becruily` (becruily's Mel-Band Roformer Instrumental; primary `(Instrumental)`, then `(Vocals)`), `instrumental-roformer-unwa-v1e` (unwa's Kim Inst V1e; primary `(other)`, the instrumental, then `(vocals)`) and `bleed-suppressor-roformer` (unwa and 97chris's Bleed Suppressor V1, a second pass over an instrumental; primary `(Instrumental)`, then `(Bleed)`, 8 s windows). Memory is declared as every separator's (the checkpoint plus 1.5 GiB; the same dim 384, depth 6 architecture as `vocals-roformer`), not measured; none has run on a card yet. Their authors state no licence and the mirror is MIT-tagged as a whole; Owen rules on use (docs/API-CLI.md). `crucible denoise pull <id>`, a `pull` task's `{"kind": "denoise", "id": …}` and the catalog take them as they take the other two.
- A denoise manifest now requires `primary_is`, `secondary_is` and `licence`; `crucible denoise list --json` shows them with `hop_s`.

## 2.0.5 — 2026-10-11

- An install or module task is no longer refused `409 server_busy` while something holds the card (Victoria's laptop, 2026-10-11: B-Sides' module was refused for as long as her albums rendered). It is accepted and runs at once beside the work, because what it needed the card for was the whole-registry swap at its end, and that is gone: every task now ends in the additive take-up install-on-submit already used, which adds the job types it turned on and replaces no plugin a job is running on (a flag turned off is still honoured by the doors at once). With it go the second-read `reload_refused` failure, the operator-door `server_busy` (`CardHeldDetails`), and in the SDK the parsing into `CrucibleCardHeld` (the class stays, deprecated, so apps that name it compile). One task at a time (`409 task_busy`) is unchanged.
- A module turns on the job type that serves each thing it puts on the server, as a step of its own (`enable <type>`, through the door `PUT /v1/settings/jobs/{type}` uses): the named type for an install, the class's type for a need, the subject's own type for a subject. A `denoise` separator pulled into an `rvc` env that was already built left `[jobs] enable_denoise` off, and B-Sides had to turn it on itself. A type already on is skipped; a refusal (`job_type_cannot_hold`, `env_not_built`, `job_type_undecided`) is a `skipped` event and `unmet` rows, and the module still ends `done`.
- A module judges its job types and subjects against THIS card before installing anything (Owen, 2026-10-11: "crucible should intelligently know which things will fit on the gpu and which wont"): an env nothing of which runs here is not built, a subject that cannot run here is not downloaded, each said in a `skipped` event and in the task's `unmet` with the fit plan's own lines (`installplan.install_plan` / `subject_plan` on `installplan.live_decisions`, the decisions install-on-submit already reads); the rest goes on. Every `unmet` row now carries `entry`, the module step it came from (the SDK's `UnmetNeed.entry`). `modules/b-sides.toml` adds the `audio` job type and `yue2-3b` (Owen: "ask the crucible server to install the rvc and the yue packages"); its tag model stays out (B-Sides names it itself, and a `generate` need resolves the server's own pick, which a ceiling caps but never raises).
- The Windows control door's `GET /v1/info` now says `"features": []`. It serves none of the API's features, and it left the key out, which every reader of /v1/info requires: the SDK's `info()` threw against the door (found by the 2.0.4 SDK audit).
- YuE2 covers (Owen, 2026-10-11): an `audio` job on `yue2-3b` takes a given score instead of planning one. `score` names the job's one input (YuE2's two-voice ABC, uploaded or `{"artifact": {"job_id", "name"}}` of a held job, such as the `score` job's). With `instrumental: true` its Vocal melody moves to the instrument (the vendored skill's `convert_score` and `validate_score`) and is rendered with the score's section tags, nothing sung; without it the melody is sung with the client's `lyrics`, written to the score's phrases (upstream's "cover from a score"). `chords` (`keep`/`strip`; null keeps them for an instrumental, strips them for a sung cover) decides cot `full` or `melody`. Beside a score, `planning_lyrics`, `planning_set` and a length range are refused `audio_param_conflict`; an instrumental cover refuses `lyrics`, and a sung one without words to sing is `audio_param_missing`. Before YuE2 loads, a score the skill's parser refuses fails `score_invalid` (its reason in the message) and one past 360 s `score_too_long`; the worker refuses one past the 4096-token planning budget `score_too_many_tokens` and stays loaded (a new non-fatal `audiocore.Refused`). Strictly one pass. The job keeps `given-score.abc` beside the rendered `score.abc`, and `audio.cover` records the kind, source (`upload`/`reference`), cot, chords, `score_tokens` and `score_seconds` (docs/AUDIO.md "Covers"). Every job with inputs now records where each came from in `input-sources.json` beside `inputs/` (`JobContext.input_sources`). The TypeScript SDK's `audio()` takes `score` (any `JobInput`: `{blobId}`, `{inline}` or `artifactRef()`), `scoreName` (default `score.abc`, sent as `params.score`) and `chords`, and `readAudioResult` reads `cover` (null for a song that is not one, and from an older server that sends no key).
- A new job type, `score` (with `load-score`, `unload-score`, the resident kind `score transcriber`, capability class `score`, and its own worker env `score`): a recorded song in, a YuE2-native ABC score out, so an app can make covers (Owen, 2026-10-11). SheetSage2 (m-a-p/SheetSage2 at 32c7c747) on its MERT-v2-FullSong encoder (a hash-verified companion at d8ba1c74, 2.53 GB) transcribes the song in 300 s windows; the server decodes the one input with its own ffmpeg first, so `invalid_inputs`, `audio_undecodable`, `audio_too_short` and `audio_too_long` (past 360 s, the longest song YuE2 composes; `start_s` and `max_seconds` crop) are said before anything loads or is evicted. Its section labels (`silence`, `post-chorus`, `rap`, `solo`, `intro and verse`, ...) are mapped onto YuE2's eight by a fixed table and repeats merged, every decision recorded; the score must parse with YuE2's own parser and its instrumental form (the sung melody moved to the instrument voice, as YuE's cover skill does) must pass YuE2's `validate_score`, or the job fails `score_label_unknown` / `score_not_yue2_native` (`score_not_transcribed` when SheetSage2 writes none) and keeps SheetSage2's score. Artifacts `score.abc`, `instrumental.abc`, `sheetsage2.abc`, `transcription.mid`, `score.json`; `done.score` carries SheetSage2's warnings, each window's tokens against its 5,120-token limit, the label record and checks, each score's nominal seconds, bars and characters, peak memory and seconds. `keep_harmony` keeps the chords (SheetSage2's `full` task; the default is `melody-full`). Env: SheetSage2's own pins (torch 2.8.0, transformers 4.45.2, numpy 1.24.3) for Python 3.11 on both backends. Memory is declared (6 GB CUDA, 8 GB Mac), nothing has run on a card yet, and the Mac (MPS) is unverified; `scripts/check-score-live.py` is the first real run. CC BY-NC 4.0 weights; the remote code's licence is unstated (docs/SCORE.md).

## 2.0.4 — 2026-10-11

- `denoise` takes any audio ffmpeg decodes at any rate (B-Sides' 48 kHz YuE2 songs, Owen 2026-10-11): an input that is not WAV/FLAC at the separator's 44.1 kHz is decoded with Crucible's ffmpeg and resampled with soxr, and every stem is resampled back to the input's rate and exact frame count; the `done` event's `input` and `separated` say what was done. A new `format` param (`wav` default, `flac`, `mp3`) encodes each stem as an audio job encodes a song (`workerio.write_audio`, now shared); the separator itself always works on lossless WAV. A stem audio-separator skips as near-silent (its writer logs the warning and writes nothing, as for a clean instrumental's vocals) is returned as digital silence and named in `separated.silent_stems`, instead of failing `denoise_primary_stem_missing`; a stem missing with no such warning still fails. Denoise now needs ffmpeg and ffprobe (`ffmpeg_missing`), which `crucible install rvc` places. docs/API-CLI.md shows the render → denoise chain by held-artifact reference.
- The SDK reads `waiting_for.next_check_at` as nullable (`QueueWaitingFor.nextCheckAt: string | null`): a call kept behind a resident model's calls (`keeping_calls_together`, since 1.0.125) has no time to be checked again and the server sends null, which made every `activity()` and `queue()` with such a call in the line throw `CrucibleProtocolError` (B-Sides on 1.0.140 against 2.0.2).
- The SDK reads a chat's `finish_reason` as nullable (`ChatResponse.finishReason: string | null`): an Ollama upstream answer with no `done_reason` is relayed with null, and `chat()` refused a whole answer over it.
- `chatStream()` throws a mid-stream `data: {"error": ...}` frame (the server writes them for an Ollama or Anthropic upstream) as `CrucibleServerError` with the upstream's own message and code (`stream_error` when it names none), where it threw a protocol error about a missing `choices`.
- A server stopping can no longer send `server.stopping` with a null `reason`: `EventHub.stop` sets the reason before the flag a stream reads without the lock.
- `tests/test_sdk_response_shapes.py` now also checks that every field a response model allows to be null (or absent) is read by the SDK with an accessor that tolerates it, and covers `QueueWaitingFor`.
- `modules/b-sides.toml` and its generated `modules/b-sides.module.json`: the `rvc` env (which the `denoise` job type runs in) and the `vocals-roformer` separator.

## 2.0.3 — 2026-10-11

- A queue session waiting with only an `act` (no model) now holds the model this server registered for that act, so closing the session before it no longer unloads the model it is about to run on. B-Sides opens its album sessions with `act: "generate"` and no model; on Victoria's laptop (2026-10-11, 20:59-21:06Z) each close unloaded qwen3.5-4b-8bit while the next three sessions waited for it, and every album reloaded it (~70 s each for ~1.5 s of chat). An act that is not a verb, or a verb with nothing registered, still holds nothing.

## 2.0.2 — 2026-10-11

- A token is optional, like Ollama (Owen, 2026-10-11: "lets make it so b sides and any other claude agent is capable of making calls to crucible without requiring the access token"). `[auth] mode = "none"` lets every route answer without `Authorization` and ignores a bearer sent anyway, right or wrong; `"token"` is today's lock. A new `crucible init` writes `"none"` (`--auth token` for the lock); a config without the key keeps `"token"`, so the four servers change only when switched with `crucible auth none` (or `auth` in `PUT /v1/settings`, or the operator page's Settings), live from the next request. `GET /v1/ping` and `GET /v1/info` say `auth`. With `none`, `/v1/setup` and an approved pairing answer `token: null` and token-less pairing lines (`crucible://name@host:port/`), pairing needs no approval, and token rotation is refused `auth_off`. `crucible api --url <url>` alone sends no token, `crucible pair` against such a server saves a line at once, the SDK's `token` is optional (`Ping.auth`, `ServerSetup.auth`, `Pairing.token: string | null`), and the operator page does not ask. The `426 api_version_required` message names the `X-Crucible-Api` header and the curl flag (docs/DESIGN.md section 9).

## 2.0.1 — 2026-10-11

- An update now re-places every pinned host tool an installed job type uses whose stamp differs from the release's pin (llama-server for an installed llm env on cuda-linux; ffmpeg, the C compiler and the speech detector as `crucible install` places them), through a new `crucible env tools` and the installers' `env-tools` step after `env-patch-llm`; a tool that cannot be placed fails the update by name. Before, only `crucible install` placed them, so the llama-server pin moved in 1.0.132 never reached Victoria's laptop through any update up to 2.0.0, whose installer said ready while `crucible doctor` said llama.cpp was not placed.
- The done record's `notes.planned_score` for an instrumental YuE2 song is renamed `notes.score_before_transfer`: it is the score YuE2 first wrote, before the vocal melody moved to the instrument, and a reader took its Vocal notes for what was rendered (Mac job 65c4d936, whose rendered score.abc has none). The rendered score is the job's `score.abc`.
- Verb-addressed chat (docs/VERB-SIZING.md rule 8, phase 2's door): a chat may leave `model` out (or send it null) and send `verb` (`generate`, the default, or `clean`, `translate`, `simplify`, `analysis`) and `max_params_b`, a ceiling in billions of parameters; the reply's `model` names the model chosen, and the chat is otherwise served exactly as one naming it (structured output, `json_whitespace`, residency: it waits in the line and its model is loaded, or `"queue": false` refuses `model_not_resident`). The same choice opens a queue session (`max_params_b` beside `act`; the ticket now carries `model`) and loads a model (`load-model`'s `params.verb` and `params.max_params_b`). Beside a model, `verb` holds it to the verb's lineup and fit. **The ceiling caps this server's own pick and never raises it** (Owen, 2026-10-11): the verb's registered model (the Settings choice, else Crucible's pick) is kept when it is at or below the ceiling, and only a pick above it is replaced by the biggest that fits at or below it, most parameters then highest precision. So "at most 4B" is `qwen3.5-4b` (bf16) on the PC and the Mac, and Victoria's `qwen3.5-4b-8bit` stays hers. This changes embed and rerank too: a ceiling at or above their registered model now keeps it (and a smaller Settings choice), where it used to re-pick, and a ceiling needs the capability record (`capability_undecided` without one). A model and a ceiling in one request are refused `model_with_ceiling` at every door (embed and rerank used to ignore the ceiling). Refused by name: `unknown_verb`, `verb_not_for_chat`, `verb_not_sized`, `nothing_fits_ceiling`. A chat that names no model on a server with no capability record is now `503 capability_undecided` (it was `400 model_required`). `GET /v1/info` `verbs` lists the chat verbs with their registered models, feature `chat.verbs`; the chat route's body is documented in docs/API.md. `crucible api chat` takes `--verb` and `--max-params-b`, `crucible api session open` `--max-params-b`. The job-type hook `registered_model()` becomes `choose_model(model, params)`. The SDK's `ChatOptions.model` is optional with `verb` and `maxParamsB`, `SessionOptions` and `fleetSession` take `maxParamsB`, `CrucibleSession.model` names the model it opened with, and `loadModel(null, {verb, maxParamsB})`.
- `GET /v1/resolve` previews which model a request would be served by, with nothing loaded: its query is the request's own choosing fields (`verb`, default `generate`; `model`; `max_params_b`; `form`; `images` for decide) and it calls the same function each door chooses with (chat, decide, embed, rerank, image). It answers the `model`, its `source` (`model`, `max_params_b`, `settings`, `auto`), `params_b`, `bits`, `engine`, `form`, `installed`, `resident`, its `fit` with the numbers, and `facts` (a text model's `GET /v1/models` row; an image model's playground facts: native size, `quality_min_side`, defaults, negative prompt), or under `refused` the status, code, message and details the door itself would send. Feature `resolve`; `crucible api resolve`; the SDK's `resolve({verb, model, maxParamsB, form, images})` (docs/VERB-SIZING.md section 11).
- The chat door logs one stderr line per completion, streamed or not, as decide, embed and rerank do: the model and how it was chosen (named, ceiling, server pick), the client, waited and answered ms, prompt, cached and completion tokens, `finish_reason`, `max_tokens` and the response format. Never the messages or the answer (Victoria's laptop had a truncated B-Sides chat the server could not explain).

## 2.0.0 — 2026-10-11

- An install a queue session's item is waiting on now holds the session: an item refused `409 installing` (an environment install, a model pull, or another task ahead of it) is in the session's `in_flight` (`kind: "install"`) from that refusal until the task ends, done or failed, and the session's `idle_s` then runs from the task's end. Before, B-Sides' 180 s session could close `idle` partway through a multi-GB pull on Victoria's laptop; no touch is needed (docs/QUEUE.md "How a session ends").
- A queue session that sends no work within 90 s of opening closes `unused`, whatever `idle_s` it asked for; after its first piece of work it has its own `idle_s` as before (Owen, 2026-10-11, after a B-Sides session orphaned by its app restarting held Victoria's only slot, with nothing resident, for its whole `idle_s` while YuE2 jobs and other sessions waited). The window starts when the session opens, after the load of the `model` it asked for, never while it waits in the line. Work is any of its items, explicit or implicit, counted on arrival (a refused or waiting item counts, a `load-model` counts, anything of its in flight counts); a touch does not. 90 s is fixed (`FIRST_WORK_S`), not a client option. The close says so everywhere: the session's events stream (`closed {reason: "unused", message}`), `GET /v1/queue/sessions/{id}` (`reason`, `message`, and a new `first_work_deadline` while it applies), any later request naming it (`409 session_closed`, `details.reason: "unused"`, "closed (unused): it sent no work within 90 s of opening"), `GET /v1/events` `session.closed`, the server log, and the desktop app and Queue panel's countdown. The SDK's `QueueSessionReason` adds `unused` and `QueueSessionState` reads `firstWorkDeadline` (docs/QUEUE.md "How a session ends").
- A vLLM load that evicts another model no longer starts vLLM on a budget the card does not have. The load planned its `--gpu-memory-utilization` BEFORE the eviction, from the card's free memory plus the resident's reclaimable figure (its manifest estimate or load-time measurement, not what it held then), and on an 8 GiB card that sum passed what the idle card has: Victoria's 3070 (1.0.140, jobs 3e27dab7 and a2640dc7) had yue2-3b resident, qwen3.5-4b-8bit got the whole 7.0 GiB the allowance leaves (0.875), and vLLM, seeing the idle card's 6.95 GiB once yue2 had gone, refused to start; with nothing to evict the same load was fine. The budget vLLM is started with is now planned after the eviction from the card as read once its free memory has stopped rising (`accelerator.read_settled_state`: two readings 0.5 s apart, at most 30 s, then the latest reading, said), with nothing left to reclaim; the pre-eviction plan is only the forecast that refuses `insufficient_kv_cache` before anything is evicted, and counts back no more than the card has in use. A card that, after the eviction, cannot hold the cache fails the load `insufficient_kv_cache` without starting vLLM. Every vLLM load goes through it (load-model, so sessions, queued chats and install-on-submit); llama-server and MLX loads size nothing from free memory, and the ladder's vllm rung plans with nothing to evict. `scripts/check-vllm-budget-after-eviction.py` loads one model then a vLLM model N times on a server and checks each plan's free memory against the idle card's.

## 1.0.141 — 2026-10-11

- `crucible ladder`'s vllm rung no longer calls its own engine "another process": the card watch checked the compute-app list against the API server's pid only, and vLLM v1 does its CUDA work in an EngineCore child (a multiprocessing `Process`, no setsid), so every run was `interrupted` with a new pid (Victoria's 3070, 1.0.140). The watch now counts every process in the sessions the rung's own processes lead, the attribution the load guard already makes, and keeps those sessions after the API server exits while its EngineCore lets go. A process in another session is still foreign. Under WSL2 the guest's nvidia-smi lists the VM's own CUDA processes by guest pid as `[Not Found]` with no memory (measured on the PC) and never lists Windows processes, so a foreign process inside the VM is still caught and one on the Windows side is not; the watch's `contention` record says so (`process_memory_reported`, `windows_side_unseen`, replacing `compute_apps_visible`) and counts samples it could not read (`unread_samples`).

## 1.0.140 — 2026-10-10

- A YuE2 song is made in one pass again, always: one score, one render (Owen, 2026-10-10: "strictly one pass"; "dont rely on lyrics to determine length"). `min_duration_s` and `max_duration_s` are now a length to aim at, never a refusal: a pool-planned instrumental's set (the seed's or `planning_set`'s) is still sized toward the range by whole sections before its one score (8.6 s a planning line; 21 scores now run 4.7 to 14.4, median 8.9), and every other song is made from its words as sent with the range only recorded (a `note` says so). Gone: the score re-plans and their budget, `song_length_out_of_range`, `instrumental_length_not_reached`, `score_length_unreadable`, the kept request's `refused`, and the `details` on a job failure that only they used. `audio.length` is one record: the range, `sized`, the `body_sections`, `structure` and `lines` sized to, `score_seconds`, `score`, `unread`, `in_range` (no `attempts`); the SDK's `AudioLength` follows (`AudioLengthAttempt` and `JobFailure.details` removed). The 1.0.137 card check: the audio ran 0.959 to 0.982 of its score; 2 of 6 first scores landed in their range and the rest missed by 4.6 to 21.3 s. `scripts/check-song-length.py` reports one row per song and the in-range rate and mean miss, failing only on errors (docs/AUDIO.md "Song length").

## 1.0.139 — 2026-10-10

- `crucible models pull` takes an image model again (`dreamshaper-xl-lightning`, `qwen-image-2.1`): it read `spec.form`, which only a chat model's spec has, and died with AttributeError — the install step for the 8 GiB image rung.

## 1.0.138 — 2026-10-10

- The `image` verb has a small rung for 8 GiB CUDA cards: `dreamshaper-xl-lightning` (DreamShaper XL Lightning, SDXL), the whole pipeline resident with its UNet stored as fp8 and computed in fp16, 6 steps, about 3 s a 1024x1024 picture, 7.3 GB estimated (measured on the PC held to a laptop card's room). The capability pick takes the biggest that fits, so the PC and the Mac keep `qwen-image-2.1` and Victoria's laptop gets DreamShaper; `crucible models pull dreamshaper-xl-lightning` fetches only it (7.1 GB with its fp16-safe VAE, a hash-verified companion) and never Qwen-Image. CUDA only; it takes no input image or mask (`image_to_image_unsupported`, `inpaint_unsupported`, naming the models that do). An image job may now leave `model` out and is served by the model this server registered for the verb (run `crucible capability --write` once after the deploy). Size, steps, guidance and the negative prompt default per model: width and height left out (both) are the model's native size (1024x1024 for both), steps 40 or 6, guidance 1.0 or 2.0, and DreamShaper's default negative prompt keeps text off the picture at no extra cost. `GET /v1/playground` publishes each image model's `facts` (native size, `quality_min_side` below which it degrades: 256 for Qwen-Image, 768 for DreamShaper, defaults, and `negative_prompt` with `costs_extra_pass`) and marks the server's pick `registered`, listed first among image pages. `done.image` adds `pipeline`, `storage_dtype`, `scheduler` and `negative_prompt_is_default`. The SDK's `image()` takes no model, `PlaygroundPage` reads `registered` and `facts` (`ImageFacts`), and `ImageResult` the new fields (docs/IMAGE.md "Which model, and its sizes", "Negative prompts"; docs/internals/image.md "The small rung").

## 1.0.137 — 2026-10-10

- `crucible api embed` and `crucible api rerank`: the retrieval verbs from the CLI (docs/API-CLI.md); the OpenAI- and Cohere-shaped twins are listed as the same handlers.
- A YuE2 song can be asked for a length range: `min_duration_s` and `max_duration_s` (either alone, 30 to 360 s; Stable Audio refuses both, `audio_param_unsupported`: it makes exactly `duration_s`). After the score and before anything is composed, Crucible reads the score's nominal length (its bars at its tempo, read as written by `crucible/jobs/audio/scorelength.py`, which equals the yue2-music skill's `nominal_duration_seconds` on every score that skill accepts and also reads the ones it refuses; on the PC's first nine instrumentals the audio ran 0.943 to 1.069 of it, median 0.987). An instrumental planned from the server's pool is grown or cut by whole sections of its set, aimed first at 8.6 s of score a planning line and then at the request's own measured rate, and its score alone re-planned, at most 3 scores, then `instrumental_length_not_reached` with every attempt's lines and seconds (plans kept in `failed-plan/attempt-N/`); the same seed plans the same attempts. A song planned from the client's words (sung `lyrics`, its own `planning_lyrics`, section-tag `lyrics`) is never altered: outside the range it fails `song_length_out_of_range` before composing, the worker answers it and lives on (a queue session holding YuE2 keeps it on the card for the resend), and the job's `error.details` carries `score_seconds`, the range, `direction`, `ratio_needed` and `ratio_to_middle`. A job failure may now carry `details` (`JobFailure.details`, absent otherwise). Every song's `done` record carries `audio.length` (`score_seconds`, the range, `in_range`, every attempt), `audio.planning_lyrics` says `requested` and `resized`, a kept request's `settled.length_range` the range. New param `planning_set` names a pool set for an instrumental (an album spreads structures by track instead of `seed mod 10`; only with `instrumental: true`, never beside `planning_lyrics` or `lyrics`, `audio_param_conflict`; an unknown id is `planning_set_unknown` naming the ids); the ids are the `planning_set` options on `GET /v1/playground`. The SDK's `AudioOptions` takes `minDurationS`, `maxDurationS` and `planningSet`, `AudioResult.length` reads the record, and `JobFailure.details` the refusal's facts. `scripts/check-song-length.py` renders instrumentals across ranges on a card and reports each score's attempts, nominal against actual seconds (docs/AUDIO.md "Song length").
- docs/RETRIEVAL.md says which reranker suits which job, measured: the dedicated reranker for query-to-passage retrieval; a decide model (qwen3.5-9b) for short items such as tags judged against a long description, where the dedicated reranker could not separate good from junk (Content Studio, 2026-10-10).

## 1.0.136 — 2026-10-10

- An instrumental whose score ended but which the instrument transfer refuses (the skill's checks: a bar longer than its meter, the first planning-lyrics song on the PC) now keeps the plan in `failed-plan/` too and says the skill's own error; `scripts/check-instrumental-planning.py` prints a failed song instead of stopping.

## 1.0.135 — 2026-10-10

- `scripts/check-embed-rerank-live.py`: the batch check holds the measured tolerance (a short text padded beside a long one reads cosine 0.99989 of itself alone on the Mac), and docs/RETRIEVAL.md states the measured figure.
- A YuE2 instrumental is now planned from planning lyrics: words its score is planned from and never sung, so the melody has a sung song's bounded phrases before it moves to the instrument (YuE2 then re-plans from the fixed score with section tags only, as before). Planned from empty sections, nothing bounded the score: on Victoria's 8 GiB laptop 4 of 13 instrumentals ran it to its 4096-token cap and failed, and the rest scored 1023 to 3911 tokens where sung songs score 1800 to 2600. A client may send its own as the new param `planning_lyrics` (only with `instrumental: true` and never beside `lyrics`, both `audio_param_conflict`; section tags from YuE2's vocabulary, never the same tag twice in a row, at least one line of words, at most 36 lines and 2000 characters, else `invalid_params` saying why; `audio_param_unsupported` on Stable Audio). Without them, and without section-tag `lyrics`, the server picks one of ten original sets in `crucible/audio/planning/yue2.toml` from the seed (set `seed mod 10`), each a different structure sized like B-Sides' sung songs, so the same params and seed plan the same song. `audio.planning_lyrics` in the `done` event and `settled.planning_lyrics` in a kept request say which (`{source: pool|request, id, lyrics}`). The SDK's `AudioOptions` takes `planningLyrics` and `AudioResult` reads `planningLyrics`. `scripts/check-instrumental-planning.py` renders N pool instrumentals on a card and reports score tokens, how each stage ended and the audio's length (docs/AUDIO.md "Planning lyrics").

## 1.0.134 — 2026-10-10

- Rerank's token counts are honest on the Mac. `tokens.total` is every document's prompt with its query, as llama-server is sent it, and `tokens.cached` is what no pass read again, so `total - cached` is what the engine read. On the Mac (1.0.133) a rerank reported its query once per document and 0 cached, although it read the query once (a ~2,500-token query: 1 document ran 3.8 s, 20 documents 6.9 s). The Mac's items route says per question what its passes read (`read_tokens`, `ITEMS_VERSION` 7; the engine re-patches its env at start). A likelihood decision on the Mac now counts each candidate's prompt to its boundary, as on llama-server, and its `cached_tokens` the same way.
- `scripts/check-embed-rerank-live.py`: check 4 compares each encoding against a float call of the same batch (a text embedded beside another reads up to ~1.4e-3 off itself alone on the Mac, which is the batch, not the encoding) and checks the two are the same vector to cosine search; check 6 checks `total - cached` is less than the documents' prompts (the query read once), and is skipped on vLLM, which re-reads it.
- `docs/RETRIEVAL.md`: how to use embed and rerank, for app authors. Covers installing the package, curl, TypeScript and OpenAI-client examples, the fingerprint, base64 decoding, cutoffs and reranking with a decide model. It also gives the measured costs: a model nothing holds is unloaded after each call, so an unheld call reloads it first, inside `timing_ms.queued` (~3 s on the Mac), and a run of calls should hold a queue session. The same text in another batch differs slightly on the Mac under the same fingerprint. The reference sections, the SDK README and the route docs link to it.

## 1.0.133 — 2026-10-10

- An instrumental whose score comes back unusable now says which way it failed (`truncated`: it ran to the score's token cap without ending, or `empty`: the model ended it with no score, with the token count) and keeps the plan YuE2 wrote (tokens, timing, how it ended) in the job's `failed-plan/` beside its kept request. Victoria's two-album run had 2 of ~11 instrumentals fail there with nothing saying why. Nothing re-runs it.
- Two new verbs, `embed` and `rerank`, in an optional package: `crucible install retrieval` pulls Qwen3-Embedding-8B and Qwen3-Reranker-8B at bf16 (about 16 GB each; the PC runs both as GGUFs on llama-server, the Mac as Qwen's safetensors on mlx-lm; on the PC's card they swap, they do not stay loaded together) and records `[packages] retrieval = true`; a server without it refuses both by name (`409 package_not_installed`) and never pulls them, `load-model` and install-on-submit included. `POST /v1/embed` turns up to 256 texts into unit-length vectors: `input_type` `query` (the model's instruction prefix, with an optional `instruction`) or `document`, an optional Matryoshka `dimensions` (32 to 4096), `encoding_format` `float`, `base64` or `base64_float16`. Every answer names what wrote the vectors in `model.fingerprint` (model, weights revision and file, engine build, Crucible's scheme); an app stores it with the vectors and sends it back as `fingerprint`, and a server that would write anything else refuses `409 fingerprint_mismatch` instead of mixing incomparable vectors. `POST /v1/rerank` scores one query against up to 256 documents: P(yes) against P(no) under the model's own prompt (Crucible's, never the app's), in document order and sorted, on the decide door's likelihood machinery, so llama-server, mlx-lm and vLLM all serve it; the query is read once where the engine keeps a cache. Any decide model reranks too when named (`model: "qwen3.5-9b"`, Crucible's general template), with no package. Compatible routes: `POST /v1/openai/embeddings` (OpenAI's shape) and `POST /v1/openai/rerank` (Cohere's and Jina's, `top_n`, `return_documents`), each also under `/openai/v1/`. Both verbs follow the sizing ruling: `model`, then `max_params_b`, then Settings, then the automatic pick; a named model that does not fit is refused `model_does_not_fit`, never swapped. `GET /v1/models` rows carry `verbs`, `package`, `embed` and `rerank` (dimensions, templates, limits), `GET /v1/info` carries `verbs`; features `embed`, `embed.openai`, `rerank`, `rerank.compat`, `packages`. An embedding model is refused at the chat and decide doors (`model_embeds_only`). The Mac's items route is `ITEMS_VERSION = 6` and a new patch (`mlx-lm-qwen3-bare-checkpoint`) lets mlx-lm read Qwen3-Embedding's bare-transformer checkpoint; both apply themselves at the next engine start (docs/internals/api.md "Embed", "Rerank"; docs/VERB-SIZING.md section 9). The SDK has `embed()` and `rerank()` (`EmbedRequest`, `RerankRequest`, their responses, `decodeEmbedding` for the base64 encodings), and reads `ModelInfo.verbs`, `package`, `packageInstalled`, `embed`, `rerank` and `ServerInfo.verbs` (null from an older server).
- An audio job (a song) that fails, is cancelled or is interrupted can now be run again: from the moment it starts it keeps its request on disk (`request.json` in the job's directory, `request` on `GET /v1/jobs/{id}`): the params as sent with the seed it uses written in, the seed the server chose when the client sent none, the settled values, `low_vram` and a `reproduce` sentence. It clears once the job finishes successfully: a song that ends `done` drops it (`done_extra.audio` is the record); one that ends otherwise keeps it until the job is reaped. Victoria's job 1f3da14c (CUDA OOM in synthesizing) left no params and no seed. No other job type keeps anything of its request; a narration's params stay off disk (docs/AUDIO.md "A sound that did not finish").
- YuE2 under `[audio] low_vram` no longer runs out of memory synthesizing a long song (Victoria's 8 GiB laptop: a song composed to 8,960 tokens failed 4 s into `synthesizing` at the 6.8 GiB cap). yue2-infer synthesizes a song of up to about 10,000 frames as one chunk whose prefill runs the AR half over the whole prefix and every codec token and keeps each layer's keys and values for the solve (112 KiB a token, 1.44 GiB for that song); it ran with the whole AR half, embeddings and lm_head on the card (4.03 GiB), so the keys grew on top of them. The synthesis prefill now brings the AR half to the card one layer at a time and the solve holds the NAR half alone beside the keys, so the stage's weights on the card no longer depend on the song and synthesizing stays below the composing stage at any length; the arithmetic is unchanged (docs/internals/audio.md "Synthesizing under low_vram").

## 1.0.132 — 2026-10-10

- Chat on llama-server on cuda-linux (`qwen3.5-4b-bside`): every JSON schema is now enforced by llguidance, the compiler vLLM and the Mac's mlx-lm use, so a schema means the same grammar on every engine, and `"json_whitespace": "compact"` is kept there (it was refused). Crucible's llama-server build is now `b10970-llg1.7.6-cuda13.0` (a new asset on the `tools` release; a host replaces its binary at its next `crucible install llm` or GGUF load): `LLAMA_LLGUIDANCE=ON` with llguidance 1.7.6 (the llm env's) in place of b10970's 1.0.1, and patched so a grammar llguidance will not compile is llama-server's own 400 instead of an answer sampled without it (`scripts/llama-server-linux.patch`). The door sends `response_format` (json_schema, json_object) and llama-server's `json_schema` field as the grammar `%llguidance {}
start: %json <schema>`, held from the first generated token as on the other engines; such a chat must state thinking off (`400 structured_output_with_thinking`; B-Sides' manifest does). A schema stated twice or beside a `grammar` is `invalid_request`. A `%llguidance` grammar sent to llama-server on llama-windows (ggml-org's build, no llguidance, which aborts on one) is refused `structured_output_not_served`; compact stays refused there (docs/internals/engines-and-capability.md "Structured output").

## 1.0.131 — 2026-10-10

- `POST /v1/decide` answers carry `timing_ms.queued`: the ms a decision waited in the server's line before it ran. `timing_ms.total` was always the run alone, so a client that sent several decisions at once (Briefcase: three chapter calls) read the later ones' waits as a slowdown.

- Chat: `"json_whitespace": "compact"` beside a JSON schema or json_object makes the answer compact JSON (no whitespace between tokens, whitespace only inside strings), for clients whose models are trained on compact JSON (B-Sides); `"flexible"`, the default, is unchanged. vLLM and mlx-lm keep it: the door writes llguidance's own `"x-guidance": {"whitespace_flexible": false}` into the schema, which llguidance takes over the engine's flexible default (a json_object goes as the schema `{"type": "object"}`); the mlx-lm patch is unchanged. llama-server (b10970's schema converter has a fixed whitespace rule and no option for it) and mlx-vlm are refused `json_whitespace_not_served` before the chat waits or loads anything, so on the PC `qwen3.5-4b-bside` (llama-server) is refused it; an upstream model is refused it too. Without a JSON constraint it is `json_whitespace_without_json`; a schema that states `x-guidance` whitespace itself is `json_whitespace_conflict`. `structured_outputs.disable_any_whitespace`, `disable_additional_properties` and `whitespace_pattern`, which vLLM 0.29.0 reads only from its server config and dropped from a request without a word, are now refused `structured_output_not_served`. The SDK's `ChatOptions` takes `jsonWhitespace` (docs/internals/engines-and-capability.md "Structured output").
- Mac: the desktop no longer freezes while the 27B reads a prompt. mlx-lm read prompts 2,048 tokens per GPU evaluation, which is 12-13 s on qwen3.8-27b-8bit, and macOS can make the window server wait for all of it (measured: the window server unresponsive 12.6 s at a time, a 60 Hz Metal client blocked 13.2 s; the 9B's 3.7 s steps never froze it). Crucible now starts mlx-lm with `--prefill-step-size` derived from the model's size, its attention layers (the weights' config.json) and the context it is loaded at, so a step is at most about 1.6 s of GPU even at the end of the longest prompt the context allows (27B 234 at 12288 and 217 at 24576, 9B 686, 4B 1523, smaller models 2048); prefill is as fast near the start of a prompt and about 10% slower on a 24k-token one; the decide items and likelihood route (ITEMS_VERSION 5) reads its state and its rows in the same steps. A manifest may not state the flag itself (`prefill_step_stated`).

## 1.0.130 — 2026-10-10

- YuE2 no longer grows in host memory song after song. Every move of its backbone between the card and host memory (yue2-infer's decode parks the whole 7.26 GB backbone while the VAE runs; `[audio] low_vram` swaps the halves around every synthesis chunk) allocated fresh host copies, and glibc's heap kept the freed ones: since 1.0.125 kept YuE2 loaded between queued songs, a worker on an 8 GiB laptop in a 15.8 GB WSL guest grew to 15.5 GB and was OOM-killed on track 12 of an album. Each parameter and buffer now keeps the host tensor its load made for the life of the worker (`yue2_worker.HostHomes`): a move to the card copies from it, a move back points at it, nothing is allocated in host memory after the load. Measured on the 3090 Ti with low_vram on: anonymous memory 1.95 GB after song 1 and 1.98 GB after song 6 (it was 9.76 GB after song 1 and 12.24 GB after song 2). Each audio job's `done_extra.audio.host_memory` now reports the worker's `before`, `after` and `peak_rss_bytes` and the `host_homes_bytes` it keeps; the YuE2 manifest declares `host_memory_bytes_estimate`, and `crucible doctor` names the model and both figures (`audio_host_memory`) when this machine has less memory than that (docs/internals/audio.md "Host memory").

## 1.0.129 — 2026-10-10

- Decide: a `likelihood` question takes up to 256 candidates (was 26), so one question carries a whole tag set, and it is now served on llama-server too (it was refused `likelihood_unsupported_on_engine`). On llama-server each candidate is generated as a forced continuation: its exact token ids under a token-id grammar, each token's log-probability read from the raw logits before the grammar and the sampler (`post_sampling_probs: false`), the shared context reused from the prompt cache; qwen3.5-4b-bside on the PC (llama-server, BF16) and the Mac (mlx-lm, bf16) agree on 256 tags to 0.06 nat on average, same winner and top 10. A question takes `normalize`: `softmax` (the default, today's numbers) or `none`, where each candidate's `probability` is exp(`logprob`) on its own; the answer echoes it. For "which of these apply", use the items form with one yes/no item per option (docs/internals/api.md "Likelihood questions"). On the Mac every question's context is read once and every candidate's first token comes off its last position, so a k-token candidate is a row of k-1 tokens and the head runs once per forward (`mlx-lm-decide-items-helper` is now `ITEMS_VERSION = 4` and applies itself at the next engine start): 256 tags in 2.4 s instead of 8.7 s on the M1 Ultra. The SDK's `DecideLikelihoodQuestion` takes `normalize` and `DecideLikelihoodAnswer` reads it.

- A worker the kernel's out-of-memory killer ends no longer takes the server down with it. The systemd unit now sets `OOMPolicy=continue`: systemd's default stops the whole service when any process in it is OOM-killed, and the workers run inside it (Victoria's laptop: one OOM-killed YuE2 worker stopped the server and ended the song queued behind it). An existing unit is rewritten, reloaded and restarted onto by the update itself: every update path (scripts/deploy.sh, the Windows tray carrying its WSL guest, the install one-liner) runs install.sh, which runs `crucible service install`. The failed job now says how its worker ended instead of "exited -9": "was killed by the out-of-memory killer (SIGKILL, signal 9)" when the kernel's count of out-of-memory kills (the service's cgroup `memory.events`, else /proc/vmstat) moved while it ran, "was killed (SIGKILL, signal 9)" naming someone else when it did not, and "out of memory?" when there is no count to read. When the event loop stalls, the server log now also says where every other thread is and the machine's memory pressure, RAM and swap left, so a stall can be told apart as a held lock or a machine out of memory.

## 1.0.128 — 2026-10-10

- A model may come in more than one FORM (precision) of the same weights, and each server serves the best form its card holds: the first, best first, whose estimate fits the card less the desktop allowance; with none fitting, the smallest is tried. `qwen3.5-4b-bside`'s PC block now has two, `bf16` (`qwen3.5-4b-bside-BF16.gguf`, 9.27 GiB) and `q8_0` (5.49 GiB), both at `owenmorgan/qwen3.5-4b-bside-gguf` @ 2a9bc567: the 3090 Ti takes bf16 and an 8 GiB card q8_0; the Mac stays bf16. Same id, same served name. `GET /v1/models` rows carry `form`, `form_reason` and `forms`, `/v1/catalog` rows `form` and `form_reason`; `crucible models list` and `crucible doctor` (`model_form_not_installed`) say when the installed form is not the one this card takes, and a load is refused naming the form and the pull rather than serving a smaller one. `crucible models pull <id>` pulls the form this card takes, `--form <name>` another; a second form is pulled beside the first, which stays installed. A chat, a decision and `load-model` (`params.form`) may name a form: another form on the card is a reload, a call naming none takes the resident form, an unknown name is `400 unknown_form`. The SDK reads `ModelInfo.form`, `formReason` and `forms` and `CatalogRow.form` and `formReason`, and sends `form` from `ChatOptions`, `DecideRequest`, `DecideItemsRequest` and `LoadModelOptions`. Feature `models.forms` (docs/FITS-AND-THE-CARD.md section 8).
- Chat: `response_format` is now enforced on the Mac. Stock mlx-lm read none and answered every `json_schema` unconstrained; Crucible's `mlx-lm-structured-output` patch (applied by the engine at its next start) compiles `response_format` `json_schema` / `json_object` and `structured_outputs` with llguidance as vLLM does, one matcher per sequence, so the answer is the schema and stops at its closing brace (qwen3.5-4b-bside under B-Sides' describe schema: every answer valid, about 4% slower per sequence). It also fixes two mlx-lm batch defects that killed the generation thread, or dropped a constrained chat's grammar, when it shared a batch with a plain one. Every engine now states which constraints it enforces, and the chat door refuses the rest `400 structured_output_not_served` instead of sending them to be ignored: mlx-vlm enforces none, vLLM no `guided_*` or `grammar`, llama-server no `structured_outputs`. A constrained chat is answered from its first token, as on vLLM, whether thinking is on or off.

## 1.0.127 — 2026-10-10

- Chat: a request may carry `"prefill": "<text>"` to start the model's answer with that text; the model writes on from it and the reply's content is what it wrote after it. Served on vLLM and llama-server, with thinking off and no `response_format`; refused by name elsewhere (`prefill_not_served` on mlx-lm, mlx-vlm and upstream models, `prefill_with_thinking`, `prefill_with_grammar`, `prefill_conflict`). The SDK's `chat()` takes `prefill`, and its `ChatUsage` now carries `cachedTokens`, the prompt tokens the engine read from its prefix cache.

## 1.0.126 — 2026-10-10

- `qwen3.5-4b-bside` is v2: one model for every B-Sides text call (describe, album, tracks, lyrics, album title, artist, track titles, cover), the task named by the first line of the user message. Same id; the Mac pins `owenmorgan/qwen3.5-4b-bside` @ 3e499e62, a PC the Q8_0 GGUF @ 5e326c86. On a Mac, mlx-lm does not yet enforce `json_schema`, so the strict schema each call sends applies on a PC only.
- `POST /v1/decide` scores free-text candidates: a question of `type: "likelihood"` (`instructions`, `candidates` name → reply text, `rank_by` `total` or `mean`) answers each candidate's summed log-probability, token count and mean as the start of the model's reply, a softmax over the totals and the `winner`, with nothing generated (so no format failures and no runaways). It sits beside the label questions in the questions form. vLLM reads prompt log-probabilities (`/tokenize` first, so every refusal comes before a forward pass); mlx-lm and mlx-vlm score every candidate as a row of the items route over the state read once (`mlx-lm-decide-items-helper` is now `ITEMS_VERSION = 3` and applies itself at the next engine start); a llama-server model is refused `400 likelihood_unsupported_on_engine` (b10970 returns no prompt-token log-probability). The SDK's `decide()` takes `DecideLikelihoodQuestion` and reads `DecideLikelihoodAnswer`; a `DecideAnswer` must now be narrowed by `type` before reading `labelMass` (docs/internals/api.md "Likelihood questions").

## 1.0.125 — 2026-10-10

- Fix: weights left in the store by a model that is no longer in the catalog (`qwen3.5-4b-bside-4bit`, 3.6 GB on an 8 GiB laptop after 1.0.124) can be removed: `crucible remove model <id>` and `DELETE /v1/catalog/model/{id}` find them in the weights store when the catalog has no such model, instead of refusing `subject_unknown`. Nothing is deleted on an update by itself; `crucible doctor` lists such weights and now names that command for this machine's own.
- Fix: a job's done event says what is on the card even when the settlement after it took the model off and then failed stopping its process; before, `resident` kept the id the job read before the settlement.
- `crucible install llm` on a PC says the llama-server download (107 MB, xz) and the binary it unpacks (140 MB) apart, so the two figures no longer look like a mismatch.
- Docs: the README says a Windows install moves to the WSL2 engine by itself (nothing to click), and how another device reaches a server that only its own machine can after an install: `crucible lan enable` on Windows, Private networks only, a Public network kept shut until it is marked Private.
- CLI: a refused `crucible api` request (a `job submit --follow` included) now leads with `crucible: HTTP <status> <code>: <message>` and exits 1; the server's whole error document still follows on the next lines.
- Fix: `crucible uninstall` left behind what Crucible itself had placed in its home and reported it as "Crucible did not put this here": `tools` (ffmpeg, silero-vad, zig), `run`, `ladder`, `voice-manifests`, `servers`, `interpreters`, and the host's `host.log`, `host.lock` and `tray.*` files. They are now removed. `journals` and `playground-presets.json` are kept with the other user data, `voice-refs.json` is kept with the voice weights (removed by `--purge-weights`), the Windows home's `wsl` folder (the distro's disk) is kept and named, and a LAN door (`landoor.json`) is withdrawn before the engine stops instead of being left on the machine.
- Fix: after an update, `install.ps1` said "Crucible is ready" while the tray was still carrying the Linux engine to the new release. It now says ready only when the engine answers `/v1/info` on the release just installed, waiting up to 20 minutes and saying every 30 s which release answers; if that runs out it says so and names the controller's log. The setup `.exe` waits the same way.
- `install.ps1 -FromApp`: an app that launches the installer says so (the setup `.exe` and `@crucible/bootstrap`'s `install()` pass it). It replaces the guess from the script's file name and a redirected output. Apps on an older `@crucible/bootstrap` must update it: without the switch the script follows the whole Linux setup as a terminal would.
- A model whose manifest says `keep_calls_together = true` (now `yue2-3b`) keeps its queued calls together: while it is resident, its queued songs run back to back ahead of a queued job that would take it off the card (a CLI `load-model` sent mid-batch on Victoria's laptop), and the card is not unloaded between them. The job kept waiting says why (`waiting_for` / a `waiting` event with code `keeping_calls_together`, "waiting: yue2-3b has N queued call(s) ahead …"), and waits only for the calls queued when it would have run, never for later ones (docs/QUEUE.md, "A model that keeps its calls together").
- A finished `audio` song now says how each of YuE2's token stages ended, so a song that ran long (a 6:00 song on an RTX 3070, 2026-10-09) is read off the job instead of found by re-running the seed: `audio.decode_stages` gives `scoring` and `composing` their tokens, `cap`, `ended` (`eos`, or `cap` when the model never ended the stage), `execution` (`cuda_graph` or `eager`), `low_vram`, wall time and tokens per second, and `audio.stages_at_cap` names the stages that ran to their cap. The job still succeeds and nothing re-runs it. The SDK's `readAudioResult` reads both, and `lowVram`.
- Fix: under WSL2 every load stopped the server for over a second ("the event loop has not run for 1.0 s"), because a job's preflight read the card with `nvidia-smi` on the event loop. A preflight now runs off the loop, and the lane checks are made again after it; `GET /v1/info`, `/v1/models` and `/v1/voices` (which read each env, a `pip list` the first time) and `/v1/setup` (which spawns PowerShell on Windows) are read off it too.

- The engine log no longer shows `'_POSIX_C_SOURCE' macro redefined` on every Triton compile (zig's glibc headers say POSIX.1-2024, Python's pyconfig.h says 2008). Crucible's `cc` passes `-Wno-macro-redefined`, and only that; a host's existing `cc` is rewritten the next time an engine or worker starts.

- A vLLM engine (and the vLLM ASR worker) no longer logs a `deep_gemm` `AssertionError` traceback as a WARNING on every start: Crucible runs vLLM with `VLLM_USE_DEEP_GEMM=0`. DeepGEMM needs a Hopper or Blackwell card and a CUDA toolkit, which Crucible never places, so it could never run here; with the switch off vLLM stops before trial-importing it.

- A failed load (or any engine or worker that stops) now leads its refusal with the first error its log reports, then the last 40 lines as before. A vLLM start that died on its KV cache showed only the API server's "Engine core initialization failed. See root cause above" traceback, with the engine core's `ValueError: ... KV cache ...` cut off above the tail; it now reads `First error in its log: ValueError: ...`. A traceback logged as a warning (vLLM's deep_gemm import) is not taken for the cause.

- A vLLM load now says what it is doing while its engine starts, and for how long: reading its weights, compiling the model with torch.compile, compiling Qwen's linear-attention Triton kernels (slow only when its cache is cold, as on the first load after an install), capturing CUDA graphs, starting its HTTP server, read from the phase vLLM last logged. A job's `warming` messages are now its `message` and its `job.progress` (with the fraction unchanged), and `GET /v1/jobs/{id}` carries `message`, so a client reading the job sees the load move instead of "loading <model>" for the two minutes a first load spends compiling.

## 1.0.124 — 2026-10-09

- `qwen3.5-4b-bside` on a PC now runs on llama.cpp from a Q8_0 GGUF (about 5.4 GB) instead of vLLM, so B-Sides' tag model loads in seconds instead of minutes and fits an 8 GiB card whole; `qwen3.5-4b-bside-4bit` is gone. `crucible install llm` on a PC also places Crucible's pinned Linux llama-server, which runs on the CUDA libraries the llm env already has.

## 1.0.123 — 2026-10-09

- Fix: a vLLM model run one request at a time at its full context (B-Sides' `qwen3.5-4b-bside-4bit` on an 8 GiB card) was refused at startup: "0.35 GiB KV cache is needed, which is larger than the available KV cache memory (0.29 GiB)". The memory plan now gives each in-flight request 1024 tokens beyond its context for vLLM's block padding and the linear-attention state it keeps in the pool, and the Qwen3.5 4B family uses the measured 46,581 B/token.

## 1.0.122 — 2026-10-09

- Fix: on a cuda-linux host with no C compiler (a fresh WSL distro), a model loaded its weights and then died with `RuntimeError: Failed to find C compiler`, because Triton compiles a C launcher on its first kernel. `crucible install` now places a pinned Zig 0.17.0 as `~/.crucible/tools/bin/cc` and Crucible's engines and workers run with `CC` set to it; a host updated by a deploy places it the first time an engine or worker needs it (57 MB, once); only a placement that fails is refused by name (`c_compiler_missing`), and `crucible doctor` names the fix.

- `qwen3.5-4b-8bit` carries its measurement from an RTX 3070 Laptop (8 GiB): 4.86 GiB of weights, about 0.65 GiB of warm-up above weights and KV, 46,581 B/token of KV. It holds 5.95 GiB resident; an 8 GiB card's text verbs need 5.9-6.2 GiB with it.

- Fix: updating Crucible on a Windows PC whose engine runs in WSL ended with a false "its engine did not start" (`local_config_unreadable: … no config at …\config.toml`) when the Windows side had never run an engine of its own. A Windows home with no `config.toml` runs no engine, so the guest's engine (carried to the new release by the tray) is no longer judged against it.

## 1.0.121 — 2026-10-09

- Fix: on a card where the desktop allowance leaves about as much as is free (an 8 GiB card), vLLM refused to start ("Free memory on device … is less than desired GPU memory utilization"). The memory plan now leaves vLLM's own CUDA context (0.94 GiB, measured on an RTX 3070 under WSL2) out of the budget it hands the engine.

## 1.0.120 — 2026-10-09

- New model `qwen3.5-4b-8bit` (cuda-linux): the 4B at 8 bits, text only (`owenmorgan/qwen3.5-4b-w8a16`). On an 8 GiB card every text verb now picks it instead of `qwen3.5-0.8b`; larger cards are unchanged.

## 1.0.119 — 2026-10-09

- Settings: every config.toml key can be changed from the operator page; a host or port change offers "Restart now?" inline (the address is written into the service definition, so the page names `crucible service install` when that has to run first). On a PC the port stays fixed at the Windows host's 7100 (`port_fixed_by_windows_host`).
- New routes: `PUT /v1/settings/jobs/{job_type}`, `PUT /v1/settings/tts/{engine}`, `POST /v1/settings/token/rotate`, `POST /v1/capability/record`, `POST /v1/server/restart`.
- `PUT /v1/settings` now also takes name, host, port, advertise, cors_origins, open_pairing, install_on_submit, retention_days, max_session_hold_s, hf_token (write-only) and video_desktop (Mac; out of range refused by name).
- Operator page: "Re-measure this card", "Replace the token" (the new token is shown once), and "Reload now?" for a voice started with old `[tts]` numbers.
- `[auth] open_pairing` now applies without a restart.
- `docs/CHANGELOG.md`: what changed in each release, back to 0.1.0. `ship.sh` refuses to cut a release with nothing under Unreleased and puts the version's section in the GitHub release notes (`scripts/changelog.py`).

## 1.0.118 — 2026-10-09

- New per-model `[llm.concurrency]` config table (`"<model>" = n`): how many requests a chat model runs at once on this server. It can only lower the manifest's width, and takes effect the next time the model loads.
- CLI: `crucible models concurrency [<model> [<n>|default]]`.
- API: `PUT /v1/settings/llm/concurrency`; `GET /v1/settings` carries `llm_concurrency` rows.
- Settings → Requests at once, with "Reload now" to apply it to a model already on the card.

## 1.0.117 — 2026-10-09

- Verb sizing, phase 1: each text verb has a goal (27B for generate, translate, simplify and analysis; 9B for decide and clean) and the automatic pick is the largest model at or below it that fits. Decide now runs on `qwen3.5-9b` on the PC and the Mac instead of the 27B.
- The 9B floor is gone: every text verb's lineup runs down to `qwen3.5-0.8b`, so a small card gets a smaller model instead of "off". The `minimum_for` manifest key is removed (now refused as unknown), and the Foundry lineup drops `floors` (schema 3); `GET /v1/catalog` still sends `floors: []`.
- `bits` is now a required fact on each manifest backend block, checked against the weights and refused under 4. `/v1/capability` and install-plan rows carry `goal`, and the record says why a model was picked.
- Decide switches to a vision model by itself when a request carries images: the capability row records `with_images` / `with_images_reason`, and `model` on `POST /v1/decide` is now optional (also in `crucible api decide` and the SDK's `decide`/`decideItems`). New refusals: `capability_undecided`, `capability_disabled`, `no_image_model_fits`.
- A text verb whose automatic pick is under 4B adds a sentence recommending an API key (Settings "Accounts this engine may spend", `[upstreams]`/`[routes]`); it never changes the pick.
- An unmeasured card's desktop reserve is now an eighth of the card (1-3 GiB) instead of a flat 3 GiB. `[audio] low_vram` provenance reads "set automatically" / "set manually". SDK: `activity()` reads the deploy hold `updating` (now required) and a running job's `cancelling`.

## 1.0.116 — 2026-10-09

- `[audio] low_vram` is now decided by Crucible: it turns it on where a model does not fit the card whole but fits at its low-VRAM figure, records `low_vram_auto` beside it, and says so in one sentence. A person's setting is never overridden.
- `crucible audio low-vram on|off|auto` (no argument shows the state), `PUT /v1/settings/audio/low-vram`, `crucible api low-vram`, and an On / Off / Let Crucible decide switch in the operator Settings panel. The settings document carries `audio_low_vram`.
- The server now says who can reach it and how to open it: `/v1/setup` carries `network`, `crucible serve` prints it, and the new `crucible lan offer [--ask]` prints it for a person. A fresh Windows install typed at the PC asks whether to share on the network. `lan enable` names a Public network before the admin prompt; inside the WSL guest `lan` refuses `lan_inside_wsl`.
- SDK pairing tells `connection_unreachable`, `connection_timed_out`, `connection_cancelled` and `not_crucible` apart, and a LAN address that does not answer names `crucible lan enable`. `setup()` reads `network` as `ServerNetwork`. The unused `ensureDistro` and related exports are removed from `@crucible/bootstrap`.
- `install.sh --token-env` reads the token from `$CRUCIBLE_INIT_TOKEN`, so the one-line install keeps it off the command line. `crucible uninstall` refuses a packaged (MSIX) shell like the installer does.
- WSL install: sets `crucible` as the distro's default user through `wsl --manage --set-default-user` where WSL supports it, and restarts the guest with `crucible service restart`, waiting for the server to answer.

## 1.0.115 — 2026-10-09

- Fix: `stable-audio-3-medium` requests over 120 s came back 120 s long. The worker now uses the model's own window (Medium up to 380 s) and refuses audio shorter than the request instead of returning it.
- Medium measured at 6.8 GB on cuda-linux (was 8 GB declared), so music now fits an 8 GiB card.

## 1.0.114 — 2026-10-09

- New CLI: `crucible jobs list|enable|disable <type>` and `crucible audio low-vram [on|off]` change config without minting a new token; a running server picks the change up on its next request.
- New `crucible service restart`: one restart through the service manager, then waits up to 120 s for the server to answer (refuses `restart_not_answering`). The tray no longer fights a person's `service stop`, and waits on a unit that is still starting instead of running a recovery.
- Capability now weighs audio models at the `[audio] low_vram` figure when it is on, so `crucible install audio`, `/v1/capability`, the doctor and the job agree; with it off, a model that would fit names the setting as the fix.
- `crucible init --token-env` reads the token from `$CRUCIBLE_INIT_TOKEN`; installers no longer put the token on argv.
- Install fixes: refuses to run from an MSIX-packaged shell (`packaged_shell`); the WSL distro is verified to enter as `crucible`; env builds print progress every 20 s; `crucible install audio` places the pinned ffmpeg; no voice-pin warnings on hosts that do not serve TTS.
- A job's done event `resident` now says what is on the card after the settlement (null when it was unloaded).

## 1.0.113 — 2026-10-09

- New model `qwen3.5-4b-bside-4bit` (W4A16, 3.79 GB): B-Side's describe model for an 8 GiB card, served by vLLM one request at a time. In the `bside` family, so no capability class offers it.

## 1.0.112 — 2026-10-08

- New `[audio] low_vram` config: holds only one half of YuE2 on the card at a time, so songs run on an 8 GiB card (measured ~6.5-6.8 GB peak, same audio). Off unless a host sets it.
- Audio manifests may declare `low_vram_memory_bytes_estimate` and `low_vram_memory_note`; `yue2-3b` on cuda-linux declares 7.3 GB. The done event reports `audio.low_vram`.

## 1.0.111 — 2026-10-06

- Reverted 1.0.110's separator change: the value is the seconds between window starts, not an overlap count, so 4 made voice isolation slower. The manifest field is renamed `hop_s` and both separators are back to 8 s.
- The Throughput docs say what the number means and that windows are not batched.

## 1.0.110 — 2026-10-06

- The served API docs gain a Throughput section: what runs together and how to send work for chats, `asr`, `rvc` and `denoise`. Those job docs point to it.

## 1.0.109 — 2026-10-06

- Separator overlap now comes from each separator's manifest (`[model] overlap`, required); `vocals-roformer` set to 4, `denoise-roformer` stays 8.
- Fix: a resident vLLM model's reclaimable memory is what its load measured on the card, not only its estimate, so Crucible evicts its own model instead of refusing work as `accelerator_busy`. `card.loaded` carries `measured_bytes`.

## 1.0.108 — 2026-10-05

- vLLM models now constrain JSON with llguidance (`--structured-outputs-config {"backend": "guidance"}`). xgrammar could not put a newline or quote in a length-capped string.

## 1.0.107 — 2026-10-05

- New model `qwen3.5-4b-bside`: B-Side's describe fine-tune, served on both the PC (vLLM) and the Mac (mlx-lm). Its own `bside` family, so it is only used when asked for by name.

## 1.0.106 — 2026-10-04

- The running server documents itself, without a token: `GET /docs` (HTML with a filter), `GET /v1/docs` (JSON index, job types marked enabled), `GET /v1/docs.md` and `GET /v1/openapi.json`. Includes every route and job type with its params, inputs and returns. The operator page links to it.

## 1.0.105 — 2026-10-04

- `denoise` takes `stems: "all"` to return every separated stem, the primary first. Default stays `"primary"`.
- Deploy hold: `POST /v1/server/updating` now takes the hold before checking for work, so nothing admitted in the gap is killed. While held, new work is refused with a retryable 503 `server_updating`; `GET /v1/activity` shows `updating`. SDK: `CrucibleUpdating`, and requests wait out the update and retry.

## 1.0.104 — 2026-10-04

- SDK: a job or chat stream that breaks mid-read now raises `CrucibleUnreachable` (naming where to resume) instead of the platform's raw error.

## 1.0.103 — 2026-10-04

- Fix: a job recovered after a restart gets its ending back (`done`, `failed`, `cancelled`, `removed`), and its event stream closes instead of hanging forever.

## 1.0.102 — 2026-10-04

- Audio models take `format: "mp3"` (192 kbps CBR) beside flac and wav; flac stays the default. Artifacts carry their real media type.
- CORS also allows `User-Agent` and `X-Crucible-Session`, which the SDK sends.

## 1.0.101 — 2026-10-04

- New `[server] cors_origins`: exact origins whose web pages may call this server. Empty by default; `*` and paths are refused. Edits take effect without a restart.

## 1.0.100 — 2026-10-04

- SDK: `playground()`, `playgroundPresets` / `savePlaygroundPreset` / `deletePlaygroundPreset`, and `instrumental` on `audio()` and its result.

## 1.0.99 — 2026-10-03

- Playground presets stored on the server: `GET/PUT/DELETE /v1/playground/presets/{model}[/{name}]`. A preset holds the form's params, never the seed.
- Playground: a Copy button for style tags, and contradictory tags shown in red (from `[[conflict]]` tables in `song.toml`).

## 1.0.98 — 2026-10-03

- Playground audio pages: a queue panel on the right and a player bar at the bottom (previous, play/pause, next, scrubber); finished songs play in order.

## 1.0.97 — 2026-10-03

- Playground: every generation is its own card, so you can listen to one while others queue, and a count sends 1-20 in a row (a fixed seed becomes seed, seed+1, ...).

## 1.0.96 — 2026-10-03

- Playground: tag suggestions laid out in a two-column grid, one row per group.

## 1.0.95 — 2026-10-03

- Fix: the playground's Instrumental switch now actually locks the lyrics box.

## 1.0.94 — 2026-10-03

- Playground: style tags as chips with grouped one-click suggestions (`crucible/audio/tags/song.toml`).
- An instrumental song with sung lyrics is refused as `audio_param_conflict`, naming the first sung line; the playground disables lyrics while Instrumental is on.

## 1.0.93 — 2026-10-03

- New audio param `instrumental: true` for `yue2-3b`: YuE2's own instrumental workflow, so nothing is sung and lyrics are optional. The playground gains an "Instrumental (no vocals)" switch.
- Every audio render now reports `effective_params.notes`.

## 1.0.92 — 2026-10-03

- `yue2-3b` songs now run on the Mac (MPS, torch 2.14), with a causal-attention self-check on every load that refuses to generate if the kernel leaks future tokens.
- Recipes may mark a line `# crucible: no-deps` to install it without its own dependency pins.

## 1.0.91 — 2026-10-03

- Stopping an engine re-sends SIGTERM every 10 s within its budget (never SIGKILL), and a process that outlives its stop is reaped when it exits.
- `/v1/activity` running rows carry `cancelling`; the desktop app and web console show "stopping a cancelled ..." for them.

## 1.0.90 — 2026-10-02

- Fix: `GET /v1/info` ran `pip list` on the event loop, stalling the whole server for seconds at a time during renders. Package lists are now cached until the env changes.

## 1.0.89 — 2026-10-02

- The proxy retries a request the wire lost five times over ~7.5 s instead of twice.
- `crucible local shutdown` waits 30 s for its reads, so it no longer leaves a second orchestrator running beside the old one.
- The server logs the stack of whatever blocks its event loop for more than 1 s.

## 1.0.88 — 2026-10-02

- Higgs stall guard v2: an engaged row stays penalised until it has been off the stuck code for 10 frames, so it no longer snaps straight back. Narrator pinned to match on the Mac.

## 1.0.87 — 2026-10-02

- A cancelled load stops at the next readiness poll instead of holding the card until the load ends.
- Desktop app: a slow status answer shows "slow to answer" instead of flipping to "Crucible is not running".
- Narrator pin: unloading a voice no longer waits 60 s.

## 1.0.86 — 2026-10-02

- Higgs stall guard default changed to `37,1,20,16` after an A/B on the PC (longest generated pause 35.3 s to 4.5 s).

## 1.0.85 — 2026-10-02

- Narrator pin: a hyphen that can only be a dash reaches the engine as an em dash.

## 1.0.84 — 2026-10-02

- Narrator pin: every printed ellipsis reaches the engine as "...".

## 1.0.83 — 2026-10-02

- A card wait whose holder has not changed is repeated every 60 s with a fresh `next_check_at`, so client watchdogs see it is alive.
- SDK: the job `waiting` event is typed (`CardWaitData`); `session()`, `stream()` and `fleetSession()` take `onWaiting`.

## 1.0.82 — 2026-10-02

- A card held by a process Crucible does not own (`accelerator_busy`) is now waited on instead of failing queued jobs, sessions and chats. Queue and activity rows carry `waiting_for`. `"queue": false` still refuses.
- TTS streams: with `X-Crucible-Queue-Ticket: 1` a stream-open that must wait answers 202 with a queue session to follow instead of holding the request open. SDK `stream({onQueue})` reports its place in line.
- Narrator pin: the MLX stall-guard parser reads the PC's grammar.

## 1.0.81 — 2026-10-02

- Higgs stall guard on cuda-linux: stops runaway silences. Default `37,0.5,20,8`, overridable per voice with `[voice.serving].stall_guard` (or `false`); shown on the `/v1/voices` row.
- The guard is an sglang-omni env patch applied by `crucible install tts`, `crucible env patch tts` and at engine start; `crucible doctor` reports `tts_patches`.

## 1.0.80 — 2026-10-02

- Narrator pin caps interior pauses at 1.5 s; the render job's chunk events carry `pause_cuts` (SDK `ChunkData.pauseCuts`).

## 1.0.79 — 2026-10-01

- Fix: `"queue": {}` waits with the default again instead of being refused (1.0.78 broke every older SDK).

## 1.0.78 — 2026-10-01

- Waiting in line is now the default: a job, chat, decision or TTS stream that finds the server busy queues (up to an hour) unless it sends `"queue": false`. `{"max_wait_s": N}` still sets the wait. CLI: `--max-wait N` / `--no-queue` replace `--queue`.
- SDK: `fleetSession()` asks several servers for a queue session at once and takes the first to open; `closeSession(id)`.
- Desktop app and web console follow `GET /v1/events` instead of polling, with a Queue panel showing the open session and every waiting row.
- Decide on mlx-lm is much faster (items batched in one forward, recent states cached); a new mlx-lm patch removes ~150 ms per chat request.
- Fixes: a job type turned off in `config.toml` is refused while the server runs; a removed queue session cancels its own model load; a token voice on cuda-linux is listed unloadable and refused `voice_not_served_here`.

## 1.0.77 — 2026-10-01

- SDK: `closeSession(id)` so a restarted app can close a session it recorded. Docs: one client name per install.

## 1.0.76 — 2026-10-01

- Queue sessions replace leases: `POST /v1/queue/sessions` waits in line and, once open, runs one client's requests back to back while others wait. Routes `GET .../{id}`, `GET .../{id}/events`, `POST .../{id}/touch`, `DELETE .../{id}`; CLI `crucible api session`.
- Leases are removed entirely: the lease routes, `params.lease`, `lease_id` and the lease CLI verbs.
- New `GET /v1/events`: one SSE stream of every change (jobs, queue, card, tasks, settings), with `?topics=` and resume by Last-Event-ID; CLI `crucible api events`. `GET /v1/info` lists `features`.
- TTS streams run inside a queue session. SDK: `session()` and `events()` replace `lease()` and friends.

## 1.0.75 — 2026-10-01

- Decide logs each decision's wait and answer time.

## 1.0.74 — 2026-09-30

- A lease request (`POST /v1/models/{id}/lease`) can wait in the queue with `"queue": {}`, loading the model with the lease when needed. The SDK's `lease()` queues by default.

## 1.0.73 — 2026-09-30

- Video on the Mac renders clips up to 21 s at 1280x704, tiled by default to keep the desktop responsive (`[video_desktop] enabled = false` turns it off). The playground shows the machine's limits.

## 1.0.72 — 2026-09-30

- New playground: `GET /v1/playground` and a page per image, video and audio model with a prompt, its settings and Generate; opened from the tray or `crucible local playground`. A model not yet on the server downloads on first Generate.
- Chats and decisions can wait in the queue with `"queue": {}` (loading the model if needed); they appear in `GET/DELETE /v1/queue` and the SDK queues them by default.

## 1.0.71 — 2026-09-30

- Server-side queue: `POST /v1/jobs` with `"queue": {"max_wait_s": N}` waits in a FIFO line instead of being refused busy. New routes `GET /v1/queue`, `DELETE /v1/queue/{id}`, `POST /v1/queue/{id}/heartbeat`, `GET /v1/queue/events`; new terminal state `removed`; `job submit --queue`. The desktop app lists the queue.
- New `[video_desktop]` table splits the Mac's video GPU work so the desktop stays responsive; video done events report GPU busy figures.

## 1.0.70 — 2026-09-30

- New optional `[video_trial]` config table to lift one machine's video clip limits for measuring.

## 1.0.69 — 2026-09-30

- `ltx-2.5-distilled` video now runs on the Mac (ltx-2-mlx, int8), with the same params and outputs as the PC, on Macs with 48 GB or more.

## 1.0.68 — 2026-09-30

- Fix: config rewrites (every `crucible install`) dropped `[hf]` and other tables they do not own, losing the HF token; they are now kept.
- Fix: the video job lost the finished clip at the mux step on Linux.
- Masked image jobs on the Mac report `mask_blend_steps` and `mask_outside_drift`.

## 1.0.67 — 2026-09-29

- New `video` job family (`video`, `load-video`, `unload-video`) with `ltx-2.5-distilled`: clips with sound on the PC (cuda-linux only), text-to-video and image-to-video, output `video.mp4`. SDK: `video()`, `loadVideo()`, `readVideoResult()`.

## 1.0.66 — 2026-09-29

- Fix: inpainting on the Mac now carries the blend between steps, so masked regions no longer come back as unrelated scenes.

## 1.0.65 — 2026-09-29

- New `segment` job family (`segment`, `load-segment`, `unload-segment`) on PC and Mac: `birefnet` for subject cutouts and `sam2.1-hiera-large` for point/box selections. Returns `mask.png` and `cutout.png`. SDK: `segment()`, `loadSegment()`, `readSegmentResult()`.

## 1.0.64 — 2026-09-29

- Image inpainting and outpainting: `params.mask` names a mask input (white regenerates), with `mask_blur` (default 8). New refusals `mask_size_mismatch`, `mask_empty`, `inpaint_unsupported`.

## 1.0.63 — 2026-09-29

- Fix: image-to-image on the PC failed on a 3-channel start image.

## 1.0.62 — 2026-09-29

- Image-to-image (`image_strength`) now works on the PC as well as the Mac.

## 1.0.61 — 2026-09-29

- Fix: Stable Audio 3 Medium ran out of memory while loading on the PC; it is now halved to float16 on the CPU before moving to the card.

## 1.0.60 — 2026-09-29

- Fix: `crucible install audio` failed on the PC because of a stray line in the stable-audio-3 recipe.

## 1.0.59 — 2026-09-29

- New `audio` job family (`audio`, `load-audio`, `unload-audio`) for sound effects, music and songs: `stable-audio-3-small-sfx`, `stable-audio-3-medium` (PC and Mac, gated, need an HF token) and `yue2-3b` songs (PC only). Output `audio.flac` or `.wav`. SDK: `audio()`, `loadAudio()`, `readAudioResult()`.

## 1.0.58 — 2026-09-28

- `asr`: a piece that loops at every retry is left empty and listed under `decode_loop` instead of failing the whole job; the done event counts `decode_loop_pieces`.

## 1.0.57 — 2026-09-28

- Voices follow their Hugging Face repo's `crucible` tag: deploying a voice no longer needs a Crucible release. `crucible voices check-updates`, `POST /v1/voices/updates` and `crucible voices pull <id>|--all`; voice rows carry update status and serving facts (sampling, `edge_fade_ms`, `chunk_gap`, ...).
- Image jobs take `params.lease` and a new `load-image` job warms the model; repeated prompts reuse cached text-encoder output.
- Desktop tray: clicking opens the window, the window's X hides it, and tray Quit closes both.

## 1.0.56 — 2026-09-28

- New `image` job family (`image`, `unload-image`) with Qwen-Image 2.1 on the Mac (mflux) and the PC (diffusers), with cancel between steps. SDK: `image()`, `readImageResult()`.
- New native desktop window: `crucible app` (Home, Models, Voices, Packages, Activity, Settings), installed to the Start Menu / `~/Applications/Crucible.app`, plus a Windows setup exe `crucible-setup-<version>.exe`.
- Mistborn voice pinned back to v16.

## 1.0.55 — 2026-09-28

- `POST /v1/decide` takes an items form (`items: [{text, options?}]`) that asks many choice questions about one state in one call, much faster on the Mac. SDK: `decideItems()`.
- Mistborn voice pinned to v17.

## 1.0.54 — 2026-09-28

- Decide can answer image questions on the Mac: `qwen3.5-9b-vl` gains an mlx-darwin build served by mlx-vlm with logprobs. `model_text_only` refusals name the image models (`image_models`).

## 1.0.53 — 2026-09-28

- The Mac uses a pinned ffmpeg instead of Homebrew's.
- Fix: every Mac deploy was refused as busy-state unknown because the probe broke under zsh.

## 1.0.52 — 2026-09-28

- ASR: `speech_only` is now on by default unless the caller sets `vad_filter: true`; `speech_only: false` transcribes everything. A Qwen3-ASR piece that just recites the job's `context` is left empty (listed under `context_echo`) instead of failing the job or shipping the instruction as text.
- Crash recovery: Crucible records its engine processes in `<home>/run/resident.json` and asks survivors of a crashed run to stop at startup. Interrupted jobs are reaped correctly again, and a server shutdown interrupts the running job instead of leaving a worker behind. No CUDA process is ever SIGKILLed; refusals name the pid and a `kill <pid>` step.
- Install-on-submit now also covers `env_missing`, answering `409 installing`. `409 server_busy` details carry `door` (`"job"` or `"operator"`). New `crucible api job hold` / `job release`. `/v1/info` gains `terminal_states`, `voice_sources` and `service_commands`.
- `crucible remove` and `crucible voices pin` go through the running server when there is one, so weights and voices in use are protected. Error messages across the CLI and the Windows host now name the next command or file to fix the problem; corrupt host records are set aside automatically.
- Windows uninstall stops the engine and controller cooperatively instead of force-killing them. `deploy.sh` refuses a machine it cannot probe (unless `--interrupt`) and refuses a downgrade without `--force`. `promote_release.py --publish` requires every fleet machine to report the release.
- Large internal restructuring with no wire changes; `GET /v1/capability?class=generate` is about 9x faster, and a failed llama.cpp re-pull leaves the old engine serving.

## 1.0.51 — 2026-09-27

- Resumable jobs: `POST /v1/jobs` returns a `resume_id`, and `params.resume` continues a job from where it stopped. New `GET` / `DELETE /v1/resumable[/{id}]`, `crucible api resumable list|get|discard`, `job submit --resume`, and SDK `resumable()`, `resumableEntry()`, `discardResumable()`. Qwen ASR is the first job type that keeps a journal.
- The TypeScript SDK now reads the current server's wire strictly again, reversing the 1.0.25 tolerance for older servers. Voice rows may have null `pace` and `sample_rate`.
- Legacy paths removed: the `host` alias of `crucible orchestrator`, WSL user-scope units, the renamed/retired ASR id tables, the vllm-omni TTS patches and the packaged voice source. Config keys the writer emits are now required.
- Narrator launches SGLang-Omni on a free loopback port, and a voice counts as unloaded only once that server has exited too.
- Denoise sends a progress event every 30 s while separating. Voice pin updated for sigma v2.

## 1.0.50 — 2026-09-27

- Install on submit: a job that needs a missing env, model, voice or rvc base assets starts the install and gets `409 installing` with what is being installed and its progress; resubmit after it finishes. `[jobs] install_on_submit` controls this.
- Quantize to fit: capability considers precision (never below 4-bit) and narrows batch width before quantizing, for Higgs TTS and Qwen3-ASR. New `GET /v1/capability/plan` and `crucible ladder`. Cards without bf16 run vLLM in fp16; jobs a card cannot start are refused with `card_lacks_feature`.
- ASR: new `speech_only` option (Silero VAD) with `speech_threshold`, `speech_pad_s` and `speech_min_gap_s`, off by default. Qwen alignment runs in batches of 16 with progress, and `transcript.text.json` is published before alignment.
- RVC: long inputs are cut at quiet points and stitched frame-exact, output keeps the input's rate and channels (`output_rate`, `output_channels`), finished inputs are published as they land, and urvc is recycled by memory use. Refuses `ffmpeg_missing` up front.
- Crucible ships its own pinned ffmpeg on Linux. `crucible init` measures the desktop GPU reserve on NVIDIA cards (`crucible capability --measure-desktop`); new `crucible pair <address>` and `crucible guest`.
- Many fresh-install fixes for Windows: WSL restart handling with "Update and restart" wording and Try again (`crucible orchestrator --try-again`), the installer console follows the move, per-network LAN checks, and upgrades that stop the old server with the new release's code.

## 1.0.49 — 2026-09-26

- The WSL guest gets root through passwordless sudo when available, fixing `Exec format error: 'wsl.exe'` during service install.
- Host error messages keep the end of the output, so the actual error is no longer cut off.

## 1.0.48 — 2026-09-26

- Every command in Crucible's WSL distro now runs as the `crucible` user, fixing a fresh install that put the engine in `/root/.crucible` and later minted a new token.

## 1.0.47 — 2026-09-26

- The rvc env on cuda-linux gets `diffq` from Crucible's own `wheels` release, so it installs on a fresh WSL guest with no C compiler.

## 1.0.46 — 2026-09-26

- Fixed the WSL move on fresh machines: the host reads the server's catalog correctly, waits up to 180 s for the guest to boot, and reports the real error. Cloud-init is disabled in the guest to speed up boot.
- `crucible api` accepts `--pairing-file` and `$CRUCIBLE_PAIRING`, so the token no longer has to appear on the command line.

## 1.0.45 — 2026-09-26

- Fixed fresh Windows installs on a machine with WSL but no Linux distribution yet.

## 1.0.44 — 2026-09-26

- One unreadable voice pin no longer makes `GET /v1/voices` fail for every voice; it is listed as not loadable with its reason.
- Env installs that compile from source use the host's compiler (gcc) when the interpreter's recorded one is missing.

## 1.0.43 — 2026-09-26

- The five fine-tuned voices now come from their own HuggingFace repos via pins; Crucible ships only the engine's own voices.
- Fixed Qwen ASR failing whole jobs on words like "life-changing" or "U.S." when trimming overlap.
- The rvc env on cuda-linux pins `onnxruntime-gpu` 1.26.0, so denoise runs on the PC. `crucible init --help` no longer crashes.

## 1.0.42 — 2026-09-26

- The Qwen3 aligner's CUDA memory estimate is now measured (5.5 GiB), fixing false out-of-memory errors on 300 s align windows.

## 1.0.41 — 2026-09-26

- Qwen ASR cuts audio into 30 s pieces at pauses with real-audio overlap; callers can set `piece_s` and `overlap_s`. This fixes dropped sentence openings.
- New Voices panel in the operator console for pinning a repo, editing a voice's settings and reverting; new `GET /v1/voices/{id}/manifest`.
- Plain-torch workers on CUDA (aligner, denoise) use expandable allocator segments and are capped at their admitted memory share.
- Mistborn v16 is the packaged voice.

## 1.0.40 — 2026-09-26

- Fixed the Mac's 27B crashing with `metal::malloc` resource limit on long thinking runs (new mlx-lm env patch).
- A crashed mlx-lm generation thread now ends the engine; chat and decide refuse a dead engine with `502 engine_exited`. `/v1/activity` reports `resident.engine_exit_code`.

## 1.0.39 — 2026-09-25

- Denoise stems are always WAV as requested (they could come back as FLAC).
- The SDK README documents per-call thinking and how a token run-out looks on each backend.

## 1.0.38 — 2026-09-25

- Each render chunk's provenance sidecar now holds only its own chunk's params, plus `job_id` and `params_sha256`, cutting sidecar size dramatically.

## 1.0.37 — 2026-09-25

- `POST /v1/jobs` accepts `hold: true` to hold a job's artifacts from submission; the SDK's `submit()` and `render()` take `hold`.
- `POST /v1/jobs/{id}/hold` works at any job status; one align can cite several render jobs.

## 1.0.36 — 2026-09-25

- New `POST` / `DELETE /v1/jobs/{id}/hold` keeps a finished job's artifacts on the server for a chain of jobs, surviving restarts.
- Job inputs can reference another job's artifact (`{"artifact": {job_id, name}}`) instead of re-uploading it; an expired one gets `409 artifact_expired`. SDK: `artifactRef()`, `holdArtifacts()`, `releaseArtifacts()`.

## 1.0.35 — 2026-09-25

- Align jobs send each window's result as it finishes instead of all at the end.

## 1.0.34 — 2026-09-24

- Voices can share downloads: `[voice] weights_of`. `zeroshot` now reuses `higgs-default`'s weights instead of pulling its own 9.3 GB copy, and the base cannot be removed while an alias uses it.
- The TTS "not installed" message names the folder the weights are actually in.
- `crucible doctor` reports a folder left under an alias's own id as stranded weights.

## 1.0.33 — 2026-09-24

- ASR manifests support `[model] weights_of`: `qwen3-asr-1.7b-mlx` and `qwen3-asr-0.6b-mlx` now share their official sibling's download instead of pulling a second copy.
- A base folder shared by an ASR alias cannot be removed while the alias uses it.

## 1.0.32 — 2026-09-24

- New ASR models: `qwen3-asr-0.6b` on every backend (vLLM on the PC, Qwen's own package on the Mac) and `qwen3-asr-0.6b-mlx` (mlx-audio port, Mac only).

## 1.0.31 — 2026-09-24

- New align verb: SDK `client.align()` and `readAlignment()`, and CLI `crucible api align --model --language --window INDEX TEXT AUDIO`. Each window (up to 300 s) returns word timings relative to its own start, or its own error.

## 1.0.30 — 2026-09-24

- On the Mac, `qwen3-asr-1.7b` now runs Qwen's official `qwen_asr` package on torch MPS (new engine `qwen-asr`).
- New Mac-only id `qwen3-asr-1.7b-mlx` keeps the faster mlx-audio port (about 2.5x faster) for callers who want speed.

## 1.0.29 — 2026-09-24

- New ASR model `qwen3-asr-1.7b` (vLLM on the PC, mlx-audio on the Mac), with Qwen3-ForcedAligner word times and a loop guard that re-cuts looping pieces and otherwise fails with `asr_decode_loop`.
- ASR gains an optional `context` param (Qwen only); Qwen refuses `initial_prompt`, `vad_filter: true` and `language: auto` by name. SDK: `AsrOptions.context`.
- The ASR lineup is now exactly `qwen3-asr-1.7b`, `whisper-large-v3-turbo` and `whisper-tiny`; other Whisper sizes are removed. Old ids get an `unknown_model` refusal that names the offered models.
- `crucible serve` moves weights pulled under a renamed id into the new id's folder; `crucible doctor` reports model folders no manifest owns.

## 1.0.28 — 2026-09-24

- On the Mac, mlx-lm now runs batched: every mlx-darwin block states `--decode-concurrency`, `--prompt-concurrency` and `--prompt-cache-size`, and the chat door admits that width plus one (previously capped at 2).
- vLLM's chat admission now reads `--max-num-seqs` from the running engine, so `/v1/activity` reports `chat.max_in_flight` (17) instead of null.
- New mlx-lm env patch returns float32 logprobs, fixing `/v1/decide` `label_mass` values above 1 on the Mac. Generation is unchanged.

## 1.0.27 — 2026-09-24

- When a caller disconnects, the chat and decide doors now stop sending its work to the engine and release in-flight slots (broken since 1.0.18 by the config-reload middleware).
- New model `qwen3.5-2b` (bf16 on every backend), filling the `decide` ladder between 0.8B and 4B.

## 1.0.26 — 2026-09-24

- Requests that arrive while the card is being cleared (job submit, lease, chat, decide, stream open) now wait for the clearance to finish instead of failing; only a clearance that outlives its budget returns `409 engine_in_use`.
- SDK: a job read without `chunks_done` returns null instead of a protocol error, so older servers still work. The SDK README documents which fields each client path relies on.

## 1.0.25 — 2026-09-23

- SDK: "any Crucible that answers works". Informational fields are now tolerant (absent reads as null); load-bearing fields stay strict, and a field of the wrong type is still an error. Unknown TTS session events and unknown host-door events are passed through instead of failing.
- `/v1/decide` puts the state in the system message, so mlx-lm on the Mac reuses the cached prefix instead of re-reading the whole transcript per question.

## 1.0.24 — 2026-09-23

- New `POST /v1/decide`: send a state (text, JSON or images) and questions with fixed answer sets, get a probability distribution per question from one forward pass of the resident model. SDK `decide()` and CLI `crucible api decide`; options `logprobs` and `missing: "refuse" | "report"`.
- New capability classes `decide` (no size floor) and `generate` (client-sized context). `GET /v1/capability` accepts `class`, `context_tokens` and `concurrency`. New models `qwen3.5-4b` and `qwen3.5-0.8b`, and vision aliases `qwen3.5-9b-vl` and `qwen3.8-27b-4bit-vl` that share their base's download via `[model] weights_of`.
- `load-model` accepts `context` (refused above the backend's `max_context` with `400 context_over_limit`); SDK `loadModel(model, {context})`. The 8-bit 27B is now Mac only.
- Ollama upstreams are called through native `/api/chat`, so `context_tokens` (`ChatOptions.contextTokens`) and the tag's own context are honoured instead of a silent 4096.
- ASR: optional `initial_prompt`, new `faster-whisper-large-v3-turbo` on cuda-linux; denoise: new `vocals-roformer`.
- mlx-lm `top_logprobs` raised to 40 via an env patch (`crucible env patch llm`); stopping engine processes now works on Windows.

## 1.0.23 — 2026-09-22

- On the Mac, the accelerator guard now checks what the unified memory pool can hold rather than a free-memory sample, so an open browser no longer blocks loading a model the capability walk selected.

## 1.0.22 — 2026-09-21

- Job reads (and the SDK's `Job`) gain `chunks_total` and `chunk_at`, so clients can show progress and pace for chunked renders.
- `DELETE /v1/voices/{id}` returns 204 for a voice that is already gone; shipped voices still refuse with `voice_not_custom`.
- Voice rows gain `orphan`: true for a local-path voice that nothing is using.

## 1.0.21 — 2026-09-21

- The chat proxy retries a request once on a fresh connection when the socket is lost before a reply, and keeps pooled connections shorter than the engine's keep-alive. This fixes spurious `502 engine_unreachable` errors. Timeouts are not retried.

## 1.0.20 — 2026-09-21

- Fixed every Higgs TTS batch failing with a NameError (narrator pin updated).

## 1.0.19 — 2026-09-21

- Mac page reading batches scanned pages of slightly different sizes again, by grouping pages on the image processor's grid instead of exact pixel size. This fixes timeouts on whole books.

## 1.0.18 — 2026-09-21

- A running server now picks up changes to its own `config.toml` on the next request, so `GET /v1/capability` no longer needs a restart after `crucible install`.

## 1.0.17 — 2026-09-21

- The Mac can now read pages: `dots-ocr` gains an mlx-darwin block, served by Crucible's own in-process server on mlx-vlm 0.7.1, 12 pages wide.

## 1.0.16 — 2026-09-21

- The plain-language capability `summary` now actually appears in `GET /v1/capability` (it was missing in 1.0.15).
- Configs written by older versions still load after the capability record gains new fields.

## 1.0.15 — 2026-09-21

- Jobs survive a server restart: job records are saved next to their artifacts. A job that was running comes back as `interrupted` (not `failed`) with `chunks_done`, so a client can resubmit only the missing chunks. New optional `client_ref` on jobs; SDK adds `interrupted`, `clientRef`, `interruptedAt` and `chunksDone`.
- Each capability decision gains a plain-language `summary` for end users, beside the operator-facing `reason`.
- The SDK sends `X-Crucible-Client`, so browser clients show their own name instead of the browser's User-Agent.
- `deploy.sh` refuses to restart a server that is running jobs, streams, chats or a lease; `--interrupt` overrides.
- Unjudged TTS batches (`retake: false`) now render batched instead of one at a time, and rows are written as they finish (narrator pin updated).

## 1.0.14 — 2026-09-20

- A `load-model` / `load-voice` job now always reports `lease_id`, as `null` when no lease was asked for, both in the `done` frame and in `GET /v1/jobs/{id}`.
- The TypeScript SDK's `JobStatus` gains `leaseId`, read strictly for the two loader job types.
- Note for clients: servers older than 1.0.13 refuse the `lease` param on a load with `400 invalid_params`.

## 1.0.13 — 2026-09-20

- `load-model` and `load-voice` accept `params.lease {act, ttl_seconds}` and return a `lease_id`, so a load can hold the card it made resident. Without it, behaviour is unchanged.
- A lease that expires now unloads the card on the next idle tick, so a client that dies mid-run no longer strands a model on the GPU.
- `GET /v1/jobs/{id}` now includes a job's terminal facts (such as `lease_id` and `resident`), so a client that lost the event stream can recover its lease.
- SDK: new `LeaseOnLoad` and `LoadModelOptions` types, `lease` on both load calls, and `resident.heldBy` / `unclaimedSince` and `chat.maxInFlight` / `maxInFlightBasis` on activity.

## 1.0.12 — 2026-09-20

- A model or voice load that fails in any way (including a cancel mid-load or a malformed engine reply) now always shuts its engine down, instead of leaving an untracked GPU process behind.
- New tests pin the refusal paths: a refused chat request never takes an in-flight slot and never counts toward the `Retry-After` median.

## 1.0.11 — 2026-09-20

- `/v1/activity`'s `resident` block gains `held_by` (what is currently holding the loaded model) and `unclaimed_since` (when it stopped being held by anything).
- These fields are reporting only; nothing is unloaded automatically in this release.

## 1.0.10 — 2026-09-20

- The chat proxy now limits in-flight requests on serial engines (mlx-lm on the Mac) to the engine's measured concurrency plus one, instead of silently queuing them until clients time out.
- Excess requests are refused with `503 chat_queue_full` (nothing reaches the engine), with a `Retry-After` based on the median of recent completions.
- `/v1/activity` publishes `chat.max_in_flight` and `chat.max_in_flight_basis` so clients can size their request pool. Batching engines (vLLM, mlx-vlm) remain unbounded.

## 1.0.9 — 2026-09-20

- Engine and worker logs are now appended across restarts instead of overwritten, so reloading a hung model no longer erases the log of the hang. Each run starts with a visible header.
- Log tails and fatal-error checks read only the current run, so an old out-of-memory line no longer blocks the next start.

## 1.0.8 — 2026-09-20

- The server's keep-alive is now 75 seconds on both its HTTP entry points, fixing intermittent `ECONNRESET` on the first request after an idle gap.
- The TypeScript SDK retries a GET or HEAD once if the connection resets before any response arrives (never a POST).
- A render no longer substitutes the voice manifest's `max_num_seqs` when the client sends no `width`; the engine keeps its own width. This restores full batch width on the Mac (about 12.9x realtime vs 5.5x). The job's `done` reports the stated width, or `null`.

## 1.0.7 — 2026-09-19

- The TTS render request gains `retake`, `band` and `width`; new refusals `retake_without_band`, `band_malformed` and `width_over_serving`. `chunk_too_long` and `unknown_take` are retired, so renders are no longer refused by chunk length.
- Render results now report the full sampling settings applied and the weights used.
- Voice manifests may omit `max_chars` and `[voice.pace]`. `[voice.serving]` gains optional `mem_fraction` and `context_length`, and `serving` now appears on the `/v1/voices` row.
- The narrator pin moves to a build that reads the new retake, band and width fields.

## 1.0.6 — 2026-09-19

- Voices can now be published with their weights: a `crucible-voice.toml` at the root of the HuggingFace repo, plus per-machine `pins.toml`. `PUT /v1/voices/{id}` accepts `{"pin": {...}}` (repin) or `{"voice": {...}}` (local manifest), and the pin is validated before anything is written.
- New CLI: `crucible voices card`, `crucible voices check`, `crucible voices pin` and `crucible voices export`. The `/v1/voices` row gains `manifest`, `pace_basis`, `max_chars_basis` and `inherited_from`; `basis = "inherited"` requires `inherited_from` in the manifest.
- `crucible init` writes a `[tts.<engine>]` table to `config.toml` holding the box's TTS memory footprint. A server without one refuses pinned voices with `engine_footprint_unset`.
- Automatic WSL on Windows: the tray decides and starts the WSL move at every start. The host door gains `GET /install` and `GET /install/events`, the outcome is recorded in `wsl-outcome.json`, and the bootstrap SDK gains `installStatus()` and `watchInstall()`.
- Installs now show download progress for the Ubuntu image and the interpreter. The network probe checks every package index the install needs, and `crucible install` refuses with `env_disk` before downloading when the disk is too small.
- `crucible lan enable` refuses when the engine on the port is the native Windows engine (the forward would loop back on itself).

## 1.0.5 — 2026-09-19

- Fixed the Windows host carrying its WSL guest forward in the wrong distro name; it now uses the distro it manages.
- `wsl.exe` error messages (UTF-16) are now decoded correctly instead of appearing as NUL-interleaved text.
- `deploy.sh` waits up to 300 s for the PC's guest record.

## 1.0.4 — 2026-09-19

- The Windows host now waits for presence to be measured before carrying the WSL guest to the new release, and logs why when it does not.
- Fixed `engine_version_stale` wrongly refusing a Windows install over a WSL guest that had not yet upgraded; an unreadable config is now refused as `local_config_unreadable`.
- `ship.sh` prints its timing table even when a step fails.

## 1.0.3 — 2026-09-19

- Releases now carry only code: the Python interpreter is downloaded from python-build-standalone, the WSL image from Canonical, and environments are installed from their publishers. Environment packs, `crucible envpack` and `crucible install --build` are removed. Installers verify the wheel against a published `.sha256`.
- Installers install the latest promoted release and never downgrade: new refusals `crucible_already_latest`, `install_older_than_running`, `install_would_downgrade` and `release_channel_unreadable`; explicit rollback via `--rollback-to` / `-RollbackTo`. An API version mismatch is now reported as `api_version_mismatch`.
- New `crucible api` client command covering every server route (jobs, streams, voices with `voice-write` / `voice-remove`, settings), printing JSON.
- Finished jobs are now cleaned up: fetched or older than `[jobs] retention_days` (default 7). A reaped job answers `404 job_reaped`; uploads are moved into their job and a reused one gets `409 blob_consumed`.
- `/v1/activity` and `/v1/health` gain `stopping`; while an engine process is still shutting down, every load, claim and stream refuses with `engine_still_stopping`. A cancelled load no longer leaves the model resident.
- Voices may name local weights by `path` + `identity`; stream `done` frames carry `gap_sec` (the player inserts the pause); voice pace may be unmeasured or must be symmetric unless `edges = "percentile"`; `ServerInfo.pagesEngine` in the SDK; page concurrency is now 12.

## 1.0.2 — 2026-09-18

- On WSL (cuda-linux), vLLM's KV cache is now sized in bytes against the card (`--kv-cache-memory-bytes`) instead of a fraction of it, fixing models that failed to load with "No available memory for the cache blocks".
- A load that cannot fit enough KV cache is refused up front with `insufficient_kv_cache`, naming every term.
- `qwen3.5-9b`'s memory figures on cuda-linux are re-measured.
- `API_VERSION` is unchanged; 1.0.0 and 1.0.1 clients still work.

## 1.0.1 — 2026-09-17

- New `PUT /v1/voices/{id}` and `DELETE /v1/voices/{id}` for installing and removing custom voice manifests on a remote server; `revision` may be omitted and is resolved to the repo's head.
- The bf16 27B model is replaced by `qwen3.8-27b-8bit` (FP8 on cuda-linux, MLX 8-bit on the Mac). Display names now show precision on both 27B variants.
- SDK: `PairingRequest` gains `approvalRequired`, so clients can tell open pairing from approval-required.

## 1.0.0 — 2026-09-17

- New `crucible lan {enable,disable,status,reconcile,explain}` opens the WSL engine to the local network (port proxy plus firewall rule, one UAC prompt).
- Pairing is now open by default: requests are approved immediately and the first poll returns the token. Set `[auth] open_pairing = false` to require approval.
- `/v1/info` probes get a 15 s timeout, so a healthy engine with many models no longer reports "timed out".

## 0.6.12 — 2026-09-17

- An engine that is answering always has an owner, fixing the case where every authenticated route returned 503 (including `/quit`). Empty-token refusals now say which cause applies.
- Installers download the script to a file before running it, so a truncated download can no longer half-install; `--force` reinstalls a machine already on that release.

## 0.6.11 — 2026-09-17

- Recovery can now start a WSL guest installed as a system unit; previously the tray's Start could not bring a stopped guest back.

## 0.6.10 — 2026-09-17

- Windows can stop a WSL guest that runs as a system unit, fixing upgrades stuck with `HTTP Error 409: Conflict`.
- Error messages from the host now include the server's error code and message instead of just the HTTP status.

## 0.6.9 — 2026-09-17

- Stopping a WSL guest's user unit is now confirmed correctly, fixing `local_stop_failed` during upgrade.
- `install.ps1` uses Windows' own `tar` instead of whichever one is on PATH (fixes zstd failures from Git Bash).

## 0.6.8 — 2026-09-17

- Custom voices without a release: TOML manifests in `<CRUCIBLE_HOME>/voices/` are served alongside (and override) the shipped set after an engine restart.
- Stopping a user unit inside a WSL guest now works (via the system manager), fixing upgrades that could never activate.
- Releases rebuild only environment packs whose recipe changed; unchanged packs are carried from the previous release by reference. New release tooling: `scripts/bump.py`, `scripts/ship.sh`, `scripts/deploy.sh`, `scripts/tests.sh`.

## 0.6.7 — 2026-09-16

- Installers no longer embed a version: with no `--release` or `CRUCIBLE_RELEASE` they ask GitHub for the newest release, and fail with `release_lookup_failed` if they cannot.
- Can read models from the local Ollama store on `llama-windows`; llm rows report `ollama_copy` when the machine already has a matching Ollama model.
- The translate/simplify floor drops to `qwen3.5-9b`; a refused class now mentions using API keys when it can be routed.
- Memory estimates split into weights, overhead and KV-per-token (`[backends.<kind>.memory]`); llm rows publish `max_context`, and model manifests require `trained_context`.
- New generated `docs/API.md` reference. Voice pins for deathstalker, mistborn and owen updated to the weights in service.
- Fixed upgrading a WSL guest that still has an older user unit.

## 0.6.6 — 2026-09-16

- The WSL install now checks the guest (systemd, network, root access) after importing the distro; `linger_unreadable` is renamed `guest_root_unreachable`. The install can no longer loop forever on a repair that changes nothing.
- The guest service is installed with root via `wsl.exe -u root`, and a guest's old user unit is retired on upgrade.
- Fixed upgrade refusals: the stale-engine check now only judges the engine this installation runs, and a controller that closes its socket on quit counts as gone.
- SDK: both local-model settings fields are now required.

## 0.6.5 — 2026-09-16

- Fixed upgrades blocked by orphaned `wsl.exe` processes holding the install directory; child processes now start in `CRUCIBLE_HOME`.
- An existing launcher for this Crucible is replaced on upgrade; someone else's file is refused with instructions to move it.
- Removed three upgrade refusals that fired on healthy machines (engine owned by WSL unit, guest outliving its controller, `/quit` missing on 0.6.0).

## 0.6.4 — 2026-09-16

- Inside WSL, the server is now installed as a system unit (`/etc/systemd/system/crucible.service`), because WSLg hides the user D-Bus on a stock install. Outside WSL nothing changes.
- An upgrade now restarts a running service whose definition changed, and starting refuses with `engine_version_stale` if the old engine is still answering.

## 0.6.3 — 2026-09-16

- Apps can choose a local model per class through a `[local_models]` table. `GET /v1/settings` gains `local_models` and `local_model_choices` (with `fits` and `installed`); a model that will not fit is refused with `local_model_does_not_fit`.
- A failed WSL move is rolled back as a whole.
- POSIX installs wait for authenticated readiness before reporting success; the installer's error message no longer runs npm by mistake.

## 0.6.2 — 2026-09-16

- Fixed fresh POSIX installer parsing and Mac core initialization.
- Module installation checks recognize the native llama.cpp runtime.
- WSL activation is verified before native model weights are retired.
- Release core artifacts are built from an explicit source commit, and release publication is serialized.

## 0.6.1 — 2026-09-16

- New `align-longform` job type for aligning a whole audiobook. The client sends the book's sentences and the m4b. The server transcribes, coarse-aligns, runs the Qwen3 aligner and writes the VTT. Bad input is refused before any work starts: sentences out of reading order, blank or duplicate sentences, an unsupported language, or a `chunk_s` over 300 s.
- On cuda-linux, `tts` now renders Higgs on SGLang-Omni instead of vllm-omni, using a Python 3.12 env. `crucible install tts` now creates the two CUDA toolkit symlinks that flashinfer needs. On mlx-darwin, renders now use a measured batch width and run up to about 7x faster.
- Cancelling a `tts` render now stops it. The job ends `cancelled` instead of failing on narrator's `stopped` acknowledgement. If the engine does not stop within 120 s, the voice is unloaded and the job still ends `cancelled`.
- The `denoise` separator now stays loaded across jobs under a lease, so a book costs one model load instead of one per block. `unload-denoiser` was added. Only the primary stem is published, and `done.extra.load_seconds` reports the load time.
- `llm` models now start with `--language-model-only`, so the vision tower is never loaded (about 0.85 GiB freed). `qwen3.5-9b` now serves a 16384 context on every backend.
- New config key `advertise` (defaults to empty) declares addresses that something else forwards to this server. They are added to the URLs and pairing lines the server hands out. The Windows orchestrator has a new `POST /quit` route for a clean shutdown. Fixes: `asr` on cuda-linux reported ready but could not find its CUDA libraries at the first transcribe. A drifted env stamp can now be corrected without rebuilding the env.

## 0.6.0 — 2026-09-15

- The GPU card is cleared as soon as nothing holds it. Clients can take a lease with `POST /v1/models/{id}/lease`, renew it with `POST /v1/leases/{id}/heartbeat` and release it. A lease can name a voice or an aligner, so a book rendered chapter by chapter loads its voice only once. Lease refusals are `leased` and `not_resident`.
- Installs no longer need conda. `crucible install <type>` downloads a prebuilt env pack from the release; `--build` builds it locally instead. `install.sh` and `install.ps1` install a bare server and print a pairing line. New CLI commands: `crucible uninstall` (keeps weights unless you pass `--purge-weights`; supports `--dry-run`) and `crucible service install|uninstall|start|stop|status`. `@crucible/bootstrap` is published as a release asset.
- New operator web page at `/ui/` (`GET /` redirects to it), with status, tasks, job types, catalog, settings and app pairing. New routes: `GET /v1/setup`, `/v1/tasks` for installs and weight pulls over HTTP (pulls can be cancelled), and `DELETE /v1/catalog/{kind}/{id}`. New command `crucible token --url` prints the pairing line.
- New settings and routing: `GET /v1/settings` and `PUT /v1/settings`, the `[routes]` config table, `[upstreams.anthropic|openai|ollama]` and `POST /v1/settings/upstreams/{name}/test`, so a capability class can forward chat to a cloud or Ollama upstream. Upstream keys are write-only. The OpenAI-compatible API is now also served at `/openai/v1`. Model manifests can set sampling and thinking defaults in a `[defaults]` table. `ChatOptions.act` in the SDK sends `X-Crucible-Act`.
- Windows is now a backend, `llama-windows`, running llama.cpp `llama-server` with GGUF weights for `dots-ocr`, `qwen3.5-9b` and `qwen3.8-27b-4bit`. `crucible host`, now `crucible orchestrator`, is a Windows tray app that keeps the WSL engine running and can restart it. A distro you name in `[orchestrator] distro` can also be managed. On the Mac, `asr` now runs on mlx-whisper (`vad_filter` is refused there) and `align` runs on MPS.
- New `denoise` job type, which shares the rvc env. Zero-shot voices now load with a reference clip, and voice rows report `needs_reference`. Fine-tuned voices now declare a second retake rung at temperature 0.7, so a retake does not reuse the settings that caused the problem. App modules now name capability classes, and each server picks the model for its own machine.

## 0.5.0 — 2026-09-13

- New `GET /v1/activity` shows the whole server in one read: running and queued jobs with position, progress, last message and the calling client, the resident model, any open TTS streaming session (`claim`, with counts and a `progress` that is always `null`) and in-flight chat completions. The accelerator probe is opt-in with `?accelerator_probe=true`. The SDK gains `activity()`.
- `POST /v1/jobs` no longer queues behind a busy lane: it answers 409 `server_busy` naming the holder, job, type, model, status, since and progress. The SDK reads this as `CrucibleBusy` (with `busyLine`) and adds `isServerSpecificRefusal`; it does not retry on its own.
- Capability selection: `crucible install` now probes the card and records, per capability class, which model fits or the number that ruled it out. New `crucible capability` command re-decides without reinstalling (`--write` can only turn a type off), and new `GET /v1/capability` returns the ten `classes` (align, analysis, asr, clean, echo, pages, rvc, simplify, translate, tts), or 503 `capability_undecided`.
- Chat completions accept an optional `X-Crucible-Act` header naming the act (for example translate vs simplify); an unknown value is refused before the completion runs.
- TTS `chunk` events now carry narrator's `guard` verdict, forwarded unchanged (`null` when narrator says nothing), and the SDK exposes it. This SDK needs a server that sends the field. The tts recipes now pin a narrator commit that can emit it. The streaming door stays unguarded by design.
- Fixes: `desktop_allowance_bytes` is 3 GiB on cuda-linux and 25% of unified memory on mlx-darwin (`--desktop-allowance-bytes` still overrides). `crucible doctor` no longer calls a healthy Mac unhealthy over vLLM patches it does not use, and it checks the v3 sentinel patch (older envs now report stale). The `thirdreich` voice's safe band is corrected from 600-1000 to 500-700.

## 0.4.0 — 2026-09-13

- New TTS streaming door: `POST /v1/tts/stream` opens a session (one at a time), `GET /v1/tts/stream/{id}/events` streams its audio and events over SSE, `POST /v1/tts/stream/{id}` sends an op (`say` with a required `take`, or `cancel`), and `DELETE /v1/tts/stream/{id}` closes it.
- Per-row cancel works even though narrator can only cancel a whole batch: rows that are cancelled along with it are resubmitted, and a new `restart {id, from_seq, reason}` frame tells the client where the good audio starts again.
- A dropped stream can reattach with `Last-Event-ID` within a 15-second grace window. A request for frames that are no longer held is refused with `replay_unavailable`.
- A streaming session and the job lane can no longer use the engine at the same time. Jobs that touch the card are refused with `engine_in_use` while a session holds it.
- SDK: `stream({voice, language})` returns a session that you iterate for audio, plus `say()`, `cancel()`, `cancelAll()` and `close()`, and it reattaches by itself after a drop. `info()` no longer fails on a capability it cannot read: it returns that capability marked `unreadable`.
- Fix: older configs no longer break when new job types are added. A missing `enable_<type>` key now reads as off, and `crucible doctor` lists those keys (there is no need for `init --force`).

## 0.3.0 — 2026-09-13

- New `tts` job type, with narrator as a managed engine. Voices are manifests listed at `GET /v1/voices`. `load-voice` / `unload-voice` put a voice on the card. The render job turns text chunks into one `<index>.flac` per chunk and emits a `chunk` event per row. A voice's cap is `max_chars` (characters), and `capped`/`tokens` are `null` when narrator does not report them. New CLI: `crucible voices list|pull` and `crucible install tts --narrator-engine`. Turn it on with `[jobs] enable_tts`.
- New `asr` job type (faster-whisper, six pinned models, cuda-linux only). It has no default model, and both ffmpeg and an explicit model, language and options are required.
- New `align` job type (Qwen3-ForcedAligner) with per-chunk `cue` events and an `unload-aligner` job. New `rvc` job type, with seven pinned models and a `crucible rvc` command; it needs its base assets under `~/.crucible/rvc-base/`. Enable them with `crucible init --enable-align --enable-rvc`.
- New `GET /v1/accelerator` reports what holds the card, including `unattributed_bytes`, without evicting anything. It returns 503 `accelerator_unreadable` when it cannot see the card. `/v1/health` gains `resident_kind`. `/v1/info` lists each capability once and adds `job_types`.
- Models: the `dots-ocr` page reader (cuda-linux). Every manifest now requires `modalities`. `qwen3.5-27b` is renamed to `qwen3.8-27b`, and `qwen3.8-27b-4bit` is added for 24 GB cards. A backend can set its own `context_default`. `/v1/models` and `/v1/openai/models` report `max_model_len` and `fingerprint`, and provenance sidecars now record the revision and fingerprint.
- Proxy and fixes: a client that disconnects now cancels the engine's request (499 `client_disconnected`). Request bodies are forwarded byte for byte on vLLM, and an engine's own 400 is passed through. vLLM now loads under WSL2 (pinned memory). The 9B no longer fills the card. `crucible doctor` no longer crashes. The SDK passes unknown event kinds through as `unknown` and adds `voices()`, `loadVoice()`, `unloadVoice()`, `accelerator()`, `asr()`, `render()`, `writeArtifactsTo()`, and `responseFormat`/`seed` for chat.

## 0.2.0 — 2026-09-12

- New `llm` job type: `crucible install llm`, manifests for `qwen3.5-9b` and `qwen3.5-27b`, and `load-model` / `unload-model` jobs that keep one model resident (vLLM on cuda-linux, mlx-lm on mlx-darwin).
- New routes: `GET /v1/models`, `/v1/openai/chat/completions` (streaming and non-streaming) and `/v1/openai/models`. Completions always report Crucible's model id, and `/v1/health` reports `warming` for the whole of a load.
- Loads are refused by name, permanent reasons first: `backend_unsupported`, `insufficient_memory`, `env_missing`, `model_not_installed`, `accelerator_busy`. A model too big for the card is no longer sent off to download.
- SDK: `models()`, `loadModel()`, `unloadModel()`, `chat()` and `chatStream()`, with a `thinking` option for reasoning models. The server can also be run with `python -m crucible`.

## 0.1.0 — 2026-09-12

- First release: the server handshake with API v1, bearer-token auth, SSE job events and provenance sidecars, on two backends (`cuda-linux` and `mlx-darwin`). Windows is refused.
- CLI: `crucible init`, `crucible serve`, `crucible doctor` (`--json`) and `crucible token --show`, plus an `echo` test job type enabled with `[jobs] enable_echo`.
- `@crucible/client`, the TypeScript SDK with no runtime dependencies, ships in the same release as the server (sdist, wheel and `crucible-client-<ver>.tgz`).
