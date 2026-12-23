# The Crucible API

**GENERATED — do not edit.** `python scripts/gen-api-docs.py` writes this file
from the FastAPI app the server actually runs, and `scripts/release.sh` refuses a
cut when it is stale. Change a request or answer model and regenerate; never edit here.

Every running server serves this same reference, for itself: `GET /docs` (a page),
`GET /v1/docs.md` (this markdown), `GET /v1/docs` (the index as JSON, with each job
type's params schema) and `GET /v1/openapi.json`. None of them needs a token.

Every route is under `/v1` unless it says otherwise. A server's `[auth] mode`
(`GET /v1/ping` says it as `auth`, docs/DESIGN.md section 9) decides the token:
with `token`, protected routes need `Authorization: Bearer <token>` **and**
`X-Crucible-Api: 1`, checked in that order; with `none`, like Ollama, they need
only `X-Crucible-Api: 1`, and a bearer sent anyway is ignored. A request without
the version header is refused `426 api_version_required` naming it. A whole call
against a server with `auth: none`:

```
curl -s http://127.0.0.1:7100/v1/ping
curl -s -H 'X-Crucible-Api: 1' http://127.0.0.1:7100/v1/health
curl -s -H 'X-Crucible-Api: 1' -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hi"}]}' \
  http://127.0.0.1:7100/v1/openai/chat/completions
```

Against a server with `auth: token`, add `-H 'Authorization: Bearer <token>'`.

An error is always a JSON body under an `error` key holding `code`, `message` and
sometimes `details`. Crucible refuses by name and with numbers: branch on `code`,
show a person the `message`.

The prose for WHY a field exists lives in the internals docs (`docs/internals/*.md`); what
is here is what you may send and what comes back.

## How to prompt each model

What each model's trainers and users say it expects, every claim cited and marked official or community. One guide per model or family; open it by its name or by any model id it covers (`GET /v1/prompting/<model>.md`), or list them all with `GET /v1/prompting`. Each job type and model route below links its own.

| guide | models | read it |
| --- | --- | --- |
| YuE2 3B: how to prompt it | `yue2-3b` | [/v1/prompting/yue2-3b.md](/v1/prompting/yue2-3b.md) |
| Stable Audio 3.0 Medium: how to prompt it | `stable-audio-3-medium` | [/v1/prompting/stable-audio-3-medium.md](/v1/prompting/stable-audio-3-medium.md) |
| Stable Audio 3.0 Small SFX: how to prompt it | `stable-audio-3-small-sfx` | [/v1/prompting/stable-audio-3-small-sfx.md](/v1/prompting/stable-audio-3-small-sfx.md) |
| Qwen-Image 2.1: how to prompt it | `qwen-image-2.1` | [/v1/prompting/qwen-image-2.1.md](/v1/prompting/qwen-image-2.1.md) |
| DreamShaper XL Lightning: how to prompt it | `dreamshaper-xl-lightning` | [/v1/prompting/dreamshaper-xl-lightning.md](/v1/prompting/dreamshaper-xl-lightning.md) |
| LTX-2.5 Distilled: how to prompt it | `ltx-2.5-distilled` | [/v1/prompting/ltx-2.5-distilled.md](/v1/prompting/ltx-2.5-distilled.md) |
| LTX-2.3 Dub-It: how to prompt it | `ltx-2.3-dubit` | [/v1/prompting/ltx-2.3-dubit.md](/v1/prompting/ltx-2.3-dubit.md) |
| Higgs TTS v3: how to feed it text | every voice it serves | [/v1/prompting/higgs-v3.md](/v1/prompting/higgs-v3.md) |
| Drama 3: how to feed it text, and rendering it vs Higgs (app guide) | every voice it serves | [/v1/prompting/drama3.md](/v1/prompting/drama3.md) |
| Qwen 3.5 (0.8B, 2B, 4B, 4B 8-bit, 9B, 9B with vision): how to prompt it | `qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`, `qwen3.5-4b-8bit`, `qwen3.5-9b`, `qwen3.5-9b-vl` | [/v1/prompting/qwen3.5.md](/v1/prompting/qwen3.5.md) |
| Qwen 3.8 27B (4-bit, 4-bit with vision, 8-bit): how to prompt it | `qwen3.8-27b-4bit`, `qwen3.8-27b-4bit-vl`, `qwen3.8-27b-8bit` | [/v1/prompting/qwen3.8-27b.md](/v1/prompting/qwen3.8-27b.md) |
| Qwen3 Embedding 8B: how to use it | `qwen3-embedding-8b` | [/v1/prompting/qwen3-embedding-8b.md](/v1/prompting/qwen3-embedding-8b.md) |
| Qwen3 Reranker 8B: how to use it | `qwen3-reranker-8b` | [/v1/prompting/qwen3-reranker-8b.md](/v1/prompting/qwen3-reranker-8b.md) |
| dots.mocr: how to use it | `dots-mocr`, `dots-ocr` | [/v1/prompting/dots-mocr.md](/v1/prompting/dots-mocr.md) |
| Qwen3-ASR (0.6B, 1.7B): how to use it | `qwen3-asr-0.6b`, `qwen3-asr-0.6b-mlx`, `qwen3-asr-1.7b`, `qwen3-asr-1.7b-mlx` | [/v1/prompting/qwen3-asr.md](/v1/prompting/qwen3-asr.md) |
| Whisper (large-v3-turbo, tiny): how to use it | `whisper-large-v3-turbo`, `whisper-tiny` | [/v1/prompting/whisper.md](/v1/prompting/whisper.md) |
| SAM 2.1 Hiera Large: how to use it | `sam2.1-hiera-large` | [/v1/prompting/sam2.1-hiera-large.md](/v1/prompting/sam2.1-hiera-large.md) |

## Every command

Every route this server answers and every job type it runs, one line each. The sections below give each one in full.

| route | what it does |
| --- | --- |
| `POST /anthropic/v1/messages` | An Anthropic Messages request (POST /v1/messages in Anthropic's API) answered by this server's own model, so Claude Code and the Anthropic SDKs can use it: set the base URL to `http://<host>:7100/anthropic`, the token as the bearer (`ANTHROPIC_AUTH_TOKEN`), and send the API-version header with version 1, as every door takes it (Claude Code: `ANTHROPIC_CUSTOM_HEADERS`; docs/internals/api.md). |
| `POST /anthropic/v1/messages/count_tokens` | Anthropic's token count (POST /v1/messages/count_tokens) from the model's own tokenizer, for a model that is resident now. |
| `POST /openai/v1/chat/completions` | An OpenAI chat completion, proxied to the resident engine or, for a `<upstream>/<id>` model, forwarded to that upstream. |
| `POST /openai/v1/embeddings` | OpenAI's embeddings: `{object: "list", data: [{embedding, index}], model, usage}`, unit-length vectors, with what wrote them under `crucible` (its `model.fingerprint` is what to store beside them; docs/internals/api.md "Embed"). |
| `GET /openai/v1/models` | The resident model in OpenAI's list shape, then every model each configured upstream serves, as `<upstream>/<id>` (the id a chat sends to reach it). |
| `POST /openai/v1/rerank` | Cohere's and Jina's rerank: `{results: [{index, relevance_score, document?}], model, usage}`, most relevant first, `top_n` of them, with what judged them and every score in document order under `crucible`. |
| `GET /v1/accelerator` | What is on the card right now and which holders are Crucible's own processes. |
| `GET /v1/activity` | What this server is doing and how far along, in one read with no job id. |
| `GET /v1/capability` | What this server can hold, per capability class, and why not; `enabled: false` is an answer, not an error. |
| `GET /v1/capability/plan` | What an install (`?job_type=`) or a pull (`?subject=`) would give this card, decided live and writing nothing. |
| `POST /v1/capability/record` | Decide this card again and record it, as `crucible capability --write` does: the operator's "re-measure", never run by itself. |
| `GET /v1/catalog` | Every subject this backend can hold, installed or not. |
| `DELETE /v1/catalog/{kind}/{subject_id}` | Delete an installed subject's files. |
| `POST /v1/decide` | One answer distribution per question, read off the resident model's next-token logprobs; with `items`, one choice answer per item in one request. |
| `GET /v1/docs` | Every command this server answers, as data: each route with its door and one line, and each job type with its model, params schema, inputs, returns, notes, an example body and whether it is enabled here. |
| `GET /v1/docs.md` | The whole API reference as markdown: every route, every job type, every model. |
| `POST /v1/embed` | Unit-length vectors for a list of texts, each answer naming exactly what wrote them (`model.fingerprint`). |
| `GET /v1/events` | Every change on this server as one SSE stream, so an app need not poll: a `snapshot` first, then one event per change (jobs, the queue, queue sessions, the card, chats in flight, tasks, settings, the server stopping). |
| `GET /v1/gpu` | Who is using this machine's GPU: `marks` (anyone's, advisory), `crucible` (its resident model, claim, update hold and running jobs), `waiters` (the FIFO told when it frees), and `free`: no marks and Crucible not busy. |
| `POST /v1/gpu/marks` | Mark the GPU as in use and say who you are. |
| `PUT /v1/gpu/marks/{mark_id}` | Refresh a mark's `until` or `why`. |
| `DELETE /v1/gpu/marks/{mark_id}` | Release a mark. |
| `POST /v1/gpu/waiters` | Join the FIFO. |
| `DELETE /v1/gpu/waiters/{waiter_id}` | Leave the line. |
| `GET /v1/health` | Is this process alive, in one cheap read: `status` (`ok`, `busy` running a job, `warming` loading a model), the queue depth and what is resident. |
| `GET /v1/holds` | The live leases, oldest first. |
| `POST /v1/holds` | Open a lease on a model's or a TTS voice's residency. |
| `POST /v1/holds/{hold_id}` | Renew a lease for another `ttl_s`. |
| `DELETE /v1/holds/{hold_id}` | Release a lease. |
| `GET /v1/info` | Who this server is, what it runs on, what it serves, and the few fixed tables (terminal states, voice sources, service commands) a console shows. |
| `POST /v1/jobs` | Admit one job, or refuse by name. |
| `GET /v1/jobs/{job_id}` | One job's state: `status`, `progress`, `message`, its artifacts and, when it ended, its result or its error. |
| `DELETE /v1/jobs/{job_id}` | Cancel a job; a job still waiting in the queue is removed (reason `client`) and answers `status: removed`. |
| `GET /v1/jobs/{job_id}/artifacts/{name}` | One artifact's bytes, by the name the `done` event lists, with its media type. |
| `GET /v1/jobs/{job_id}/events` | The job's events as SSE, from the first: `queued`, `started`, `warming`, `progress`, `note`, then one of `done` (with its artifacts and the job type's result fields), `failed` (with `error`), `cancelled` or `removed`, after which the stream ends. |
| `POST /v1/jobs/{job_id}/hold` | Keep this job's artifacts for a later job's `{"artifact": {job_id, name}}` inputs until the hold is released or `retention_days` collects it. |
| `DELETE /v1/jobs/{job_id}/hold` | The chain is complete: release the hold and remove the job now. |
| `GET /v1/measurements` | This machine's measured table (CRU-27): one row per model and form on this backend, ranked by what Crucible computes each needs at its served context, with its `status`: `fits` (measured here), `does not fit` (a guard stopped it), `fits (inferred)` (its computed need is at most the measured total of the largest model that fit; `inferred_from` names it) or `untested`. |
| `GET /v1/models` | Every model this build has a manifest for, and where it stands here. |
| `POST /v1/ocr` | Read one page image: its regions in reading order, each with a category (heading, text, footer, table...), a box in pixels of the image sent, and its text. |
| `POST /v1/openai/chat/completions` | An OpenAI chat completion, proxied to the resident engine or, for a `<upstream>/<id>` model, forwarded to that upstream. |
| `POST /v1/openai/embeddings` | OpenAI's embeddings: `{object: "list", data: [{embedding, index}], model, usage}`, unit-length vectors, with what wrote them under `crucible` (its `model.fingerprint` is what to store beside them; docs/internals/api.md "Embed"). |
| `GET /v1/openai/models` | The resident model in OpenAI's list shape, then every model each configured upstream serves, as `<upstream>/<id>` (the id a chat sends to reach it). |
| `POST /v1/openai/rerank` | Cohere's and Jina's rerank: `{results: [{index, relevance_score, document?}], model, usage}`, most relevant first, `top_n` of them, with what judged them and every score in document order under `crucible`. |
| `POST /v1/pairing/decision` | Approve (`allow: true`) or deny a pairing request, naming its `id` and the `user_code` the asking client shows. |
| `POST /v1/pairing/poll` | How a pairing request stands: `pending`, `approved` (the answer then carries the server's `name` and its `token`), `denied` or `expired`. |
| `GET /v1/pairing/requests` | The pairing requests waiting for an answer: who asked, from where, and the `user_code` to compare. |
| `POST /v1/pairing/start` | Ask this server for a token. |
| `GET /v1/peer` | Who manages this engine, and this process's uptime. |
| `POST /v1/peer/claim` | An orchestrator states that it manages this engine; `force` takes it from another orchestrator. |
| `DELETE /v1/peer/claim` | The orchestrator releases its claim; releasing when nothing is claimed succeeds. |
| `GET /v1/ping` | Unauthenticated. |
| `GET /v1/playground` | One page per image, video and audio model this build declares: the params its form shows, with defaults and limits from its manifest, and its `standing`: `ready`; `download`, which its first job fetches by itself (409 `installing` names the task; `download_bytes` when the size is known); or `unavailable`, with `reason` saying why. |
| `GET /v1/playground/presets/{model}` | The presets saved for `model` on this server, by name: each a form's params (no seed) and when it was saved. |
| `PUT /v1/playground/presets/{model}/{name}` | Save (or replace) the preset `name` for `model`: `{"params": {...}}` with the form's own fields - text, numbers and true/false; a seed is refused by name. |
| `DELETE /v1/playground/presets/{model}/{name}` | Remove the preset `name` of `model`; 404 when there is none. |
| `GET /v1/prompting` | Every prompting guide this server carries: what the trainers and users say each model expects, cited. |
| `GET /v1/prompting/{name}.md` | One prompting guide as markdown, by guide name or by any model id it covers. |
| `GET /v1/queue` | What waits for the lane, in the order it will be offered it: the open queue session's items first, then first come, first served. |
| `GET /v1/queue/events` | Every change to the queue, for a dashboard: a `snapshot` first, then `added`, `moved`, `started` and `removed` as they happen. |
| `GET /v1/queue/sessions` | Every queue session open or queued: the open one first (it holds the lane, and its `idle_deadline` says when it would close idle), then the queued ones in line order, each queued one's `waiting_for` naming what holds it back. |
| `POST /v1/queue/sessions` | Ask for the server for a run of requests you cannot know in advance. |
| `GET /v1/queue/sessions/{session_id}` | Where the session stands: queued (and where), open (what it has run and has in flight, when it would go idle), or closed and why. |
| `DELETE /v1/queue/sessions/{session_id}` | End your session (reason `client`): an open one closes and the card is settled before this answers; a queued one leaves the line. |
| `GET /v1/queue/sessions/{session_id}/events` | The session's own stream: `queued {position, of}` and `moved`, then `opened`, then `closed {reason}`; `removed {reason}` in place of `closed` when it never opened. |
| `POST /v1/queue/sessions/{session_id}/touch` | "Still here", for a long gap on the client's side with nothing in flight. |
| `DELETE /v1/queue/{job_id}` | Take a waiting job, call or queue session out of the queue (reason `operator`), or end the open queue session; a job that has started is cancelled with DELETE /v1/jobs/{id}. |
| `POST /v1/queue/{job_id}/heartbeat` | Say the client that queued this job is still there. |
| `POST /v1/rerank` | A relevance probability per document for one query: P(yes) normalised against P(no) under the model's prompt (how to use it, with examples: docs/RETRIEVAL.md in the server's repo), so the same model's scores compare across calls and a fixed cutoff means the same thing every time. |
| `GET /v1/resolve` | Which model a request would be served by, without sending it: nothing is loaded, reserved or queued. |
| `GET /v1/resumable` | Every resume journal this server keeps, newest first, with progress, inputs and expiry. |
| `GET /v1/resumable/{resume_id}` | One journal, as `GET /v1/resumable` lists it. |
| `DELETE /v1/resumable/{resume_id}` | Discard a journal now; refused `resume_in_use` while a job writes it. |
| `POST /v1/server/restart` | Restart this server so it takes up `host` and `port` (and anything else a start reads), if nothing is working. |
| `POST /v1/server/updating` | Stop admitting work so a deploy can restart this server, if nothing is working. |
| `DELETE /v1/server/updating` | Let go of an update hold (a deploy whose install failed): work is admitted again. |
| `GET /v1/settings` | Every setting in config.toml this server reads, and what the running server is doing with them: where each class's work runs, the upstreams, the [server], [auth], [jobs], [queue], [hf], [tts.<engine>] and (on mlx-darwin) [video_desktop] keys, every job type's flag and verdict, the address it listens on now (`bound`) and the keys that wait for a restart (`restart_pending`). |
| `PUT /v1/settings` | Apply a partial settings patch, whole or not at all. |
| `PUT /v1/settings/audio/low-vram` | Set `[audio] low_vram` with `{"state": "on" \| "off" \| "auto"}`: `on` and `off` are the operator's and Crucible never changes them; `auto` lets Crucible turn it on exactly where this card cannot hold a splittable audio model whole. |
| `PUT /v1/settings/jobs/{job_type}` | Turn a job type on or off with `{"enabled": true \| false}`, as `crucible jobs enable\|disable` does and with the same refusals: `job_type_undecided` (no capability record), `job_type_cannot_hold` (the card cannot hold it) and `env_not_built` (install it instead). |
| `PUT /v1/settings/llm/concurrency` | Set how many requests one chat model runs at once on this server, with `{"model": id, "width": n}`, or `{"model": id, "width": null}` for what its manifest states. |
| `POST /v1/settings/token/rotate` | Replace this server's bearer token with a new one, at once. |
| `PUT /v1/settings/tts/{engine}` | Change `[tts.<engine>]` with an object of its keys: `memory_bytes_estimate`, `estimate_basis`, `estimate_note`, `max_num_seqs`, `max_num_seqs_note`, `mem_fraction`, `mem_fraction_note`, `context_length`, `context_length_note`, `serving_env`, `serving_env_note` (null removes an optional one; an unset `serving_env` serves the engine from its own env, and `sgl020` moves Higgs to sglang-omni 0.2.0). |
| `POST /v1/settings/upstreams/{name}/test` | List what an upstream serves, using the body's `key` or `url` when given, else the stored record. |
| `GET /v1/setup` | Everything an app needs to be pointed at this server in one read, including its token and pairing lines, and `network`: whether other devices can reach it (`reachable`, `urls`), said as a `sentence`, and when they cannot, `how` to open it, the one `command` that does (when one exists) and what that `changes`. |
| `GET /v1/tasks` | The last few tasks, newest first. |
| `POST /v1/tasks` | Admit one operator task (pull, install, module, engine, engine-restart, repair, measure or measure-climb), or refuse by name. |
| `GET /v1/tasks/{task_id}` | One task's state: type, status, progress, and its error when it failed. |
| `DELETE /v1/tasks/{task_id}` | Cancel a task. |
| `GET /v1/tasks/{task_id}/events` | The task's events as SSE, ending with `done`, `failed` or `cancelled`; the same shape and resume rules as a job's. |
| `POST /v1/tts/stream` | Open the one streaming session this server will hold at a time, inside a queue session: the client's own (the session header, or the open one it holds), else one opened for the stream, which waits in the line like any session and closes with the stream. |
| `POST /v1/tts/stream/{session_id}` | One op: `say`, `cancel`, `cancel_all` or `close`. |
| `DELETE /v1/tts/stream/{session_id}` | The same as `{"op": "close"}`, for a client that only has verbs. |
| `GET /v1/tts/stream/{session_id}/events` | The session's SSE stream, audio included. |
| `GET /v1/update` | Whether a newer Crucible release is out for this machine: `current`, `latest`, `available`, `notes` (each newer release's `version`, `notes` and `page`, newest first), `checked_at`, `error` (why the last check failed, kept until one succeeds) and `checkout` (a server running from a git checkout offers no update), and `skipped` (the newest release passed over, and why). |
| `POST /v1/update/check` | Check for a newer Crucible now (the operator page's "Check for updates") and answer as GET /v1/update does. |
| `POST /v1/update/install` | Update this machine to the newest release (CRU-38: the "Update now" button), if nothing is working. |
| `DELETE /v1/update/install` | Cancel the update waiting for the work to finish (CRU-45): the hold ends and the server takes work again, as it was. |
| `POST /v1/uploads` | Store one file (multipart field `file`) for a later job. |
| `GET /v1/voices` | Every voice this build has a manifest for, and where it stands here. |
| `POST /v1/voices/updates` | Look up, on the Hub, the tag every voice here follows, and say which ones a pull would move. |
| `PUT /v1/voices/{voice_id}` | Pin a voice to a repo revision (`{"pin": ...}`) or write a local manifest override (`{"voice": ...}`), and return its `/v1/voices` row. |
| `DELETE /v1/voices/{voice_id}` | Remove this machine's pin or override for a voice; a shipped voice reverts to its packaged manifest. |
| `PUT /v1/voices/{voice_id}/anchor` | Store (or replace) the voice's anchor clip, what `history: anchor` feeds every chunk when the job sends no anchor seed of its own: `{"text": "<exact transcript>", "wav_base64": "<a WAV file>"}`, as `crucible voices set-anchor` does. |
| `DELETE /v1/voices/{voice_id}/anchor` | Drop the voice's stored anchor clip; a voice without one answers 204 too. |
| `GET /v1/voices/{voice_id}/manifest` | One voice's settings as a whole local manifest document, ready to edit and send back with `PUT`. |

Job types are submitted with `POST /v1/jobs` (`{"type", "model", "params", "inputs"}`); each is in full under **Job types** below.

| job type | what it does |
| --- | --- |
| `echo` | Copies every input to an artifact of the same name after a delay. |
| `load-model` | Starts an LLM engine for a model and leaves it resident, so the chat door (POST /v1/openai/chat/completions) and POST /v1/decide can use it. |
| `unload-model` | Takes the resident model off the card now, whichever job put it there (load-model). |
| `load-voice` | Starts narrator with a TTS voice and leaves it resident, for `tts` jobs and serialized TTS streams. |
| `unload-voice` | Takes the resident voice off the card now, whichever job put it there (load-voice or tts). |
| `tts` | Renders a batch of text chunks with a TTS voice, one FLAC per chunk. |
| `asr` | Transcribes one audio file to timed text with Whisper (faster-whisper on cuda-linux, mlx-whisper on a Mac) or Qwen3-ASR. |
| `align` | Forced alignment: places known text in time inside short audio windows with Qwen3-ForcedAligner, one window per chunk, all in one job. |
| `unload-aligner` | Takes the resident aligner off the card now, whichever job put it there (align). |
| `align-longform` | Aligns a whole audiobook to its book text: a rough faster-whisper transcript places each sentence, then Qwen3-ForcedAligner places the words, and out comes a WebVTT with one cue per sentence. |
| `rvc` | Voice conversion: re-voices every input through an RVC model, keeping each input's container, sample format and exact duration. |
| `denoise` | Separates audio into stems with a source-separation model: `vocals-roformer` splits vocals from the instrumental, `instrumental-roformer-becruily` and `instrumental-roformer-unwa-v1e` split the instrumental from the vocals (the instrumental is their target), `bleed-suppressor-roformer` cleans the voice left in an instrumental, and `denoise-roformer` splits dry speech from noise. |
| `unload-denoiser` | Takes the resident separator off the card now, whichever job put it there (denoise). |
| `image` | Makes one picture from a prompt (text-to-image), redraws an input picture (image-to-image), or regenerates the masked region of one (inpainting and outpainting). |
| `unload-image` | Takes the resident generator off the card now, whichever job put it there (image or load-image). |
| `load-image` | Puts an image model on the card and leaves it there, so the first job that uses it starts at once. |
| `audio` | Makes sound from words: sound effects and instrumental music with Stable Audio 3, songs with sung vocals (or instrumentals) with YuE2. |
| `unload-audio` | Takes the resident audio generator off the card now, whichever job put it there (audio or load-audio). |
| `load-audio` | Puts an audio model on the card and leaves it there, so the first job that uses it starts at once. |
| `segment` | Makes a mask from a picture: the main subject by itself (`birefnet`, background removal), or the object under your points or inside your box (`sam2.1-hiera-large`). |
| `unload-segment` | Takes the resident segmenter off the card now, whichever job put it there (segment or load-segment). |
| `load-segment` | Puts a segment model on the card and leaves it there, so the first job that uses it starts at once. |
| `video` | Makes a video clip with its own sound from a prompt (text-to-video), or brings a start picture to life (image-to-video), with LTX-2.5; on a Mac also makes the picture to a supplied soundtrack (audio-to-video), lips in sync, or (`ltx-2.3-dubit`) re-makes a reference video so its speaker says a new line (lip-dub). |
| `unload-video` | Takes the resident video generator off the card now, whichever job put it there (video or load-video). |
| `load-video` | Puts a video model on the card and leaves it there, so the first job that uses it starts at once. |
| `score` | Transcribes a recorded song into a YuE2-native ABC score with SheetSage2: the melodies (and, with `keep_harmony`, the chords), YuE2's section labels, and the form YuE2 plays an instrumental cover from. |
| `unload-score` | Takes the resident score transcriber off the card now, whichever job put it there (score or load-score). |
| `load-score` | Puts a score model on the card and leaves it there, so the first job that uses it starts at once. |

## Throughput

What the server already runs together, and what a client sends to get it.

| work | what to send |
| --- | --- |
| Chat (`/v1/chat/completions`) | Each resident LLM takes several chats at once and its engine batches them: `GET /v1/activity` gives `chat.max_in_flight` (16 for the shipped vLLM and mlx-lm models). Send independent chats concurrently, up to that many, not one after another. Past it a chat waits for a slot, or with `"queue": false` is refused 503 `chat_queue_full` at no cost. |
| Decide (`/v1/decide` with `items`) | Send every question about one text as the `items` of ONE request, not one request per question: the shared state (the messages every item shares) is read once and the items' tails go as rows of batched forwards over it (on mlx-lm and mlx-vlm). The engine also keeps the last 4 states it read (1 GiB together), and a later request whose state STARTS with a kept one skips that part of the reading: the reply's `cached_tokens` says how many tokens it skipped. So when several passes read the same long text (a transcript, a chapter), put that text first and each pass's own instructions after it, and send the passes over one text back to back. Reading a long state is usually most of a request, so this is the larger saving. On mlx-lm a decide request runs on the engine's generation thread: requests take turns with each other and with chats, so sending them at once does not run them at once. |
| Keeping a model loaded across jobs | A model a job loads is unloaded when nothing holds it, so a run of jobs, one after another, can pay a load each. Hold it for the run instead: open a queue session with the model (`POST /v1/queue/sessions`, docs/QUEUE.md "Queue sessions") and send each job with `X-Crucible-Session`, or take a lease (`POST /v1/holds`), which keeps it and steps aside when someone else needs the card. A session opens only when it reaches the front of the line: follow its events until `opened` before sending items, or they are refused 409 `session_not_open`. Close it (or end the lease) when the run is done. |
| Drama 3 (`tts`) | Send no `width`: the machine's setting applies (`max_num_seqs`; 8 on owens-mac-studio, where a sweep measured 8 faster than 12 and 16). On the PC with history none, `anchor`, or `anchor+recent` with `history_chunks` 0, each chunk is sent while the previous one's audio is still being decoded (`vocoder_overlap`, on by default), about 10x realtime with 1 anchor and no history. Send a book or chapter as one job, not a job per chunk. |
| `asr` (Qwen3-ASR) | One job is one file, cut into pieces server-side; send a long recording whole rather than pre-cut. On cuda-linux (vLLM) the pieces decode `max_batch` (8) at a time; on a Mac one at a time. Every job starts its own ASR engine and aligner (about 30 s on the PC before the first piece), so many short files each pay it. On a Mac `qwen3-asr-1.7b-mlx` decodes about 2.5x faster than `qwen3-asr-1.7b` and hears slightly fewer fillers. |
| `rvc` | One job takes many inputs: send a batch of files as one job, not one job per file. The server runs up to 96 pieces through each conversion process, so the voice loads once per batch rather than once per file. |
| `denoise` (separators) | One input per job, and the separator stays loaded between jobs, so separate jobs cost no reload. There is nothing to gain from cutting a file into chunks: send it whole. The separator runs the model on one window at a time (11 s for `vocals-roformer` and the two instrumental separators, 8 s for `denoise-roformer` and `bleed-suppressor-roformer`), starting one every `hop_s` seconds (8 unless the job sends `hop_s`, down to 0.5); time is about inversely proportional to the hop, so `hop_s: 2` takes about 4x as long as the default. It does not batch windows. |

## Discovery

Answered without a token. How a client finds a server, learns its api version, and learns from `auth` whether it needs a token at all.

### `GET /v1/ping`

Unauthenticated. Lets a client tell "wrong token" from "not a Crucible", and says in `auth` whether this server asks for a token at all (`token` or `none`).

*Door:* open

*Answers:* `200` Ping

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `crucible` | `True` | yes | — |  |
| `name` | string | yes | — |  |
| `api_version` | integer | yes | — |  |
| `pairing_version` | integer | yes | — |  |
| `auth` | `'token'` or `'none'` | yes | — | Whether every other route needs `Authorization: Bearer <token>` (`token`) or nothing (`none`, like Ollama: a bearer sent anyway is ignored). Answered here, without a token, so a client or an agent can tell before it asks anyone for one ([auth] mode, docs/DESIGN.md section 9). |
| `pid` | integer or null | no | — | The serving process's id on its machine. |
| `supervised` | boolean or null | no | — | Whether this process is the one the machine's service runs: false when a service is installed but this server was started some other way (by hand), and so holds the port the service needs; null where there is no service to be under. |

## Pairing

The token exchange. Start and poll need only the version header; approval is authenticated, because approving is the act that grants access.

### `POST /v1/pairing/decision`

Approve (`allow: true`) or deny a pairing request, naming its `id` and the `user_code` the asking client shows.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `user_code` | string | yes | — |  |
| `allow` | boolean | yes | — |  |

*Answers:* `200`, `422` HTTPValidationError

### `POST /v1/pairing/poll`

How a pairing request stands: `pending`, `approved` (the answer then carries the server's `name` and its `token`), `denied` or `expired`. Poll with the `id` and `device_code` from `POST /v1/pairing/start`. On a server with `[auth] mode = "none"` an approved `token` is null: there is nothing to hold, and the stored token is never handed out while nothing asks for it.

*Door:* `X-Crucible-Api: 1` only

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `device_code` | string | yes | — |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/pairing/requests`

The pairing requests waiting for an answer: who asked, from where, and the `user_code` to compare.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/pairing/start`

Ask this server for a token. Answers an `id`, a `device_code` to poll with and a short `user_code` the operator compares before approving it (on the operator page, or `POST /v1/pairing/decision`). No token is needed to ask; one is needed to approve.

*Door:* `X-Crucible-Api: 1` only

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `client_name` | string | yes | — |  |

*Answers:* `200`, `422` HTTPValidationError

## Setup

The operator page's own door: it hands out a token and the pairing line (no token on a server with `[auth] mode = "none"`).

### `GET /v1/setup`

Everything an app needs to be pointed at this server in one read, including its token and pairing lines, and `network`: whether other devices can reach it (`reachable`, `urls`), said as a `sentence`, and when they cannot, `how` to open it, the one `command` that does (when one exists) and what that `changes`. `auth` is `[auth] mode`. On a server with `auth: "none"` the `token` is null and the pairing lines carry no `#<token>`: nothing asks for one, and the stored token is not handed out, because it would let its reader in the moment `token` was turned back on.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

## What this server is

Identity, backend, and every model this build ships with — including the ones this card cannot hold, and why.

### `GET /v1/info`

Who this server is, what it runs on, what it serves, and the few fixed tables (terminal states, voice sources, service commands) a console shows.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200` Info

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `server` | object | yes | — |  |
| `role` | string | yes | — |  |
| `managed_by` | object of string or null | yes | — |  |
| `host` | object | yes | — |  |
| `features` | array of string | yes | — | What this server's API offers, by name (crucible/features.py; the list is in docs/API.md under Features). Check for a name rather than comparing versions. It says the routes exist in this build, not that a job type is enabled here: `job_types` says that. |
| `job_types` | array of string | yes | — |  |
| `capabilities` | array of object | yes | — |  |
| `verbs` | object | yes | — | The embed and rerank verbs (crucible/verbfacts.py): per verb its route, whether this server serves it now (`available`) and with which model (`registered`, and `reason`), its optional `package` and whether it is installed here, the `models` a request may name on this backend, and the per-call `limits`. Each model's own facts (dimensions, templates, token limits) are its `GET /v1/models` row's `embed` and `rerank`. |
| `pages_engine` | object | yes | — |  |
| `terminal_states` | TerminalStates | yes | — | The states after which a job or a task never changes again. |
| `voice_sources` | object of VoiceSourceLabel | yes | — |  |
| `service_commands` | array of ServiceCommand | yes | — |  |

## The card

What the accelerator is and what is free on it right now.

### `GET /v1/accelerator`

What is on the card right now and which holders are Crucible's own processes. Reports only; it never evicts anything.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

## What fits

Crucible's own verdict about this host: which classes are enabled, which model each runs, and the arithmetic behind a refusal.

### `GET /v1/capability`

What this server can hold, per capability class, and why not; `enabled: false` is an answer, not an error. A row's `goal` is the size its automatic pick aims at and never exceeds (`params_b`, and the ruling it comes from), or null for a class that has none. A row's `with_images` is the model that serves a request of that class carrying images (decide's: the vision form of `selected` when it fits, else the largest model that reads images and fits at or below the goal; "" when none fits, and `with_images_reason` says what would), or null for a class that takes no images. A client-sized class may be sized with `?class=&context_tokens=&concurrency=`.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `GET /v1/capability/plan`

What an install (`?job_type=`) or a pull (`?subject=`) would give this card, decided live and writing nothing. An install's answer lists `models`: every model the package's classes weigh, once each, in pick order, with `usable` (it runs on this card), `recommended` (the one this server would use) and `lines` (why), so an install can offer them to download in the same press (the desktop app's Packages > Install sends one `module` task with the ones ticked).

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/capability/record`

Decide this card again and record it, as `crucible capability --write` does: the operator's "re-measure", never run by itself. A job type the card can no longer hold is turned off (`turned_off`); none is turned on, which is an install. Answers what was recorded and `low_vram_change`, the sentence when `[audio] low_vram` moved with it; read `GET /v1/capability` for the rows.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

## Settings

The one door apps configure Crucible through. Crucible is set-and-forget; everything an app wants changed is written here.

### `GET /v1/settings`

Every setting in config.toml this server reads, and what the running server is doing with them: where each class's work runs, the upstreams, the [server], [auth], [jobs], [queue], [hf], [tts.<engine>] and (on mlx-darwin) [video_desktop] keys, every job type's flag and verdict, the address it listens on now (`bound`) and the keys that wait for a restart (`restart_pending`). No secret is returned: `key_hint`, `token_hint` and `hf.token_hint` show the last four characters. `local_model_choices[<class>]` lists what a picker may offer; `choice_problems[<class>]` names any candidate left out of that list because the catalog has no row for it (a server defect, said rather than failing the whole document), and is `{}` when the two agree.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `PUT /v1/settings`

Apply a partial settings patch, whole or not at all. Live without a restart, except `host` and `port`: those are written and listed in `restart_pending` until the server starts again (`POST /v1/server/restart`). A `port` change is refused `port_fixed_by_windows_host` on a PC, whose Windows host reaches its engine on 7100. `hf_token` is write-only (null removes it); `video_desktop` sets `[video_desktop]` keys on mlx-darwin (null: the default) and refuses a value out of range by name. `auth` (`"token"` or `"none"`, `[auth] mode`) applies from the next request: on `none` no route asks for a token. Answers the full settings document after the write.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `PUT /v1/settings/audio/low-vram`

Set `[audio] low_vram` with `{"state": "on" \| "off" \| "auto"}`: `on` and `off` are the operator's and Crucible never changes them; `auto` lets Crucible turn it on exactly where this card cannot hold a splittable audio model whole. Decides the audio capability and `[jobs] enable_audio` again, as `crucible audio low-vram` does. Answers the full settings document after the write.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `PUT /v1/settings/jobs/{job_type}`

Turn a job type on or off with `{"enabled": true \| false}`, as `crucible jobs enable\|disable` does and with the same refusals: `job_type_undecided` (no capability record), `job_type_cannot_hold` (the card cannot hold it) and `env_not_built` (install it instead). Taken up by the next request; nothing restarts. Answers the full settings document after the write.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_type` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `PUT /v1/settings/llm/concurrency`

Set how many requests one chat model runs at once on this server, with `{"model": id, "width": n}`, or `{"model": id, "width": null}` for what its manifest states. Only lower than the manifest. Read when the model loads: a model on the card keeps its width (`llm_concurrency[].running`) until it is loaded again. Answers the full settings document after the write.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/settings/token/rotate`

Replace this server's bearer token with a new one, at once. Every app paired with the old token, and the page that asked, is refused from the next request: the answer is the only place the new `token` is said, with the `pairing` lines that carry it. The local pairing file is rewritten with it (`pairing_file_error` says when it could not be). Refused `auth_off` on a server with `[auth] mode = "none"`: no caller presents a token there, and the answer would hand the new one to whoever asked.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `PUT /v1/settings/tts/{engine}`

Change `[tts.<engine>]` with an object of its keys: `memory_bytes_estimate`, `estimate_basis`, `estimate_note`, `max_num_seqs`, `max_num_seqs_note`, `mem_fraction`, `mem_fraction_note`, `context_length`, `context_length_note`, `serving_env`, `serving_env_note` (null removes an optional one; an unset `serving_env` serves the engine from its own env, and `sgl020` moves Higgs to sglang-omni 0.2.0). Checked by the config's own rules: a number carries its note, and a refusal is `tts_lever_invalid` naming the rule. A voice reads them when it loads, so a voice on the card keeps its numbers until it loads again (`tts_engines[].resident`). Answers the full settings document.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `engine` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `POST /v1/settings/upstreams/{name}/test`

List what an upstream serves, using the body's `key` or `url` when given, else the stored record. Never cached.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `name` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Models

What is installed, what is resident, and what a pull would cost.

### `GET /v1/models`

Every model this build has a manifest for, and where it stands here.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

## Jobs

The work. Every job type is created, polled and cancelled through the same routes. The `image` job's params and its result are in docs/IMAGE.md; the `audio` job's (sound effects, music and songs) are in docs/AUDIO.md; the `segment` job's (subject cutouts and point-and-box selections, as masks) are in docs/SEGMENT.md; the `video` job's (clips with sound from words or a start picture) are in docs/VIDEO.md; the `score` job's (a recorded song transcribed into a YuE2-native ABC score) are in docs/SCORE.md. How to word a prompt for each model is in its guide: see "How to prompt each model" above, and the line under each job type.

### `POST /v1/jobs`

Admit one job, or refuse by name. A busy lane queues the job: it waits with status `queued` (up to an hour, or `queue.max_wait_s`) and its events say where it stands. With `"queue": false` a busy lane is refused `409 server_busy` instead. A missing environment or model is installed while the job is refused `409 installing`. `params.resume` set to a `resume_id` continues a journaled job; without it the job starts fresh. An item of the open queue session (named in the session header, or any submit from the client holding it) goes ahead of everything waiting, waits only behind the session's own jobs, and waits up to a day unless its `queue` says otherwise.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | string | yes | — |  |
| `model` | string or null | no | — |  |
| `params` | object | no | — |  |
| `inputs` | object of JobInput | no | — |  |
| `client_ref` | string or null | no | — | The client's own name for this work, echoed on the job record and never read by the server. |
| `hold` | boolean | no | `False` | Hold the job from creation, as `POST /v1/jobs/{id}/hold` would, so its artifacts outlive being fetched. |
| `queue` | QueueRequest or `False` | no | — | Left out, a busy lane queues the job: it waits (status `queued`) up to an hour, or up to a day as an item of the open queue session. `{"max_wait_s": N}` changes the wait; `false` refuses at once with `409 server_busy` instead of waiting. |

*Answers:* `202`, `409` ServerBusy, `422` HTTPValidationError

### `GET /v1/jobs/{job_id}`

One job's state: `status`, `progress`, `message`, its artifacts and, when it ended, its result or its error. Following `/events` is better than polling this.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `200` JobStatus, `404` ErrorEnvelope, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | string | yes | — |  |
| `type` | string | yes | — |  |
| `model` | string or null | yes | — |  |
| `status` | string | yes | — |  |
| `progress` | integer or number | yes | — |  |
| `message` | string or null | yes | — | What the job last said it is doing: its latest progress or warming message (a load's engine start, phase by phase). |
| `position` | integer or null | yes | — |  |
| `error` | JobFailure or null | yes | — |  |
| `artifacts` | array of string | yes | — |  |
| `created` | string | yes | — |  |
| `started` | string or null | yes | — |  |
| `finished` | string or null | yes | — |  |
| `client_ref` | string or null | yes | — |  |
| `interrupted_at` | string or null | yes | — |  |
| `held_by` | string or null | yes | — |  |
| `held_since` | string or null | yes | — |  |
| `chunks_done` | array of integer | yes | — |  |
| `chunks_total` | integer or null | yes | — |  |
| `chunk_at` | string or null | yes | — |  |
| `resume_id` | string or null | yes | — |  |
| `resumed` | boolean | yes | — |  |
| `sampling` | object or null | no | — |  |
| `removal` | JobRemoval or null | no | — |  |
| `request` | object or null | no | — | An audio job's request as it runs: its `params` with the seed it uses written in, the values the server settled, and a `reproduce` sentence. Kept from the moment it starts; dropped when it ends `done` (`audio` is the record then) and kept when it ends failed, cancelled or interrupted, until the job is reaped. Null for every other job type (docs/AUDIO.md). |

### `DELETE /v1/jobs/{job_id}`

Cancel a job; a job still waiting in the queue is removed (reason `client`) and answers `status: removed`.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/jobs/{job_id}/artifacts/{name}`

One artifact's bytes, by the name the `done` event lists, with its media type. Every artifact has a `<name>.provenance.json` beside it saying what made it.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |
| `name` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/jobs/{job_id}/events`

The job's events as SSE, from the first: `queued`, `started`, `warming`, `progress`, `note`, then one of `done` (with its artifacts and the job type's result fields), `failed` (with `error`), `cancelled` or `removed`, after which the stream ends. Send `Last-Event-ID` to resume after the last event you saw (docs/EVENTS.md).

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `POST /v1/jobs/{job_id}/hold`

Keep this job's artifacts for a later job's `{"artifact": {job_id, name}}` inputs until the hold is released or `retention_days` collects it. Idempotent.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/jobs/{job_id}/hold`

The chain is complete: release the hold and remove the job now.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `204`, `422` HTTPValidationError

## Queue

Jobs, calls and queue sessions that find the server busy wait here (waiting is the default; `"queue": false` refuses instead), in order: list them, remove one, keep one alive, or follow every change. How an app should use it is docs/QUEUE.md.

### `GET /v1/queue`

What waits for the lane, in the order it will be offered it: the open queue session's items first, then first come, first served. A queue session waiting to open is a row of kind `session`; the session open now, which holds the lane, is `open_session` (GET /v1/queue/sessions lists them all).

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200` QueueList

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `items` | array of QueueItem | yes | — |  |
| `depth` | integer | yes | — |  |
| `limits` | object | yes | — |  |
| `open_session` | SessionState or null | no | — | The queue session open now, which holds the lane (its items go first), as GET /v1/queue/sessions/{id} answers; null when none is open. It is not a row of `items` and not counted in `depth`. |

### `GET /v1/queue/events`

Every change to the queue, for a dashboard: a `snapshot` first, then `added`, `moved`, `started` and `removed` as they happen.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `DELETE /v1/queue/{job_id}`

Take a waiting job, call or queue session out of the queue (reason `operator`), or end the open queue session; a job that has started is cancelled with DELETE /v1/jobs/{id}.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `200` QueueRemoved, `404` ErrorEnvelope, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | string | yes | — |  |
| `status` | `'removed'` or `'closed'` | yes | — |  |
| `reason` | `'operator'` | yes | — |  |

### `POST /v1/queue/{job_id}/heartbeat`

Say the client that queued this job is still there. Only needed by a client that neither follows the job's events nor polls it.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | path | yes | string |  |

*Answers:* `200`, `404` ErrorEnvelope, `422` HTTPValidationError

## Resumable jobs

The resume journals: every job type that keeps one writes its finished work to disk as it lands, and a job sent `params.resume` continues it (docs/RESUMABLE-JOBS.md).

### `GET /v1/resumable`

Every resume journal this server keeps, newest first, with progress, inputs and expiry. Send a row's `resume_id` as `params.resume` to continue it.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `GET /v1/resumable/{resume_id}`

One journal, as `GET /v1/resumable` lists it.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `resume_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/resumable/{resume_id}`

Discard a journal now; refused `resume_in_use` while a job writes it.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `resume_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Tasks

Long host-side work — installs, pulls, env packs — that is not a job because no model runs.

### `GET /v1/tasks`

The last few tasks, newest first. In memory; a restart forgets them.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/tasks`

Admit one operator task (pull, install, module, engine, engine-restart, repair, measure or measure-climb), or refuse by name. A `measure-climb` task (`consent` true, optional `margin`) measures this machine: the installed models in order of what each is computed to need, from the largest the card's arithmetic says fits, up while each fits with `margin` to spare and down while each does not, one measuring run each at the model's served context (GET /v1/measurements shows the table, the inferred fits and the sentence to ask first); it is refused `400 consent_required` without `consent`, and a cancel keeps every result. With `download` true it also climbs models this machine does not have, pulling each into the model store when it reaches it; `only` (model ids) narrows the climb to those. One task at a time (`409 task_busy` names the one running). A `measure` task (`model`, optional `form` and `context`) loads the model through Crucible's own doors, serves one chat while it samples the card and the model's host memory twice a second, unloads it, and keeps what it took in the task's `result` and in this machine's `measurements.json`. With `kind` `tts`, `image` or `audio` it measures a voice, an image or an audio model instead: its load job and one representative job at two sizes (seconds of speech, megapixels, seconds of audio, a song's sections), with the memory each took, what one more unit of that size costs, and its speed (real-time factor, or seconds per image), kept in `measurements.json`. `asr` transcribes a shipped clip of 20 s, then a minute (real-time factor); `embed` and `rerank` load the model and send a batch of 16, then 64 passages through `/v1/embed` or `/v1/rerank` (items per second). Each such run records its engine build, and its row in `GET /v1/measurements` is `stale` once Crucible places another. A chat model's run is kept in (`GET /v1/models` rows carry it as `card.measured_memory`, with `stale` true and a `stale_reason` once Crucible places a newer engine build than the run was measured under; each run also records the weights it loaded, as `weights`; host memory is what the model must hold, and `cache_bytes` and `mapped_bytes` are the file pages it can give back and how much of its weights it keeps mapped from disk). Unless `speed` is false, the last load then measures writing speed alone and 4 at once (as many as the engine admits), prompt reading speed and a three-fact recall check; they are kept under the run's `speed` and laid over the card's `write_alone`, `write_at_4`, `read` and `recall`, each with its machine, date, engine build and weights. It is refused `409 machine_not_idle` while anything is resident or queued, and `409 measure_will_not_fit` when the card's own arithmetic says the load needs more than is free. A watchdog reads the engine's host memory and the machine's every 250 ms and ends the engine when it passes `cap_bytes` (default: what was free less a margin), when free memory falls under `free_floor` of the total (default 15 % on a Mac, 8 % elsewhere) or swap grows by 512 MB (a Mac also at critical pressure); the task then ends `done` with a `limit` result ("did not fit at context N: stopped by ...") kept as `card.measured_limit`, and nothing left resident. Nothing on the card stops a task: an install ends by adding the job types it turned on, never by replacing one a job is running on. A module judges each of its job types and subjects against this card first and skips what cannot run here (a `skipped` event, and rows in the task's `unmet`), then turns on the job type that serves each entry (`enable <type>` steps), so one module leaves the server ready to serve what it asked for. An install whose env is already built builds nothing and takes the same `enable <type>` steps, so it is the request a `job_type_disabled` refusal names whether or not the env is on disk.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | string | yes | — |  |
| `kind` | string or null | no | — |  |
| `id` | string or null | no | — |  |
| `job_type` | string or null | no | — |  |
| `narrator_engine` | string or null | no | — |  |
| `module` | object or null | no | — |  |
| `target` | string or null | no | — |  |
| `scope` | object or null | no | — |  |
| `model` | string or null | no | — |  |
| `form` | string or null | no | — |  |
| `context` | integer or null | no | — |  |
| `cap_bytes` | integer or null | no | — |  |
| `free_floor` | number or null | no | — |  |
| `hard_cap_bytes` | integer or null | no | — |  |
| `single` | boolean or null | no | — |  |
| `confirm` | boolean or null | no | — |  |
| `speed` | boolean or null | no | — |  |
| `consent` | boolean or null | no | — |  |
| `download` | boolean or null | no | — |  |
| `only` | array of string or null | no | — |  |
| `margin` | number or null | no | — |  |

*Answers:* `202`, `409` ErrorEnvelope, `422` HTTPValidationError

### `GET /v1/tasks/{task_id}`

One task's state: type, status, progress, and its error when it failed.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `task_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/tasks/{task_id}`

Cancel a task. Answers `cancelling`; the stream's `cancelled` event says when it has stopped.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `task_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/tasks/{task_id}/events`

The task's events as SSE, ending with `done`, `failed` or `cancelled`; the same shape and resume rules as a job's.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `task_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Activity

What the server is doing right now, in one read.

### `GET /v1/activity`

What this server is doing and how far along, in one read with no job id. A display and a preflight, never admission; `?accelerator_probe=true` adds a live card probe.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `accelerator_probe` | query | no | boolean |  |

*Answers:* `200` Activity, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `server` | ActivityServer | yes | — | Who answered `GET /v1/activity`. |
| `resident` | ActivityResident or null | yes | — |  |
| `stopping` | object or null | yes | — |  |
| `warming` | string or null | yes | — |  |
| `claim` | object or null | yes | — |  |
| `streaming` | object or null | yes | — |  |
| `chat` | ActivityChat | yes | — | Chat completions in flight and the engine's admission limit. |
| `settings` | ActivitySettings | yes | — | Recent writes through `PUT /v1/settings`. |
| `catalog` | ActivityCatalog | yes | — | Recent removals through `DELETE /v1/catalog/{kind}/{id}`. |
| `session` | SessionState or null | yes | — |  |
| `slots` | ActivitySlots | yes | — | Every lane this server admits work through. |
| `budget` | object or null | no | — |  |
| `updating` | object or null | no | — |  |
| `gpu_marks` | array of object or null | no | — |  |
| `running` | array of ActivityJob | yes | — |  |
| `queued` | array of ActivityJob | yes | — |  |
| `accelerator` | object or null | no | — |  |
| `orphans` | array of object or null | no | — |  |

## Events

Every change on the server as one SSE stream, so an app follows it instead of polling /v1/activity, /v1/tasks and /v1/health. The event names and payloads, resuming, and what a slow reader is told are in docs/EVENTS.md.

### `GET /v1/events`

Every change on this server as one SSE stream, so an app need not poll: a `snapshot` first, then one event per change (jobs, the queue, queue sessions, the card, chats in flight, tasks, settings, the server stopping). Reconnect with Last-Event-ID to resume; the event names and payloads are in docs/EVENTS.md.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `topics` | query | no | string or null | Comma-separated topics to receive (job, queue, session, card, chat, task, settings, server). Leave it out for all; `server` is always sent. |

*Answers:* `200`, `422` HTTPValidationError

## Health

Is this process alive. Cheaper than /v1/activity and says less.

### `GET /v1/health`

Is this process alive, in one cheap read: `status` (`ok`, `busy` running a job, `warming` loading a model), the queue depth and what is resident.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

## Playground

The pages the operator page's playground draws: one per image, video and audio model, with the params its form shows and whether this server can run it now.

### `GET /v1/playground`

One page per image, video and audio model this build declares: the params its form shows, with defaults and limits from its manifest, and its `standing`: `ready`; `download`, which its first job fetches by itself (409 `installing` names the task; `download_bytes` when the size is known); or `unavailable`, with `reason` saying why. `registered` marks the model this server registered for the verb (its capability pick), listed first in its family. An image page's `facts` give the model's native size, the side below which it degrades, its default steps and guidance, and what it does with `negative_prompt` (docs/IMAGE.md); null on other pages.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `GET /v1/playground/presets/{model}`

The presets saved for `model` on this server, by name: each a form's params (no seed) and when it was saved.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `model` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `PUT /v1/playground/presets/{model}/{name}`

Save (or replace) the preset `name` for `model`: `{"params": {...}}` with the form's own fields - text, numbers and true/false; a seed is refused by name.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `model` | path | yes | string |  |
| `name` | path | yes | string |  |

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `params` | object | yes | — |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/playground/presets/{model}/{name}`

Remove the preset `name` of `model`; 404 when there is none.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `model` | path | yes | string |  |
| `name` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Catalog

Everything this build can serve, of every kind, and what is on disk. Removing a subject here is how weights are reclaimed.

### `GET /v1/catalog`

Every subject this backend can hold, installed or not.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `DELETE /v1/catalog/{kind}/{subject_id}`

Delete an installed subject's files. Refused while the subject is resident or named by a running task. A model removed stays removed on this machine (`[catalog] removed_models`) until an explicit pull.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `kind` | path | yes | string |  |
| `subject_id` | path | yes | string |  |

*Answers:* `204`, `422` HTTPValidationError

## Voices

The narration voices this build ships, and what each one costs.

### `GET /v1/voices`

Every voice this build has a manifest for, and where it stands here.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200` array of VoiceInfo

**Answer `200`** (`application/json`), an array; each item:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `display` | string | yes | — |  |
| `kind` | string or null | yes | — |  |
| `language` | string or null | yes | — |  |
| `narrator_engine` | string or null | yes | — |  |
| `backend_supported` | boolean | yes | — |  |
| `installed` | boolean | yes | — |  |
| `resident` | boolean | yes | — |  |
| `orphan` | boolean or null | yes | — |  |
| `loadable` | boolean | yes | — |  |
| `reason` | string or null | yes | — |  |
| `revision` | string or null | yes | — |  |
| `fingerprint` | string or null | yes | — |  |
| `source` | string or null | yes | — |  |
| `identity_basis` | string or null | yes | — |  |
| `memory_bytes_estimate` | integer or number or null | yes | — |  |
| `estimate_basis` | string or null | yes | — |  |
| `serving` | object or null | yes | — | The server narrator starts for this voice (`[voice.serving]`, Higgs v3 only): `max_num_seqs`, `mem_fraction`, `context_length` with their notes, and `stall_guard`, the EFFECTIVE runaway-silence guard: `{enabled, frames, rate, max, window, env, basis, note}`, where `env` is the exact `HIGGS_STALL_GUARD` value narrator is started with (`off` when disabled) and `basis` is `default` or `manifest`. |
| `max_chars` | integer or null | yes | — |  |
| `max_chars_basis` | string or null | yes | — |  |
| `pace_basis` | string or null | yes | — |  |
| `inherited_from` | string or null | yes | — |  |
| `manifest` | string or null | yes | — |  |
| `sample_rate` | integer or null | yes | — |  |
| `takes` | integer | yes | — |  |
| `needs_reference` | boolean | yes | — |  |
| `pace` | object or null | yes | — |  |
| `ref` | string or null | no | — | The tag this voice follows on its repo (`crucible`); null for an exact-sha pin. |
| `latest_revision` | string or null | no | — | The commit the tag named at the last explicit check (`POST /v1/voices/updates`, `crucible voices check-updates`, or a pull); never looked up by this GET. |
| `update_available` | boolean | no | `False` | A pull would move this voice from `revision` to `latest_revision`. |
| `update_checked_at` | string or null | no | — | When the tag was last looked up. |
| `update_error` | string or null | no | — | Why the last look-up failed; the voice stays on the revision it has. |
| `sampling` | object of integer or number or null | no | — | `{temperature, top_p, top_k}` this backend's arm renders take 0 with: the sampling Crucible writes into narrator's voice document. |
| `edge_fade_ms` | object of integer or number or null | no | — | `{in, out}`: raised-cosine fades, in milliseconds, at each chunk edge on this arm. |
| `edges` | object or null | no | — | How this voice's chunks join, what an assembler reads: `pads` (true: the engine bakes the silence into each chunk and the assembler concatenates; false: it emits bare speech, and the assembler fades each edge and inserts the gaps), and `fade_in_ms`, `fade_out_ms`: the engine's numbers, or the `edge_fade_ms` the voice states instead. Null where this backend has no arm of the voice. |
| `chunk_gap` | object or null | no | — | The silence to add after each chunk: `inject_s` (net of the model's own tail), `target_join_s`, `model_self_tail_s`, optional `reader_sentence_gap_s` and `model_internal_gap_s`, and `rule`, `method`, `source`, `measured_on`. Null: not measured (keep the app's default join), never a zero gap. |
| `reference_seconds_cap` | integer or number or null | no | — | The most reference-clip audio this arm takes, in seconds. Null: the manifest states none and the engine's own cap applies (30 s on Higgs v3 and Drama 3). |
| `allowed_controls` | array of string or null | no | — | The inline control tokens (`<\|group:name\|>`) this arm allows; `[]` allows none. Null: the manifest states none and the engine's own list applies. |
| `history_modes` | array of string | no | — | The render histories a tts job may ask this voice for (`params.history`): `none` renders every chunk alone; `previous` generates each chunk with its chapter's previous accepted take (text and audio); `anchor+previous` adds the chapter's first; `anchor` generates every chunk with the voice's real recordings as its only earlier takes; `anchor+recent` with those recordings and then the most recent `history_chunks` accepted takes of its run. Drama 3 voices take all five; a job that states none renders with `[tts.drama3] history`, default none. |
| `anchor` | object or null | no | — | The voice's first (most preferred) stored anchor clip (`crucible voices set-anchor`): `seconds`, `sha256`, `transcript_preview`. Null: none stored. |
| `anchors` | array of object | no | — | Every stored anchor clip, most preferred first (CRU-88; `set-anchor --add` appends one), each `{seconds, sha256, transcript_preview}`. `history: anchor` and `anchor+recent` feed the first `anchors` of them (default 3). |
| `anchor_layout` | string or null | no | — | Where a Drama 3 voice's anchors go in the prompt (`[voice] anchor_layout`, `crucible voices anchor-layout`): `history` (the default) as earlier user/assistant turns ahead of the recent takes; `references` as numbered references in the system block, the layout a voice finetuned that way trained on. Null: not a Drama 3 voice. |
| `target_chars` | integer or null | no | — | The chunk length this voice packs toward, in characters (`[voice.pace] target_chars`); null states none. |
| `adapter` | string or null | no | — | The Drama 3 LoRA adapter this voice runs, as its sha256's first 12 hex digits (the `lora-` part of `fingerprint`); null for a voice with none. The same voice on two machines has the same id and adapter. |
| `base_revision` | string or null | no | — | The weights this voice runs over: the base's revision under an adapter (it differs per machine by design: the PC's GPTQ int4, the Mac's pin), else the voice's own `revision`. |

### `POST /v1/voices/updates`

Look up, on the Hub, the tag every voice here follows, and say which ones a pull would move. The only request that resolves a tag; GET /v1/voices never does.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `PUT /v1/voices/{voice_id}`

Pin a voice to a repo revision (`{"pin": ...}`) or write a local manifest override (`{"voice": ...}`), and return its `/v1/voices` row. A missing revision is resolved to the repo's head.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `voice_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/voices/{voice_id}`

Remove this machine's pin or override for a voice; a shipped voice reverts to its packaged manifest. Never deletes weights; an unknown id answers 204.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `voice_id` | path | yes | string |  |

*Answers:* `204`, `422` HTTPValidationError

### `PUT /v1/voices/{voice_id}/anchor`

Store (or replace) the voice's anchor clip, what `history: anchor` feeds every chunk when the job sends no anchor seed of its own: `{"text": "<exact transcript>", "wav_base64": "<a WAV file>"}`, as `crucible voices set-anchor` does. Returns the voice's `/v1/voices` row. A caller keeping several servers identical sets the same clip on each (Owen, 2026-12-13: "anchor clips will never differ between machines"). `"add": true` (CRU-88) keeps the clip after the voice's other anchors instead of replacing them, as `set-anchor --add` does.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `voice_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/voices/{voice_id}/anchor`

Drop the voice's stored anchor clip; a voice without one answers 204 too.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `voice_id` | path | yes | string |  |

*Answers:* `204`, `422` HTTPValidationError

### `GET /v1/voices/{voice_id}/manifest`

One voice's settings as a whole local manifest document, ready to edit and send back with `PUT`. `not_carried` names what the local schema cannot hold.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `voice_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Streaming narration

A long-lived session that takes text and gives audio back over SSE, instead of one render per request.

### `POST /v1/tts/stream`

Open the one streaming session this server will hold at a time, inside a queue session: the client's own (the session header, or the open one it holds), else one opened for the stream, which waits in the line like any session and closes with the stream. Answers once that session is open and the voice is resident (loaded in the session when it is not). Sent with the queue-ticket header set to `1`, an open whose session has to wait answers `202 {queue_session_id, status, position}` at once instead: follow `GET /v1/queue/sessions/{id}/events` and, after `opened`, open again with the session header naming it, which claims that session for the stream (it closes with it). Unclaimed 60 s after opening, it closes. docs/QUEUE.md has the wire. A Drama 3 voice takes `history` (`none` or `anchor`) and `anchors`; left out, one anchor and history `anchor` when the voice stores one, else `none` (CRU-90: speed first). The answer's `render_options` gives each value, its source (`request` or `default`), and the anchors the voice has (`available`) and every row is fed (`used`).

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Higgs TTS v3: how to feed it text](/v1/prompting/higgs-v3.md); [Drama 3: how to feed it text, and rendering it vs Higgs (app guide)](/v1/prompting/drama3.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `voice` | string | yes | — |  |
| `language` | string | yes | — |  |
| `idle_s` | integer | no | `900` | When the client holds no queue session, the stream opens one for itself with this idle_s: no row being said, no op and no touch for this long closes the session and the stream with it. Ignored inside the client's own session. |
| `queue` | QueueRequest or `False` | no | — | Left out, the stream's queue session waits in the line to open, up to an hour; `{"max_wait_s": N}` changes the wait. `false`: refuse (`session_open`, `server_busy`) rather than wait when the server is not free now. |
| `history` | `'none'` or `'previous'` or `'anchor+previous'` or `'anchor'` or `'anchor+recent'` or null | no | — | Drama 3 (CRU-90): `anchor` generates every row with the voice's first `anchors` stored anchor recordings as its only earlier takes; `none` renders each row alone. Left out: `anchor` when the voice stores an anchor, else `none`. A stream keeps no accepted takes, so `previous`, `anchor+previous` and `anchor+recent` are refused `history_with_stream`; history `anchor` on a voice with no stored anchor is refused `anchor_missing`. The book render's `[tts.drama3]` settings don't apply to a stream. Another engine's voice takes only `none` (`option_unsupported`). |
| `anchors` | integer or `'all'` or null | no | — | Drama 3 with history `anchor` (CRU-90): how many of the voice's stored anchors every row is fed, in manifest order (first = most preferred), 0 or more, or `all`; more than the voice has uses what it has. Left out: 1 (speed first). `anchor` needs 1 or more. Another engine's voice refuses it (`option_unsupported`). The open answer's `render_options` says what was used. |

*Answers:* `201`, `422` HTTPValidationError

### `POST /v1/tts/stream/{session_id}`

One op: `say`, `cancel`, `cancel_all` or `close`. `say` answers with the row id; the audio arrives on the stream. Every op is activity of the queue session the stream runs in.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `op` | string | yes | — |  |
| `id` | string or null | no | — |  |
| `text` | string or null | no | — |  |
| `take` | integer or null | no | — |  |

*Answers:* `202`, `422` HTTPValidationError

### `DELETE /v1/tts/stream/{session_id}`

The same as `{"op": "close"}`, for a client that only has verbs. A queue session opened for the stream closes with it; one the client opened itself stays open.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/tts/stream/{session_id}/events`

The session's SSE stream, audio included. Reattach with `Last-Event-ID` within the grace window to replay what was missed.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Uploads

Bytes too big for a request body. An upload answers with a `blob_id` a job input then names.

### `POST /v1/uploads`

Store one file (multipart field `file`) for a later job. Answers a `blob_id`, its `bytes` and `sha256`; a job input then names it as `{"blob_id": ...}`. The way to send anything too big for a JSON body.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`multipart/form-data`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `file` | string | yes | — |  |

*Answers:* `201`, `422` HTTPValidationError

## Queue sessions

One client holding the server for a run of requests it cannot know in advance: it waits in the line, opens, runs its items back to back with nothing from anyone else in between, and closes. Not a TTS stream session. docs/QUEUE.md says how an app uses one.

### `GET /v1/queue/sessions`

Every queue session open or queued: the open one first (it holds the lane, and its `idle_deadline` says when it would close idle), then the queued ones in line order, each queued one's `waiting_for` naming what holds it back. For finding a session whose client died: its owner closes it with DELETE /v1/queue/sessions/{id}, an operator with DELETE /v1/queue/{id}. Reading the list touches nothing.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200` SessionList

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `sessions` | array of SessionState | yes | — |  |

### `POST /v1/queue/sessions`

Ask for the server for a run of requests you cannot know in advance. It waits in the line like any queued item and answers at once with a ticket; follow `GET /v1/queue/sessions/{id}/events` for `opened`. While it is open, nothing from any other client runs. `max_params_b` in place of `model` opens with the model this server registered for `verb` (default: the `act` when it names a sized verb, else `generate`), capped at that size; the ticket's `model` names the one chosen. `model` may name a TTS voice (GET /v1/voices): it is loaded for the session by a load-voice job when it is not resident, and stays loaded between the session's `tts` jobs; `verb`, `max_params_b` and `context_tokens` are refused beside a voice (`not_a_text_model`). `act` is your own label for the run.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `act` | string | yes | — | Your label for the run, shown on the bench: one lowercase word (letters, digits, hyphens; at most 32). Anything else is `invalid_act`. |
| `verb` | string or null | no | — | Which verb's model the session opens with when it names no `model`, as a chat's `verb` is: this server's registered model for the verb, capped by `max_params_b`. Beside a `model`, that model is held to the verb's rules. Absent: the `act` when it names a sized verb (as before 2.0.32), else `generate` when `max_params_b` is sent, else no particular model. |
| `model` | string or null | no | — | A model, or a TTS voice (GET /v1/voices), to have resident when the session opens; it is loaded for the session (a load-model or load-voice job attributed to it) when it is not. A voice takes no `verb`, `max_params_b` or `context_tokens` (`not_a_text_model`). |
| `max_params_b` | number or null | no | — | In place of `model`: open with the model this server registered for `verb`, capped at this many billions of parameters (docs/VERB-SIZING.md rule 8). This server's own pick for the verb is kept when it is at or below the ceiling, and a pick above it is replaced by the biggest that fits this card at or below it; the ticket's `model` names the one chosen. Refused for an `act` with no size goal (`verb_not_sized`), beside a `model` (`model_with_ceiling`), and when nothing fits (`nothing_fits_ceiling`). |
| `context_tokens` | integer or null | no | — | The context, in tokens, the session's work measured: what its largest request needs, prompt and answer together. A model loaded for the session starts at this (at least 2048), not at its default, so a smaller context leaves the card room for more requests in flight; a resident model started at this or more is kept, and one started at less is loaded again. The session's `context` says what it got. A card that cannot give this much ends the session `insufficient_kv_cache`, naming it; above this host's ceiling, `context_over_limit`. Needs a `model`, `verb` or `max_params_b` (`context_without_model`). |
| `idle_s` | integer | no | `300` | Close the session after this long with nothing in flight, no item and no touch. A running job or an answer in flight always counts as activity. |
| `max_wait_s` | integer | no | `3600` | How long it may wait in the line to open before it is removed `expired`. |

*Answers:* `202` SessionTicket, `422` HTTPValidationError

**Answer `202`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | string | yes | — |  |
| `status` | `'queued'` or `'open'` or `'closed'` | yes | — |  |
| `position` | integer or null | yes | — |  |
| `model` | string or null | yes | — | The model the session opens with resident: the one it named, or the one its `max_params_b` chose; null when it named neither (it opens on whatever is resident). |
| `context` | integer or null | yes | — | The context, in tokens, its model was started at, when the session opened at once on a text model (status `open`); null while queued, where the `opened` event carries it, and for a session with no text model. |

### `GET /v1/queue/sessions/{session_id}`

Where the session stands: queued (and where), open (what it has run and has in flight, when it would go idle), or closed and why.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

*Answers:* `200` SessionState, `404` ErrorEnvelope, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | string | yes | — |  |
| `status` | `'queued'` or `'open'` or `'closed'` | yes | — |  |
| `act` | string | yes | — |  |
| `client` | string or null | yes | — |  |
| `model` | string or null | yes | — |  |
| `context` | integer or null | yes | — | The context, in tokens, its model was started at: set when it opens on a text model, and what a client sizes its work to. A session that stated `context_tokens` gets that figure (never under 2048), or a resident model already started longer; one that stated none gets the model's default or, when the card cannot hold that, the most it affords (never under 2048). Null while queued and for a session with no text model. |
| `position` | integer or null | yes | — |  |
| `idle_s` | integer | yes | — |  |
| `max_wait_s` | integer | yes | — |  |
| `created` | string | yes | — |  |
| `opened_at` | string or null | yes | — |  |
| `last_activity` | string or null | no | — | When it was last heard from: an item arrived or ran, something of its was in flight, or its client touched it; a queued one's, when its client last followed, read or touched it in the line. |
| `idle_deadline` | string or null | yes | — |  |
| `first_work_deadline` | string or null | yes | — | When an open session that has sent no work and no touch yet closes `unused` (90 s after it opened, whatever its idle_s); null once it has sent any or been touched, and while it is queued or closed. |
| `max_hold_deadline` | string or null | yes | — |  |
| `items_run` | integer | yes | — |  |
| `in_flight` | array of object | yes | — |  |
| `stream_session` | object or null | yes | — |  |
| `load_job` | string or null | yes | — |  |
| `closed_at` | string or null | yes | — |  |
| `reason` | string or null | yes | — |  |
| `message` | string or null | yes | — |  |
| `error` | object or null | yes | — |  |
| `waiting_for` | QueueWaitingFor or null | no | — | A queued session's: what holds it back beyond its turn (a held card, or `session_open`: the open session holding the lane). Absent once open. |

### `DELETE /v1/queue/sessions/{session_id}`

End your session (reason `client`): an open one closes and the card is settled before this answers; a queued one leaves the line. A session already closed answers as it is.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

*Answers:* `200` SessionState, `404` ErrorEnvelope, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | string | yes | — |  |
| `status` | `'queued'` or `'open'` or `'closed'` | yes | — |  |
| `act` | string | yes | — |  |
| `client` | string or null | yes | — |  |
| `model` | string or null | yes | — |  |
| `context` | integer or null | yes | — | The context, in tokens, its model was started at: set when it opens on a text model, and what a client sizes its work to. A session that stated `context_tokens` gets that figure (never under 2048), or a resident model already started longer; one that stated none gets the model's default or, when the card cannot hold that, the most it affords (never under 2048). Null while queued and for a session with no text model. |
| `position` | integer or null | yes | — |  |
| `idle_s` | integer | yes | — |  |
| `max_wait_s` | integer | yes | — |  |
| `created` | string | yes | — |  |
| `opened_at` | string or null | yes | — |  |
| `last_activity` | string or null | no | — | When it was last heard from: an item arrived or ran, something of its was in flight, or its client touched it; a queued one's, when its client last followed, read or touched it in the line. |
| `idle_deadline` | string or null | yes | — |  |
| `first_work_deadline` | string or null | yes | — | When an open session that has sent no work and no touch yet closes `unused` (90 s after it opened, whatever its idle_s); null once it has sent any or been touched, and while it is queued or closed. |
| `max_hold_deadline` | string or null | yes | — |  |
| `items_run` | integer | yes | — |  |
| `in_flight` | array of object | yes | — |  |
| `stream_session` | object or null | yes | — |  |
| `load_job` | string or null | yes | — |  |
| `closed_at` | string or null | yes | — |  |
| `reason` | string or null | yes | — |  |
| `message` | string or null | yes | — |  |
| `error` | object or null | yes | — |  |
| `waiting_for` | QueueWaitingFor or null | no | — | A queued session's: what holds it back beyond its turn (a held card, or `session_open`: the open session holding the lane). Absent once open. |

### `GET /v1/queue/sessions/{session_id}/events`

The session's own stream: `queued {position, of}` and `moved`, then `opened`, then `closed {reason}`; `removed {reason}` in place of `closed` when it never opened.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

*Answers:* `200`, `404` ErrorEnvelope, `422` HTTPValidationError

### `POST /v1/queue/sessions/{session_id}/touch`

"Still here", for a long gap on the client's side with nothing in flight. Cheap: a timestamp in memory.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | path | yes | string |  |

*Answers:* `200`, `404` ErrorEnvelope, `422` HTTPValidationError

## OpenAI-compatible

A chat surface shaped like OpenAI's, for clients that already speak it.

### `POST /openai/v1/chat/completions`

An OpenAI chat completion, proxied to the resident engine or, for a `<upstream>/<id>` model, forwarded to that upstream. A chat whose model is not resident, or whose engine has every slot taken, waits in the server's line (up to an hour, or `queue.max_wait_s`) and its model is loaded for it; with `"queue": false` it is refused at once instead. An upstream chat never waits. An `anthropic/<id>` chat is translated to the Messages API member by member, and a member with no faithful form there, or one the named model does not take, is refused by name before anything is sent (`upstream_field_unsupported`, `upstream_param_unsupported`; docs/API-CLI.md, "The anthropic upstream"). A `"prefill": "<text>"` member starts the answer with that text and the model writes on from it; the reply's content is what it wrote after the prefill (vLLM and llama-server; thinking stated off; no response_format or other grammar; refused by name otherwise: docs/internals/engines-and-capability.md, "Prefill"). A `response_format` or other grammar is enforced by the engine or refused `structured_output_not_served` before anything is sent: vLLM, llama-server and mlx-lm enforce a JSON schema, mlx-vlm enforces none ("Structured output"). A `"json_whitespace": "compact"` member, beside a JSON schema or json_object, keeps the answer's JSON free of whitespace between tokens (inside strings only); `"flexible"` is the default. vLLM, mlx-lm and llama-server on cuda-linux keep it (there the schema is sent as an llguidance grammar, and a JSON constraint needs thinking stated off: `structured_output_with_thinking`); llama-server on llama-windows and mlx-vlm are refused `json_whitespace_not_served`, and without a JSON constraint it is `json_whitespace_without_json`. A `"form": "<name>"` member names which form of a model that comes in more than one serves the chat (GET /v1/models, the row's `forms`); without it the resident form answers, and a load made for the chat loads the form this card takes. Another form on the card is a reload; an unknown name is refused `unknown_form` (docs/FITS-AND-THE-CARD.md section 8). It is never forwarded. A chat may leave `model` out and be served by a verb's model instead: `verb` (default `generate`) and `max_params_b`, a ceiling on this server's own pick for the verb that never raises it (docs/VERB-SIZING.md rule 8); the reply's `model` names the model chosen. The same choice opens a queue session (`max_params_b` beside `act`) and loads a model (`load-model`'s `params.verb`, `params.max_params_b`). `tools` and `tool_choice` are OpenAI's: the reply's message carries the model's calls as `tool_calls` (finish_reason `tool_calls`), never as `<tool_call>` text, and the app runs them and sends each result back as a `{"role": "tool", "tool_call_id", "content"}` message beside the assistant message that made the call. Crucible stores no tools and keeps no state between rounds. A local model is started to write and read the format its manifest declares (Qwen 3.5 and 3.8: the Qwen3-Coder XML form); a model with none is refused `tools_unsupported`, and tools beside a `response_format` are refused `tools_with_response_format` ("Tool calling"). An `anthropic/<id>` or `ollama/<id>` chat is translated both ways. Thinking travels as `chat_template_kwargs.enable_thinking`; a top-level `thinking` member is read by no engine and is refused `thinking_field_unknown` before anything loads. A thinking model's thinking comes back as the message's `reasoning` (`delta.reasoning` streamed), apart from `content` (a local model whose manifest declares `[reasoning]`; mlx-lm; Claude's summary). An `anthropic/<id>` reply that thought also carries `content_blocks`, the turn's Messages API content in order as Claude wrote it (thinking, text, tool_use), which an assistant message sends back unchanged to keep its thinking across a tool loop: checked against the message's content and tool_calls (`content_blocks_mismatch`) and sent verbatim; they are taken off a chat to any other model. llama-server's `reasoning_content` is renamed `reasoning` both ways, so every backend speaks one field.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen 3.5 (0.8B, 2B, 4B, 4B 8-bit, 9B, 9B with vision): how to prompt it](/v1/prompting/qwen3.5.md); [Qwen 3.8 27B (4-bit, 4-bit with vision, 8-bit): how to prompt it](/v1/prompting/qwen3.8-27b.md); [dots.mocr: how to use it](/v1/prompting/dots-mocr.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string or null | no | — | A Crucible model id, or `<upstream>/<id>` for a routed upstream. Left out (or null), the chat is served by the model this server registered for `verb`, capped by `max_params_b`, and the reply's `model` names the one chosen. |
| `messages` | array of object | yes | — | OpenAI's messages, forwarded as sent. |
| `verb` | string or null | no | — | Crucible's: which verb's model serves a chat that names no model: `generate` (the default, and the one chat verb: open-ended chat). Beside a `model`, that model is held to the verb's rules (it must be in the verb's lineup here, `model_not_for_verb`, and fit the card unless it is the verb's Settings choice, `model_does_not_fit`). Another verb is refused `verb_not_for_chat`, an unknown name `unknown_verb`; `clean`, `translate`, `simplify` and `analysis` were retired to the apps on 2026-10-25 and are refused `unknown_verb` saying so. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling, in billions of parameters, on the verb's model: this server's own pick (its Settings choice, else the biggest that fits up to the verb's goal) is kept when it is at or below the ceiling, and a pick above it is replaced by the biggest model that fits this card at or below the ceiling, the most parameters first, then the highest precision. Never raises the pick. Nothing at or below it: `nothing_fits_ceiling`; beside a `model`: `model_with_ceiling`. |
| `stream` | boolean | no | `False` | OpenAI's: answer as server-sent events. |
| `tools` | array of object or null | no | — | OpenAI's: the functions the model may call, `{"type": "function", "function": {name, description, parameters}}`. The app defines and runs them; Crucible keeps none. A local model writes them in the format its manifest declares (`[tools]`) and the reply carries its calls as `tool_calls`; a model with no format is refused `tools_unsupported`, and `tools` beside a `response_format` is refused `tools_with_response_format` (docs/internals/engines-and-capability.md, "Tool calling"). |
| `tool_choice` | string or object or null | no | — | OpenAI's: `auto` (the default with tools), `none`, `required`, or `{"type": "function", "function": {"name": ...}}`. |
| `response_format` | object or null | no | — | OpenAI's: a `json_schema` or `json_object` constraint, enforced by the engine or refused `structured_output_not_served` before anything is sent. |
| `reasoning_effort` | string or null | no | — | OpenAI's: how much the model reasons. For an `anthropic/<id>` chat it is sent as the Messages API's `output_config.effort`, one of `low`, `medium`, `high`, `xhigh`, `max`, and a level the model does not take is refused `upstream_param_unsupported` (docs/API-CLI.md, "The anthropic upstream"). An `openai/<id>` chat forwards it as sent; a local engine is sent it as any other member. |
| `json_whitespace` | string or null | no | — | Crucible's: `compact` or `flexible` (the default), beside a JSON `response_format`. |
| `prefill` | string or null | no | — | Crucible's: the start of the answer; the reply's content is what the model wrote after it. |
| `form` | string or null | no | — | Crucible's: which form of the named `model` serves the chat. Without a `model` it is refused `form_without_model`. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, a chat whose model is not resident or whose engine is full waits in the server's line (up to an hour); `{"max_wait_s": N}` changes the wait; `false` refuses at once. |

*Answers:* `200`

### `POST /openai/v1/embeddings`

OpenAI's embeddings: `{object: "list", data: [{embedding, index}], model, usage}`, unit-length vectors, with what wrote them under `crucible` (its `model.fingerprint` is what to store beside them; docs/internals/api.md "Embed"). `input_type` defaults to `document`; a search query is sent with `"input_type": "query"`, which OpenAI's API does not have.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen3 Embedding 8B: how to use it](/v1/prompting/qwen3-embedding-8b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `input` | string or array of string | yes | — | One text or a list of texts. Token arrays are refused (`400 invalid_request`): the model's format is written around text, by Crucible. |
| `model` | string or null | no | — | A Crucible model id; absent, the model this server registered for embed. An OpenAI model name (`text-embedding-3-small`) is refused `model_not_for_verb`. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | no | `'float'` | `float` or `base64` (float32 little-endian), as OpenAI's; `base64_float16` is Crucible's. |
| `dimensions` | integer or null | no | — | As on `POST /v1/embed`. |
| `user` | string or null | no | — | OpenAI's end-user tag. Read and not used. |
| `input_type` | `'query'` or `'document'` | no | `'document'` | Crucible's: `query` writes the model's instruction prefix. Absent: `document`, the text as it is, which is what an OpenAI client means. |
| `instruction` | string or null | no | — | Crucible's: as on `POST /v1/embed`. |
| `fingerprint` | string or null | no | — | Crucible's: as on `POST /v1/embed`. |
| `form` | string or null | no | — | Crucible's: which form of `model`, for a model whose block states several. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling in billions of parameters, when no model is named. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, the request waits in the server's line; `false` refuses at once. |

*Answers:* `200`, `422` HTTPValidationError

### `GET /openai/v1/models`

The resident model in OpenAI's list shape, then every model each configured upstream serves, as `<upstream>/<id>` (the id a chat sends to reach it). An upstream row carries `upstream`, `routed_for` (the classes a route sends there), `listed` (the vendor's own list names it; false only for a model a route names that the vendor did not list) and `facts`: the `tool_choice` values Crucible sends on, and for an `anthropic/<id>` model its rule row (`reasoning_efforts`, `sampling`, `structured_output`), or null where Crucible has no rule and forwards the chat as sent. `upstreams` says, per configured upstream, when its list was read (`listed_at`), whether that list is `stale`, and the `error` that kept it from being read again: each vendor's list is kept for 10 minutes, a vendor that does not answer is served its last list, and a key or URL change reads it again at once.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /openai/v1/rerank`

Cohere's and Jina's rerank: `{results: [{index, relevance_score, document?}], model, usage}`, most relevant first, `top_n` of them, with what judged them and every score in document order under `crucible`.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen3 Reranker 8B: how to use it](/v1/prompting/qwen3-reranker-8b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `query` | string | yes | — | What the documents are judged against. |
| `documents` | array of string or TextDocument | yes | — | Strings, or `{"text": ...}` objects (Cohere's and Jina's). |
| `model` | string or null | no | — | A Crucible model id: a reranker or any decide model; absent, the model this server registered for rerank. |
| `top_n` | integer or null | no | — | How many results, most relevant first. Absent: every document. |
| `return_documents` | boolean | no | `False` | Each result carries its document's text under `document.text`. |
| `instruction` | string or null | no | — | Crucible's: as on `POST /v1/rerank`. |
| `form` | string or null | no | — | Crucible's: which form of `model`, for a model whose block states several. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling in billions of parameters, when no model is named. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, the request waits in the server's line; `false` refuses at once. |

*Answers:* `200`, `422` HTTPValidationError

### `POST /v1/openai/chat/completions`

An OpenAI chat completion, proxied to the resident engine or, for a `<upstream>/<id>` model, forwarded to that upstream. A chat whose model is not resident, or whose engine has every slot taken, waits in the server's line (up to an hour, or `queue.max_wait_s`) and its model is loaded for it; with `"queue": false` it is refused at once instead. An upstream chat never waits. An `anthropic/<id>` chat is translated to the Messages API member by member, and a member with no faithful form there, or one the named model does not take, is refused by name before anything is sent (`upstream_field_unsupported`, `upstream_param_unsupported`; docs/API-CLI.md, "The anthropic upstream"). A `"prefill": "<text>"` member starts the answer with that text and the model writes on from it; the reply's content is what it wrote after the prefill (vLLM and llama-server; thinking stated off; no response_format or other grammar; refused by name otherwise: docs/internals/engines-and-capability.md, "Prefill"). A `response_format` or other grammar is enforced by the engine or refused `structured_output_not_served` before anything is sent: vLLM, llama-server and mlx-lm enforce a JSON schema, mlx-vlm enforces none ("Structured output"). A `"json_whitespace": "compact"` member, beside a JSON schema or json_object, keeps the answer's JSON free of whitespace between tokens (inside strings only); `"flexible"` is the default. vLLM, mlx-lm and llama-server on cuda-linux keep it (there the schema is sent as an llguidance grammar, and a JSON constraint needs thinking stated off: `structured_output_with_thinking`); llama-server on llama-windows and mlx-vlm are refused `json_whitespace_not_served`, and without a JSON constraint it is `json_whitespace_without_json`. A `"form": "<name>"` member names which form of a model that comes in more than one serves the chat (GET /v1/models, the row's `forms`); without it the resident form answers, and a load made for the chat loads the form this card takes. Another form on the card is a reload; an unknown name is refused `unknown_form` (docs/FITS-AND-THE-CARD.md section 8). It is never forwarded. A chat may leave `model` out and be served by a verb's model instead: `verb` (default `generate`) and `max_params_b`, a ceiling on this server's own pick for the verb that never raises it (docs/VERB-SIZING.md rule 8); the reply's `model` names the model chosen. The same choice opens a queue session (`max_params_b` beside `act`) and loads a model (`load-model`'s `params.verb`, `params.max_params_b`). `tools` and `tool_choice` are OpenAI's: the reply's message carries the model's calls as `tool_calls` (finish_reason `tool_calls`), never as `<tool_call>` text, and the app runs them and sends each result back as a `{"role": "tool", "tool_call_id", "content"}` message beside the assistant message that made the call. Crucible stores no tools and keeps no state between rounds. A local model is started to write and read the format its manifest declares (Qwen 3.5 and 3.8: the Qwen3-Coder XML form); a model with none is refused `tools_unsupported`, and tools beside a `response_format` are refused `tools_with_response_format` ("Tool calling"). An `anthropic/<id>` or `ollama/<id>` chat is translated both ways. Thinking travels as `chat_template_kwargs.enable_thinking`; a top-level `thinking` member is read by no engine and is refused `thinking_field_unknown` before anything loads. A thinking model's thinking comes back as the message's `reasoning` (`delta.reasoning` streamed), apart from `content` (a local model whose manifest declares `[reasoning]`; mlx-lm; Claude's summary). An `anthropic/<id>` reply that thought also carries `content_blocks`, the turn's Messages API content in order as Claude wrote it (thinking, text, tool_use), which an assistant message sends back unchanged to keep its thinking across a tool loop: checked against the message's content and tool_calls (`content_blocks_mismatch`) and sent verbatim; they are taken off a chat to any other model. llama-server's `reasoning_content` is renamed `reasoning` both ways, so every backend speaks one field.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen 3.5 (0.8B, 2B, 4B, 4B 8-bit, 9B, 9B with vision): how to prompt it](/v1/prompting/qwen3.5.md); [Qwen 3.8 27B (4-bit, 4-bit with vision, 8-bit): how to prompt it](/v1/prompting/qwen3.8-27b.md); [dots.mocr: how to use it](/v1/prompting/dots-mocr.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string or null | no | — | A Crucible model id, or `<upstream>/<id>` for a routed upstream. Left out (or null), the chat is served by the model this server registered for `verb`, capped by `max_params_b`, and the reply's `model` names the one chosen. |
| `messages` | array of object | yes | — | OpenAI's messages, forwarded as sent. |
| `verb` | string or null | no | — | Crucible's: which verb's model serves a chat that names no model: `generate` (the default, and the one chat verb: open-ended chat). Beside a `model`, that model is held to the verb's rules (it must be in the verb's lineup here, `model_not_for_verb`, and fit the card unless it is the verb's Settings choice, `model_does_not_fit`). Another verb is refused `verb_not_for_chat`, an unknown name `unknown_verb`; `clean`, `translate`, `simplify` and `analysis` were retired to the apps on 2026-10-25 and are refused `unknown_verb` saying so. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling, in billions of parameters, on the verb's model: this server's own pick (its Settings choice, else the biggest that fits up to the verb's goal) is kept when it is at or below the ceiling, and a pick above it is replaced by the biggest model that fits this card at or below the ceiling, the most parameters first, then the highest precision. Never raises the pick. Nothing at or below it: `nothing_fits_ceiling`; beside a `model`: `model_with_ceiling`. |
| `stream` | boolean | no | `False` | OpenAI's: answer as server-sent events. |
| `tools` | array of object or null | no | — | OpenAI's: the functions the model may call, `{"type": "function", "function": {name, description, parameters}}`. The app defines and runs them; Crucible keeps none. A local model writes them in the format its manifest declares (`[tools]`) and the reply carries its calls as `tool_calls`; a model with no format is refused `tools_unsupported`, and `tools` beside a `response_format` is refused `tools_with_response_format` (docs/internals/engines-and-capability.md, "Tool calling"). |
| `tool_choice` | string or object or null | no | — | OpenAI's: `auto` (the default with tools), `none`, `required`, or `{"type": "function", "function": {"name": ...}}`. |
| `response_format` | object or null | no | — | OpenAI's: a `json_schema` or `json_object` constraint, enforced by the engine or refused `structured_output_not_served` before anything is sent. |
| `reasoning_effort` | string or null | no | — | OpenAI's: how much the model reasons. For an `anthropic/<id>` chat it is sent as the Messages API's `output_config.effort`, one of `low`, `medium`, `high`, `xhigh`, `max`, and a level the model does not take is refused `upstream_param_unsupported` (docs/API-CLI.md, "The anthropic upstream"). An `openai/<id>` chat forwards it as sent; a local engine is sent it as any other member. |
| `json_whitespace` | string or null | no | — | Crucible's: `compact` or `flexible` (the default), beside a JSON `response_format`. |
| `prefill` | string or null | no | — | Crucible's: the start of the answer; the reply's content is what the model wrote after it. |
| `form` | string or null | no | — | Crucible's: which form of the named `model` serves the chat. Without a `model` it is refused `form_without_model`. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, a chat whose model is not resident or whose engine is full waits in the server's line (up to an hour); `{"max_wait_s": N}` changes the wait; `false` refuses at once. |

*Answers:* `200`

### `POST /v1/openai/embeddings`

OpenAI's embeddings: `{object: "list", data: [{embedding, index}], model, usage}`, unit-length vectors, with what wrote them under `crucible` (its `model.fingerprint` is what to store beside them; docs/internals/api.md "Embed"). `input_type` defaults to `document`; a search query is sent with `"input_type": "query"`, which OpenAI's API does not have.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen3 Embedding 8B: how to use it](/v1/prompting/qwen3-embedding-8b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `input` | string or array of string | yes | — | One text or a list of texts. Token arrays are refused (`400 invalid_request`): the model's format is written around text, by Crucible. |
| `model` | string or null | no | — | A Crucible model id; absent, the model this server registered for embed. An OpenAI model name (`text-embedding-3-small`) is refused `model_not_for_verb`. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | no | `'float'` | `float` or `base64` (float32 little-endian), as OpenAI's; `base64_float16` is Crucible's. |
| `dimensions` | integer or null | no | — | As on `POST /v1/embed`. |
| `user` | string or null | no | — | OpenAI's end-user tag. Read and not used. |
| `input_type` | `'query'` or `'document'` | no | `'document'` | Crucible's: `query` writes the model's instruction prefix. Absent: `document`, the text as it is, which is what an OpenAI client means. |
| `instruction` | string or null | no | — | Crucible's: as on `POST /v1/embed`. |
| `fingerprint` | string or null | no | — | Crucible's: as on `POST /v1/embed`. |
| `form` | string or null | no | — | Crucible's: which form of `model`, for a model whose block states several. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling in billions of parameters, when no model is named. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, the request waits in the server's line; `false` refuses at once. |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/openai/models`

The resident model in OpenAI's list shape, then every model each configured upstream serves, as `<upstream>/<id>` (the id a chat sends to reach it). An upstream row carries `upstream`, `routed_for` (the classes a route sends there), `listed` (the vendor's own list names it; false only for a model a route names that the vendor did not list) and `facts`: the `tool_choice` values Crucible sends on, and for an `anthropic/<id>` model its rule row (`reasoning_efforts`, `sampling`, `structured_output`), or null where Crucible has no rule and forwards the chat as sent. `upstreams` says, per configured upstream, when its list was read (`listed_at`), whether that list is `stale`, and the `error` that kept it from being read again: each vendor's list is kept for 10 minutes, a vendor that does not answer is served its last list, and a key or URL change reads it again at once.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/openai/rerank`

Cohere's and Jina's rerank: `{results: [{index, relevance_score, document?}], model, usage}`, most relevant first, `top_n` of them, with what judged them and every score in document order under `crucible`.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen3 Reranker 8B: how to use it](/v1/prompting/qwen3-reranker-8b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `query` | string | yes | — | What the documents are judged against. |
| `documents` | array of string or TextDocument | yes | — | Strings, or `{"text": ...}` objects (Cohere's and Jina's). |
| `model` | string or null | no | — | A Crucible model id: a reranker or any decide model; absent, the model this server registered for rerank. |
| `top_n` | integer or null | no | — | How many results, most relevant first. Absent: every document. |
| `return_documents` | boolean | no | `False` | Each result carries its document's text under `document.text`. |
| `instruction` | string or null | no | — | Crucible's: as on `POST /v1/rerank`. |
| `form` | string or null | no | — | Crucible's: which form of `model`, for a model whose block states several. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling in billions of parameters, when no model is named. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, the request waits in the server's line; `false` refuses at once. |

*Answers:* `200`, `422` HTTPValidationError

## Anthropic Messages

Anthropic's Messages API answered by this server's own llama-server models, for Claude Code and the Anthropic SDKs.

### `POST /anthropic/v1/messages`

An Anthropic Messages request (POST /v1/messages in Anthropic's API) answered by this server's own model, so Claude Code and the Anthropic SDKs can use it: set the base URL to `http://<host>:7100/anthropic`, the token as the bearer (`ANTHROPIC_AUTH_TOKEN`), and send the API-version header with version 1, as every door takes it (Claude Code: `ANTHROPIC_CUSTOM_HEADERS`; docs/internals/api.md). The model must run on llama-server here, which answers the Messages API itself: the door translates nothing and relays the request and the answer, streamed or not; any other engine is refused `messages_not_served` and an upstream's model `messages_upstream_not_served`, before anything waits. Like a chat, a request whose model is not resident, or whose engine is busy, waits in the server's line (up to an hour, or `queue.max_wait_s`) and its model is loaded for it; `"queue": false` refuses at once instead. The reply's `model` is Crucible's id.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string | yes | — | A Crucible model id whose engine is llama-server on this backend. |
| `messages` | array of object | yes | — | Anthropic's messages, forwarded as sent. |
| `stream` | boolean | no | — | Anthropic's: answer as server-sent events. |

*Answers:* `200`

### `POST /anthropic/v1/messages/count_tokens`

Anthropic's token count (POST /v1/messages/count_tokens) from the model's own tokenizer, for a model that is resident now. It never waits or loads: a count is cheap to estimate and not worth a swap, so a model that is not resident is refused `model_not_resident` (409), and the client estimates instead.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string | yes | — | A Crucible model id whose engine is llama-server on this backend. |
| `messages` | array of object | yes | — | Anthropic's messages, forwarded as sent. |
| `stream` | boolean | no | — | Anthropic's: answer as server-sent events. |

*Answers:* `200`

## Peers

Orchestrator and engine talking to each other (docs/internals/host-and-platform.md). Not an app-facing surface.

### `GET /v1/peer`

Who manages this engine, and this process's uptime.

*Door:* open

*Answers:* `200`

### `POST /v1/peer/claim`

An orchestrator states that it manages this engine; `force` takes it from another orchestrator.

*Door:* open

*Answers:* `200`

### `DELETE /v1/peer/claim`

The orchestrator releases its claim; releasing when nothing is claimed succeeds.

*Door:* open

*Answers:* `200`

## Prompting guides (the routes)

What each model's trainers and users say it expects, every claim cited and marked official or community: one guide per model or family. The prompts themselves are the app's; these say what the model was trained to see.

### `GET /v1/prompting`

Every prompting guide this server carries: what the trainers and users say each model expects, cited. One entry per guide, with the model ids it covers and where to read it; a guide covering no ids (higgs-v3) is an engine's, for all its voices.

*Door:* open

*Answers:* `200`

### `GET /v1/prompting/{name}.md`

One prompting guide as markdown, by guide name or by any model id it covers.

*Door:* open

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `name` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

## Everything else

### `POST /v1/decide`

One answer distribution per question, read off the resident model's next-token logprobs; with `items`, one choice answer per item in one request. Every refusal a caller can cause is made before anything is decided. A decision whose model is not resident, or whose engine has every slot taken, waits in the server's line and its model is loaded for it; with `"queue": false` it is refused at once instead. With no `model`, the decision is served by the model this server registered for decide, or with `images`, the one it registered for a decision with images (`GET /v1/capability`, the decide row's `with_images`).

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen 3.5 (0.8B, 2B, 4B, 4B 8-bit, 9B, 9B with vision): how to prompt it](/v1/prompting/qwen3.5.md); [Qwen 3.8 27B (4-bit, 4-bit with vision, 8-bit): how to prompt it](/v1/prompting/qwen3.8-27b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string or null | no | — | The Crucible model id. One that is not resident is loaded for the decision while it waits in the line (`409 model_not_resident` with `"queue": false`). An upstream id (`<upstream>/<id>`) is refused `400 decide_needs_logprobs`: no upstream returns a distribution. Absent: the model this server registered for `decide` (`GET /v1/capability`, the decide row's `selected`), or, when `images` are sent, the one it registered for a decision with images (that row's `with_images`: the vision form of the same weights when it fits, else the largest model that reads images and fits at or below decide's 9B goal). The answer's `model` names which one served it. |
| `max_params_b` | number or null | no | — | A ceiling, in billions of parameters, on this server's own pick for `decide`, as a chat's `max_params_b` is (docs/VERB-SIZING.md rule 8): the registered model is kept when it is at or below the ceiling, and only a pick above it is replaced by the biggest decide model that fits at or below it; it never raises the pick. Refused beside a `model` (`model_with_ceiling`) and beside `images` (a decision with images is served by the model registered for one). The answer's `model` names the model chosen. |
| `form` | string or null | no | — | Which form of the model serves the decision, for a model whose block here states more than one (`GET /v1/models`, the row's `forms`). Absent: whichever form is resident, and the form this server's card takes when one is loaded. Another form of the same model on the card is a reload; a name the model does not have is refused `400 unknown_form` before anything waits. |
| `state` | State | yes | — | What the questions are about: a string, used verbatim, or any other JSON value, serialised as compact JSON. Required and never null; may be `""` only when `images` carry the state. |
| `questions` | object of ChoiceQuestion or ScoreQuestion or YesNoQuestion or LikelihoodQuestion or null | no | — | Question name to question. Names are single path members (no `/`, `\`, leading dot) and key the answers. Answers come back in this order. Exactly one of `questions` and `items` is sent. |
| `instructions` | string or null | no | — | The items form's ask, written under every item's text: "Which of the categories listed above does the speaker do in this passage?". Each item's question is `text`, a newline, then this; absent, `text` alone. Refused with `questions`. |
| `options` | object of string or null | no | — | The items form's shared options (name to one-line description, letters A, B, C… in the order given, 2 to 26). An item without its own `options` uses these. |
| `items` | array of DecideItem or null | no | — | The items form: an ordered list of choice questions about ONE state, each answered exactly as a lone choice question would be (it sees the state and its own question, never another item), in one request: on the Mac the shared state runs once and every item continues from its cache. Answers come back as a list in this order. At most 512 (`too_many_items`); token caps in docs/internals/api.md. |
| `images` | array of string or null | no | — | Base64 image files (PNG, JPEG, GIF or WebP; standard alphabet, padded, no whitespace, no `data:` prefix), read as part of the state, after its text. At most 8 (`too_many_images`). A named `model` must serve `image` on this backend (`400 model_text_only` otherwise); with no `model`, the server takes the model it registered for a decision with images, and refuses `409 no_image_model_fits` when nothing that reads images fits its card. `[]` is the same as none. |
| `missing` | `'refuse'` or `'report'` | no | `'refuse'` | What to do when a label is not among the top tokens the engine returned. `refuse` (the default): the decision is `502 label_not_in_probs` naming the question and the letter. `report`: the door never invents a number — that option's probability and log-probability are null, it is named in the answer's `missing_labels`, and the renormalisation, `confidence`, `score` and `label_mass` run over the letters actually returned. A question whose EVERY label is missing is refused in both modes: there is no answer to report. |
| `queue` | QueueRequest or `False` | no | — | Absent: while the model is not resident, or every slot on its engine is taken, the request is held open in the server's queue (docs/QUEUE.md) up to an hour, and the model is loaded for it when its turn comes. `{"max_wait_s": N}` changes the wait. `false`: refused at once instead (`409 model_not_resident`, `503 chat_queue_full`, `409 session_open`). |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/docs`

Every command this server answers, as data: each route with its door and one line, and each job type with its model, params schema, inputs, returns, notes, an example body and whether it is enabled here. The page is `GET /docs`.

*Door:* open

*Answers:* `200`

### `GET /v1/docs.md`

The whole API reference as markdown: every route, every job type, every model.

*Door:* open

*Answers:* `200`

### `POST /v1/embed`

Unit-length vectors for a list of texts, each answer naming exactly what wrote them (`model.fingerprint`). How to use embed and rerank, with examples and the measured costs: docs/RETRIEVAL.md in the server's repo. A model nothing holds is unloaded after each call, so a run of calls holds a queue session. Vectors are comparable only with vectors of the same fingerprint: store it with them and send it on later calls, and a server that would write anything else refuses `fingerprint_mismatch` instead of answering. `input_type` says whether the texts are queries (written with the model's instruction prefix) or documents (written as they are). The model's format, its pooling and the normalisation are Crucible's (the model manifest's [embed]). The model is the request's `model` (or its fingerprint's), else what this server registered for embed, capped by `max_params_b` (kept at or below it, else the biggest that fits under it); its models are the optional retrieval package (`crucible install retrieval`), refused `package_not_installed` where it is not installed. A request whose model is not resident waits in the server's line and the model is loaded for it; with `"queue": false` it is refused at once instead.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen3 Embedding 8B: how to use it](/v1/prompting/qwen3-embedding-8b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `inputs` | array of string | yes | — | The texts, in order; at most 256 a request. Each may be at most the served context in tokens (`GET /v1/models`, the row's `embed.max_input_tokens`), once the model's format is around it; a longer one is refused `embed_input_too_long` naming it, before anything is embedded. |
| `input_type` | `'query'` or `'document'` | yes | — | `query`: written with the model's instruction prefix (Qwen3-Embedding: "Instruct: <instruction>\nQuery:<text>"). `document`: written as it is. Retrieval embeds the corpus as documents and the searches as queries; the two are meant to be compared. |
| `instruction` | string or null | no | — | What the query is for, in one sentence ("Given a podcast transcript passage, find the passages that discuss the same topic"). Absent: the model's default instruction (the reply says which was used). Refused `instruction_not_taken` on a `document`, or by a model whose queries take none. |
| `model` | string or null | no | — | The Crucible model id. An app that stores vectors names the model that wrote them (better: sends `fingerprint`). One that does not fit this server is refused `model_does_not_fit`, never swapped for another. Absent: the model this server registered for embed (`GET /v1/capability`). |
| `form` | string or null | no | — | Which form of `model`, for a model whose block here states more than one. |
| `fingerprint` | string or null | no | — | An answer's `model.fingerprint`, sent back: this server serves exactly that identity or refuses `fingerprint_mismatch` (409) naming what it would serve instead, so stored vectors are never mixed with incomparable ones. Implies `model` (and `form`); sending them as well, they must agree. |
| `max_params_b` | number or null | no | — | A ceiling in billions of parameters on this server's own pick for embed: kept when it is at or below the ceiling, else the biggest embedding model that fits at or below it (docs/VERB-SIZING.md rule 8, section 11). Beside a `model` or a `fingerprint`: `model_with_ceiling`. |
| `dimensions` | integer or null | no | — | The vector's length: a prefix of the model's own, normalised again (Matryoshka). Any size the model is trained for (`GET /v1/models`, `embed.dimensions_range`; 32 to 4096 on Qwen3-Embedding-8B); refused `dimensions_not_supported` otherwise. Absent: the model's own length. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | no | `'float'` | `float`: JSON arrays of numbers. `base64`: each vector's float32 values, little-endian, base64 (OpenAI's `base64`). `base64_float16`: IEEE half precision, little-endian, base64: half the bytes, about three decimal digits. |
| `queue` | QueueRequest or `False` | no | — | Absent: while the model is not resident, or its engine is busy, the request waits in the server's line up to an hour and the model is loaded for it. `{"max_wait_s": N}` changes the wait; `false` refuses at once (`409 model_not_resident`, `503 chat_queue_full`). |

*Answers:* `200` EmbedResponse, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `object` | `'crucible.embeddings'` | no | `'crucible.embeddings'` |  |
| `model` | EmbedModel | yes | — | What wrote the vectors: everything that changes a float. |
| `dimensions` | integer | yes | — | Each vector's length. |
| `input_type` | `'query'` or `'document'` | yes | — |  |
| `instruction` | string or null | yes | — | The instruction the queries were written with; null for documents. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | yes | — |  |
| `embeddings` | array of array of number or array of string | yes | — | Unit-length vectors (float arrays, or base64 strings by `encoding_format`). |
| `tokens` | EmbedTokens | yes | — |  |
| `timing_ms` | EmbedTiming | yes | — |  |

### `GET /v1/gpu`

Who is using this machine's GPU: `marks` (anyone's, advisory), `crucible` (its resident model, claim, update hold and running jobs), `waiters` (the FIFO told when it frees), and `free`: no marks and Crucible not busy. Nothing here blocks anything.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/gpu/marks`

Mark the GPU as in use and say who you are. Advisory: it blocks no one. Answers `{id, mark}`; keep the id to release or refresh it.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `who` | string | yes | — | Who is using the GPU: a program or agent name a person can read. |
| `why` | string or null | no | — | What for, in a few words. |
| `pid` | integer or null | no | — | The process to watch. When it is gone the mark is released ("process exited"). Leave it out and the mark ends by `until` or by being released. |
| `pid_space` | `'windows'` or `'wsl'` or `'mac'` or null | no | — | Whose process table `pid` is from. Defaults to this server's own (`wsl` on Linux, `mac` on macOS). A pid from another space is recorded but not watched. |
| `host_process` | string or null | no | — | The process's name, for people (for instance `python.exe`). |
| `until` | string or null | no | — | When the user expects to be done, ISO 8601. Past it the mark shows as `stale`; it is not removed. |

*Answers:* `201`, `422` HTTPValidationError

### `PUT /v1/gpu/marks/{mark_id}`

Refresh a mark's `until` or `why`.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `mark_id` | path | yes | string |  |

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `why` | string or null | no | — | A new reason. |
| `until` | string or null | no | — | A new expected end, ISO 8601. |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/gpu/marks/{mark_id}`

Release a mark. Anyone may release any mark, whoever set it. `reason` is what the `mark_released` event says (default "released by hand"; the Windows host sends "process exited").

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `mark_id` | path | yes | string |  |
| `reason` | query | no | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `POST /v1/gpu/waiters`

Join the FIFO. When the GPU is free the head of the line gets a `gpu_free` event on /v1/gpu/events naming it, and leaves the line. It reserves nothing.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `who` | string | yes | — | Who is waiting for the GPU. |
| `why` | string or null | no | — | What for. |

*Answers:* `201`, `422` HTTPValidationError

### `DELETE /v1/gpu/waiters/{waiter_id}`

Leave the line.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `waiter_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/holds`

The live leases, oldest first.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/holds`

Open a lease on a model's or a TTS voice's residency. While any live lease names the resident model or voice, the card is not cleared for it after its calls or jobs (a voice stays loaded between back-to-back `tts` jobs), as it otherwise is; it still gives way at once to anything else waiting for the card or memory (a job, a chat or a queue session for another model). The lease ends when released (DELETE), when it is not renewed (POST /v1/holds/{hold_id}) within `ttl_s`, or when an unload-model (unload-voice, for a voice) job for it is submitted, which is the way down a user's "unload" button uses: POST /v1/jobs {"type": "unload-model", "model": "<id>"}. When the last lease ends and nothing else holds the card, it is unloaded.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string | yes | — | The Crucible model id, or voice id (GET /v1/voices), to keep on the card. It need not be resident yet: the lease holds it whenever it is. |
| `client` | string or null | no | — | Who holds it, as shown in /v1/activity and in why the card is held; defaults to the caller's client name. |
| `ttl_s` | number | no | `180.0` | Seconds the lease lives without a renewal (10 to 3600, default 180). Renew well inside it (the launchers renew every 60 s); a client that dies stops renewing, and the lease lapses. |

*Answers:* `201`, `422` HTTPValidationError

### `POST /v1/holds/{hold_id}`

Renew a lease for another `ttl_s`. A lease that already ended answers 404 `hold_not_found`; open a new one.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `hold_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/holds/{hold_id}`

Release a lease. When it was the last one on its model and nothing else holds the card, the model is unloaded now.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `hold_id` | path | yes | string |  |

*Answers:* `200`, `422` HTTPValidationError

### `GET /v1/measurements`

This machine's measured table (CRU-27): one row per model and form on this backend, ranked by what Crucible computes each needs at its served context, with its `status`: `fits` (measured here), `does not fit` (a guard stopped it), `fits (inferred)` (its computed need is at most the measured total of the largest model that fit; `inferred_from` names it) or `untested`. A measured row carries its memory, largest context, speeds and recall, and the engine build, driver, OS and weights revision it ran under, with `stale` and `stale_reason` when one of those has changed. `climb` says where a climb would start, about how many loads and minutes it takes, and the sentence to ask the person before starting it (POST /v1/tasks {"type": "measure-climb", "consent": true}); `last_climb` is the last one's steps and upper bound.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/ocr`

Read one page image: its regions in reading order, each with a category (heading, text, footer, table...), a box in pixels of the image sent, and its text. Name no model: the server serves the page reader it registered, and the answer's `model` says which. The prompt, sampling and token limit are the server's too. A page whose answer was cut off, or was not a layout, answers 200 with `regions` null and `problem` saying why; `raw` is what the model wrote. Send a book's pages together, up to `pages_engine.request.concurrency` at once, inside a queue session opened with `"verb": "ocr"`, so the model stays loaded between them. A request whose model is not resident waits in the server's line; with `"queue": false` it is refused at once instead.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `image` | string | yes | — | The page: a PNG or JPEG file, base64. Render a PDF page at 200 dpi (`dpi` in `GET /v1/info` `pages_engine.request`). |
| `max_tokens` | integer or null | no | — | A lower limit on the answer than the server's own. Absent: the server's. |
| `model` | string or null | no | — | A Crucible model id. Leave it out: the server serves its page reader. |
| `form` | string or null | no | — | Which form of the named `model`. |
| `queue` | QueueRequest or `False` | no | — |  |

*Answers:* `200` OcrResponse, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `object` | `'crucible.ocr'` | no | `'crucible.ocr'` |  |
| `model` | string | yes | — |  |
| `width` | integer | yes | — |  |
| `height` | integer | yes | — | The sent image's size, the frame of every `box`. |
| `regions` | array of OcrRegion or null | yes | — | Null when the answer could not be read as regions; `problem` says why. |
| `problem` | string or null | yes | — | Why `regions` is null: the answer was cut off, or was not the layout asked for. |
| `truncated` | boolean | yes | — | Whether the answer reached its token limit, so the page is incomplete. |
| `raw` | string | yes | — | The model's answer as written, boxes in the model's own frame. |
| `tokens` | OcrTokens | yes | — |  |
| `timing_ms` | OcrTiming | yes | — |  |

### `POST /v1/rerank`

A relevance probability per document for one query: P(yes) normalised against P(no) under the model's prompt (how to use it, with examples: docs/RETRIEVAL.md in the server's repo), so the same model's scores compare across calls and a fixed cutoff means the same thing every time. `scores` are in document order; `results` the same, most relevant first. The prompt is Crucible's: a dedicated reranker's own (its manifest's [rerank]), or for any decide model Crucible's general template; the instruction and the query are read once and shared by every document where the engine keeps a cache (llama-server, mlx-lm). The model is the request's `model`, else what this server registered for rerank, capped by `max_params_b` (kept at or below it, else the biggest that fits under it); the dedicated rerankers are the optional retrieval package (`crucible install retrieval`, refused `package_not_installed` where it is not installed), and a decide model named in the request reranks wherever it decides. A request whose model is not resident waits in the server's line and the model is loaded for it; with `"queue": false` it is refused at once instead.

*Door:* token + `X-Crucible-Api: 1`

**How to prompt it:** [Qwen3 Reranker 8B: how to use it](/v1/prompting/qwen3-reranker-8b.md).

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `query` | string | yes | — | What the documents are judged against. |
| `documents` | array of string | yes | — | The documents, in order; at most 256. A document and the query together may be at most the served context in tokens; a longer one is refused `item_prompt_too_long` naming it. |
| `instruction` | string or null | no | — | What relevant means here, in one sentence ("Given a question about a podcast, find the transcript passages that answer it"). Absent: the model's default (the reply says which was used). |
| `model` | string or null | no | — | The Crucible model id: a dedicated reranker, or any decide model (qwen3.5-9b and the like), which is judged with Crucible's general template. Absent: the model this server registered for rerank (`GET /v1/capability`). |
| `form` | string or null | no | — | Which form of `model`, for a model whose block here states more than one. |
| `max_params_b` | number or null | no | — | A ceiling in billions of parameters on this server's own pick for rerank: kept when it is at or below the ceiling, else the biggest that fits at or below it (docs/VERB-SIZING.md section 11). Beside a `model`: `model_with_ceiling`. |
| `queue` | QueueRequest or `False` | no | — | Absent: while the model is not resident, or its engine is busy, the request waits in the server's line up to an hour and the model is loaded for it. `{"max_wait_s": N}` changes the wait; `false` refuses at once. |

*Answers:* `200` RerankResponse, `422` HTTPValidationError

**Answer `200`** (`application/json`), the body:

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `object` | `'crucible.rerank'` | no | `'crucible.rerank'` |  |
| `model` | RerankModel | yes | — | What judged the documents. |
| `instruction` | string | yes | — | The instruction the documents were judged under. |
| `scores` | array of number | yes | — | Each document's relevance, in the request's order. |
| `results` | array of RerankResult | yes | — | Every document, most relevant first (a tie keeps the request's order). |
| `tokens` | RerankTokens | yes | — |  |
| `timing_ms` | RerankTiming | yes | — |  |

### `GET /v1/resolve`

Which model a request would be served by, without sending it: nothing is loaded, reserved or queued. The query is the request's own choosing fields: `verb` (default `generate`, a chat; also `decide`, `embed`, `rerank`, `ocr`, `image`), `model`, `max_params_b`, `form`, and for `decide` `images` (how many the decision carries). The answer names the `model`, its `source` (`model`, `max_params_b`, `settings`, `auto`), its `params_b`, `architecture` (`dense` or `moe`), `active_params_b` (an MoE's parameters read a token, else null), `card` (what was measured of this form on this backend: writing alone and 4 at once, reading, recall, each with basis, machine and date; null where none), `bits`, `engine` and `form`, whether it is `installed` and `resident`, its `fit` for the verb's working context (`need_bytes`, `available_bytes`), its `context` on this machine (`tokens`, the most an app may use; `starts_at`, what it loads with; `limited_by`; `basis`: size the work to `context.tokens`), and its `facts`: a text model's GET /v1/models row, an image model's playground facts (native size, `quality_min_side`, defaults, negative prompt). A request the door would refuse while choosing answers 200 with `refused` holding the same `status`, `code`, `message` and `details` the door would send, and `model` null. It reads what the door reads before anything waits; what a door refuses later, about the body itself (a schema, a prefill), it does not.

*Door:* token + `X-Crucible-Api: 1`

| parameter | in | required | type | what it is |
| --- | --- | --- | --- | --- |
| `verb` | query | no | string or null | The verb whose door is previewed: `generate` (the default: a chat), `decide`, `embed`, `rerank`, `ocr`, `image`. |
| `model` | query | no | string or null | As the request's `model`. |
| `max_params_b` | query | no | string or null | As the request's `max_params_b`, read the same way (a number above 0, or `largest` for none: the largest model that fits); `decide` and `image` take none. |
| `form` | query | no | string or null | As the request's `form`. |
| `images` | query | no | string or null | For `decide`: how many images the decision carries (with images it may be served by a vision form). |

*Answers:* `200`, `422` HTTPValidationError

### `POST /v1/server/restart`

Restart this server so it takes up `host` and `port` (and anything else a start reads), if nothing is working. Refused `409 server_working` naming the work, as `POST /v1/server/updating` is. A server a Windows host started is restarted by that host (an `engine-restart` task, `task_id`); one systemd or launchd runs stops cleanly and its service manager starts it again (`by`). Refused `restart_not_supervised` when nothing would start it again (started from a shell), and `restart_needs_service_install` when the service definition starts it on another address than the config: `details.command` rewrites it and restarts the server. Answers `202` before it stops; poll `GET /v1/ping` at `url` for the server that comes back.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `202`

### `POST /v1/server/updating`

Stop admitting work so a deploy can restart this server, if nothing is working. The hold is taken first and the server read second, so nothing slips in between: idle, it answers `holding: true` and every door that creates work refuses `503 server_updating` until the restart, a `DELETE`, or `seconds` pass; working, it lets the hold go at once and refuses `409 server_working`, naming the work.

*Door:* token + `X-Crucible-Api: 1`

**Body** (`application/json`)

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `seconds` | integer | no | `600` | How long the hold stands if nothing restarts the server or lets it go. |
| `release` | string or null | no | — | The release about to be installed, for the refusals to name. |

*Answers:* `200`, `422` HTTPValidationError

### `DELETE /v1/server/updating`

Let go of an update hold (a deploy whose install failed): work is admitted again.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `GET /v1/update`

Whether a newer Crucible release is out for this machine: `current`, `latest`, `available`, `notes` (each newer release's `version`, `notes` and `page`, newest first), `checked_at`, `error` (why the last check failed, kept until one succeeds) and `checkout` (a server running from a git checkout offers no update), and `skipped` (the newest release passed over, and why). Checked at start and whenever asked (POST /v1/update/check), never on a timer, from the apps catalog (docs/catalog.md); nothing that names the machine is sent. Nothing installs by itself.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/update/check`

Check for a newer Crucible now (the operator page's "Check for updates") and answer as GET /v1/update does.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

### `POST /v1/update/install`

Update this machine to the newest release (CRU-38: the "Update now" button), if nothing is working. The updating hold is taken first, so nothing is admitted while it starts; a working server lets it go and refuses `409 server_working`, naming the work. The release's own installer is downloaded, checked against the release's SHA256SUMS, and started detached: on a PC the Windows install, which also updates WSL; on a Mac install.sh. Both restart Crucible through its service. Answers `202`; GET /v1/update's `install` follows it (`starting`, `started`, `finished`, `failed` with why), and the server that comes back says its new `current`. Refused `409 no_update` when no newer release is known, `409 update_refused` when the download does not check out. With `{"when": "idle"}` a working server does not refuse (CRU-45): it records the update as pending and answers `202` with `pending` (GET /v1/update shows it, with what it is waiting for). The hold stands from that moment, so no new work is admitted (`503 server_updating`, retryable); the work already admitted finishes as it would have, and when nothing is working the install starts by itself. Nothing is ever stopped or cancelled for it. `DELETE /v1/update/install` cancels a pending update, and the server takes work again.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `202`

### `DELETE /v1/update/install`

Cancel the update waiting for the work to finish (CRU-45): the hold ends and the server takes work again, as it was. `cancelled` is false when none was waiting.

*Door:* token + `X-Crucible-Api: 1`

*Answers:* `200`

## Job types

Each is a `POST /v1/jobs` body: `type`, `model` when it takes one, `params` (validated against the table below; unknown keys are refused), and `inputs`, a map of file name to `{"blob_id"}` (from `POST /v1/uploads`), `{"inline_base64"}` or `{"artifact": {"job_id", "name"}}`. Follow `GET /v1/jobs/{id}/events` to the `done` event and download each artifact it names from `GET /v1/jobs/{id}/artifacts/{name}`.

### `echo`

Copies every input to an artifact of the same name after a delay. The smoke test: it proves submit, events and artifact download without a GPU.

*Model:* none

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `delay_ms` | integer | no | `25` | Milliseconds to wait before copying the inputs to artifacts, 0 to 60000; a cancel is honoured during the wait. |

*Inputs:* Any number of files, any names and formats.

*Returns:* One artifact per input, byte for byte the same, under the input's name.

```json
{
  "type": "echo",
  "params": {
    "delay_ms": 25
  },
  "inputs": {
    "hello.txt": {
      "inline_base64": "aGVsbG8="
    }
  }
}
```

### `load-model`

Starts an LLM engine for a model and leaves it resident, so the chat door (POST /v1/openai/chat/completions) and POST /v1/decide can use it. Loading the resident model again at a new `context` is a reload.

*Model:* An LLM id (GET /v1/catalog, or GET /v1/models for the ones this server holds), e.g. `qwen3.5-9b`.

**How to prompt it:** [Qwen 3.5 (0.8B, 2B, 4B, 4B 8-bit, 9B, 9B with vision): how to prompt it](/v1/prompting/qwen3.5.md); [Qwen 3.8 27B (4-bit, 4-bit with vision, 8-bit): how to prompt it](/v1/prompting/qwen3.8-27b.md); [dots.mocr: how to use it](/v1/prompting/dots-mocr.md); [Qwen3 Embedding 8B: how to use it](/v1/prompting/qwen3-embedding-8b.md); [Qwen3 Reranker 8B: how to use it](/v1/prompting/qwen3-reranker-8b.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `timeout_s` | number | no | `900.0` | Seconds to wait for the engine to come up and answer before the load fails, 30 to 7200 (default 900). |
| `context` | integer or null | no | `null` | The context length in tokens to start the engine at, at least 2048; null uses the model's own default, or the most this card affords below it (the load's done `context` and the session's `context` say which). Above this host's ceiling a stated context is refused `context_over_limit`; loading the resident model at a new context is a reload. |
| `min_context` | integer or null | no | `null` | In place of `context`: the least context in tokens this load may start at. The engine starts at the model's default, or at this when it is more, or at the most the card affords below that, but never under this (nor under 2048). A card that cannot give this much is refused `insufficient_kv_cache`, naming it; above this host's ceiling it is refused `context_over_limit`. Beside a `context`: `invalid_params`. |
| `form` | string or null | no | `null` | Which form of the model to load, for a model whose block on this backend states more than one (GET /v1/models lists them under `forms`); null loads the one this host's card takes (the row's `form`). A name the model does not have is refused `unknown_form`. |
| `verb` | string or null | no | `null` | In place of `model`: load the model this server registered for this verb (generate, decide, embed, rerank, ocr; GET /v1/capability), capped by `max_params_b` (`ocr` takes no cap); the job's `model` names the one chosen. Beside a `model`, that model is held to the verb's rules (`model_not_for_verb`, `model_does_not_fit`). Unknown: `unknown_verb`; a verb with no goal: `verb_not_sized`. |
| `max_params_b` | number or null | no | `null` | In place of `model`: a ceiling, in billions of parameters, on the verb's model (`verb`, default `generate`). This server's own pick for the verb is kept when it is at or below the ceiling; a pick above it is replaced by the biggest that fits this card at or below it. Beside a `model`: `model_with_ceiling`; nothing at or below it: `nothing_fits_ceiling`. |

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`, the model now on the card.

- There is no `llm` job type: chat and decide never load a model (`model_not_resident`), so load it here first.
- `context` (at least 2048) is refused above this host's ceiling (`context_over_limit`; GET /v1/capability's `generate` row lists it per model); without it the model's own default is used. A plan that leaves too little KV cache is refused 409 `insufficient_kv_cache`.
- `form` loads one form of a model that comes in more than one (GET /v1/models, the row's `forms`); without it, the form this card takes. An unknown name is 400 `unknown_form`; a form this card does not take and that is not pulled is 409 `form_not_installed`, with its pull command (docs/FITS-AND-THE-CARD.md section 8).
- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-model",
  "model": "qwen3.5-9b",
  "params": {
    "context": 65536
  }
}
```

### `unload-model`

Takes the resident model off the card now, whichever job put it there (load-model).

*Model:* The id of the model that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `model_not_resident` when that id is not the resident model; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-model",
  "model": "qwen3.5-9b",
  "params": {}
}
```

### `load-voice`

Starts narrator with a TTS voice and leaves it resident, for `tts` jobs and serialized TTS streams. A `zeroshot` voice can only be loaded this way, because only this job carries its reference clip.

*Model:* A voice id (GET /v1/voices; each row gives its `kind` and `takes`), e.g. `deathstalker`.

**How to prompt it:** [Higgs TTS v3: how to feed it text](/v1/prompting/higgs-v3.md); [Drama 3: how to feed it text, and rendering it vs Higgs (app guide)](/v1/prompting/drama3.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `timeout_s` | number | no | `900.0` | Seconds to wait for narrator to come up with the voice before the load fails, 30 to 7200 (default 900). |
| `reference` | ReferenceInput or null | no | `null` | The clip a `zeroshot` voice is conditioned on, with its transcript; required for a zeroshot voice (`reference_required`) and refused for every other kind (`reference_not_allowed`). |

*Inputs:* None. A zeroshot voice's reference clip travels in `params.reference`, not as an input.

*Returns:* No artifacts. The `done` event gives `resident` (the voice id), `fingerprint`, and `reference` (the clip's name, sha256 and seconds, or null).

- A `zeroshot` voice needs `reference`: `{"data": "<base64 WAV, no data: prefix>", "transcript": "<the exact words spoken in it>"}`, at most 30 s and 32 MiB (`reference_required`, `reference_malformed`). Any other kind of voice refuses one (`reference_not_allowed`).
- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-voice",
  "model": "deathstalker",
  "params": {}
}
```

### `unload-voice`

Takes the resident voice off the card now, whichever job put it there (load-voice or tts).

*Model:* The id of the voice that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `voice_not_resident` when that id is not the resident voice; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-voice",
  "model": "deathstalker",
  "params": {}
}
```

### `tts`

Renders a batch of text chunks with a TTS voice, one FLAC per chunk. It loads the voice itself when it is not resident.

*Model:* A voice id (GET /v1/voices), e.g. `deathstalker`. For Higgs a voice is the merged checkpoint, so the voice id is the model.

**How to prompt it:** [Higgs TTS v3: how to feed it text](/v1/prompting/higgs-v3.md); [Drama 3: how to feed it text, and rendering it vs Higgs (app guide)](/v1/prompting/drama3.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `language` | string | yes | — | The language narrator renders in, e.g. `en`; not blank. |
| `take` | integer | yes | — | The rung of the voice's retake ladder to render at (`takes` on GET /v1/voices); no default. A take past the ladder's end renders at the voice's own sampling in that take's seed lane. |
| `chunks` | array of TtsChunk | yes | — | The text to render, one FLAC per chunk; at least one, indexes unique. |
| `retake` | boolean | no | `False` | true renders through the guarded arm, which re-rolls a chunk whose pace falls outside `band`; it then needs `band` (`retake_without_band`). false renders bare. |
| `band` | object or null | no | `null` | The pace band in characters per second: `pace_chars_per_sec`, `min_chars_per_sec`, `max_chars_per_sec`, all three, positive, min < pace < max (`band_malformed`). Never read off the voice: the caller states it. |
| `width` | integer or null | no | `null` | How many chunks are in flight at once. Null sends none, and the engine renders at the width it was started at; on cuda-linux a width above the voice's serving width is refused `width_over_serving`. A Drama 3 voice resident at a wider width renders this job at this width without a restart; a narrower one is restarted at this width. |
| `history` | `'none'` or `'previous'` or `'anchor+previous'` or `'anchor'` or `'anchor+recent'` or null | no | `null` | Render history (Drama 3): `previous` generates each chunk with its chapter's previous accepted take, text and audio; `anchor+previous` adds the chapter's first; `anchor` generates every chunk with REAL recordings of the narrator as its only earlier takes (`previous` seeds with role `anchor`, else the voice's stored anchor clips; neither is refused `anchor_missing`), no previous take, no lanes; `anchor+recent` feeds every chunk those real recordings and then the most recent `history_chunks` accepted takes of its run (lanes as anchor+previous, no anchor chunk); `none` renders each chunk alone. Null uses `[tts.drama3] history` (default none). A voice of another engine refuses anything but none (`history_unsupported`). |
| `history_chunks` | integer or `'max'` or null | no | `null` | Drama 3 with `anchor+recent` (CRU-88): how many of the run's most recent accepted takes each chunk is fed after the anchors, 0 or more, or `max` (as many as fit, from the last 16). Where the context is fixed (sglang) the oldest are dropped until the chunk fits. Null uses `[tts.drama3] history_chunks`, else 3. |
| `anchors` | integer or `'all'` or null | no | `null` | Drama 3 with `anchor` or `anchor+recent` (CRU-88): how many of the voice's anchors to feed, in manifest order (first = most preferred), 0 or more, or `all`; 0 under `anchor+recent` is history only (`anchor` needs 1). More than the voice has uses what it has (`done.history_use` says so). Null uses `[tts.drama3] anchors`, else 3. |
| `engine` | `'mlx'` or `'audiocpp'` or null | no | `null` | Drama 3 on a Mac: render on `mlx` (batched, in-process) or `audiocpp`. Null uses `[tts.drama3] serving_env` (GET /v1/settings). A resident voice on the other engine is reloaded first, as a voice switch is. |
| `sampling` | DramaSampling or null | no | `null` | Drama 3: `temperature`, `top_p`, `top_k` for this job, each over `[tts.drama3]`'s default, over the voice's own. top_k means different things per engine: on mlx it caps the main token and the codebook heads take min(top_k, 30); on audiocpp one top_k caps both. 4097 is every main-token candidate (uncapped). |
| `context_length` | integer or null | no | `null` | Drama 3: the context floor for this job, in frames. Null uses `[tts.drama3] context_length` (else 4096). Each chunk's context is sized to what it needs above this floor; only memory limits it. |
| `overlay_bits` | `4` or `8` or `16` or null | no | `null` | Drama 3 on mlx, a fused fine-tune: the precision its overlay runs at, 8 (the default), 4, or 16 for bf16 as trained (slower). Null uses `[tts.drama3] overlay_bits`, else 8. A resident voice at another precision is reloaded. |
| `overlay_scope` | `'backbone'` or `'all'` or null | no | `null` | Drama 3 on mlx: which overlay linears `overlay_bits` re-quantizes: `backbone` (the default; the tower, the fine acoustic detail, stays bf16) or `all`. Null uses `[tts.drama3] overlay_scope`, else backbone. |
| `history_codes` | `'generated'` or `'reencode'` or null | no | `null` | Drama 3 on mlx with history: how earlier takes are fed back, as the codes they were generated from (`generated`, the default, faster) or their audio re-encoded (`reencode`, as audio.cpp does). Null uses `[tts.drama3] history_codes`, else generated. A resident voice started the other way is reloaded. |
| `stall_guard_s` | number or null | no | `null` | Drama 3 stall guard: a chunk whose longest pause inside the speech (not the lead or tail silence) is over this many seconds is re-rendered, up to twice (a new seed, then a cooler temperature), and the best take is kept. 0 turns it off. A voice that states its narrator's longest pause (`pause_cap_s`) raises the limit to that, and a pause still over it after the retakes is trimmed to it (the `chunk` event's `pause_cuts`); 0 turns the trimming off too. Null uses `[tts.drama3] stall_guard_s`, else 3 seconds. A resident voice started at another guard renders this job at this one, without a restart. |
| `truncation_guard` | boolean or null | no | `null` | Drama 3 truncation guard: a chunk (40 characters or more) read over 1.3 times faster than the voice's own pace stopped early, so it is rendered again, up to three times (two new seeds, then a cooler temperature); the first take long enough is kept, else the longest. The pace is the voice's anchors', then the running median of what it has spoken. It judges length, not words. The `done` event's `truncation` lists the chunks rendered again. Null is on; false renders every chunk once, as the model gives it. |
| `vocoder_overlap` | boolean or null | no | `null` | Drama 3 on sglang (the PC): send a lane's next chunk as soon as the current chunk's codes exist, while its audio is still being decoded. Only with history none, anchor, or anchor+recent with history_chunks 0, where no request can depend on whether an earlier take is kept; every request is built exactly as without it. Null is on; false keeps every lane waiting for its audio. |
| `mlx_weights` | `'4bit'` or `'8bit'` or `'int4'` or null | no | `null` | Drama 3 on mlx: which weights it runs, the 4-bit build (`4bit`, the default, 22 GB), the 8-bit (`8bit`, about 42 GB, pulled with `crucible install tts --narrator-engine drama3-mlx --mlx-weights 8bit`), or the 4-bit build with the PC's exact int4 dense and tower layers over it (`int4`, the trained base adapter voices already run on). Null uses `[tts.drama3] mlx_weights`, else 4bit. A resident voice running the other weights is reloaded (a zero-shot voice is refused: load it again with load-voice, which uses the machine's setting). Adapter voices run 4bit only. |
| `lane_scope` | `'book'` or `'chapter'` or null | no | `null` | Drama 3 with anchor+previous: the lane plan. `book` (the default): one anchor, the job's first chunk, and `width` lanes over the whole job, balanced by characters, each seam moved to a chapter start within 10% of a lane, else a paragraph start; a lane's previous take carries across a chapter inside it. `chapter`: an anchor and its lanes per chapter. Null uses `[tts.drama3] lane_scope`, else book. |
| `min_lane_chunks` | integer or null | no | `null` | Drama 3 with anchor+previous: the shortest lane a chapter is split into after its anchor. Null uses `[tts.drama3] min_lane_chunks` (default 3); lanes of 4 are preferred where they still fill the width. |
| `previous` | array of HistorySeed or null | no | `null` | Resuming a chapter part-way: its last accepted take (and, for anchor+previous, its anchor), each as text plus an audio file among the job's inputs (an upload or a held artifact). Needs history on. |

*Inputs:* None, unless `params.previous` resumes a chapter's history: then each seed's audio, named by its `input`. The text is in `params.chunks`.

*Returns:* `<index>.flac` per chunk that rendered: mono FLAC at the voice's own rate. A `chunk` event per row gives `seconds`, `chars`, `chars_per_sec`, `tokens`, `capped`, `take`, `guard` and `pause_cuts`. The `done` event gives `rendered` (a count), `failed` (a list of `{index, message}`), `take`, `sample_rate`, `sampling` (the full triple applied), `voice` (`id`, `identity`, `identity_basis`), `width` (the width you sent, or null) and `history` (the history it rendered with). A Drama 3 job's `done` also gives `render_options`: `engine`, `width`, `context_length`, `history`, `history_chunks`, `anchors` and each `sampling` key as `{value, source}`, the source being `job`, `setting`, `voice` or `default`; and, when anchor+previous history ran in lanes, `lanes`: per chapter `{chapter, anchor, lanes: [[index, ...], ...], seams: [{at, paragraph_start}]}`. On a cuda-linux machine Drama 3 runs on `sglang` (sglang-omni, source `machine`): it takes no seed, so `render_options.seed` is null and a take can't be reproduced. History sends the codes the earlier takes were generated from (`history_codes` `generated`, the default; `reencode` sends their audio for the server to encode). The stall guard (`stall_guard_s`, 3 seconds by default, 0 is off) re-renders a chunk with a pause longer than that inside its speech, up to twice, and keeps the best take. A voice's own `pause_cap_s` (its narrator's longest pause; `crucible voices pause-cap <voice> <seconds>`) raises that limit, source `voice`, and a pause still over it is trimmed to it, listed in the chunk's `pause_cuts`; with the stall guard off nothing is trimmed. The truncation guard (`truncation_guard`, on by default, false is off) re-renders a chunk too short for its text, up to three times; `done`'s `truncation` is `{guard, retaken: [{index, chars, first_seconds, seconds, usual_chars_per_sec, retakes, still_short}], still_short: [index, ...]}`. On a Mac, `mlx_weights` (`4bit`, the default, or `8bit`) picks the MLX weights Drama 3 runs.

- `take` has no default: it is a rung of the voice's retake ladder (`takes` on GET /v1/voices). Chunk indexes must be unique and text not blank.
- `history` (Drama 3) renders each chapter's chunks in order, each one generated with the chapter's accepted takes so far (`previous`: the last; `anchor+previous`: the first and the last). Chunks carry `chapter`; history never crosses one. Null uses `[tts.drama3] history` (PUT /v1/settings/tts/drama3), default none; GET /v1/voices lists the `history_modes` a voice takes and `target_chars`, the length to pack toward. Resume a chapter with `previous`: its last accepted take as text plus an input file. Resume a book by gaps (lane_scope book) by sending only the missing chunks: `previous` holds one `{role: anchor}` seed (the book-wide anchor; no anchor chunk is rendered) and, per gap, a `{role: previous, before: <the gap's first index>}` seed. Each gap starts a lane from its seed; a long gap splits into further lanes (their first chunk gets the anchor alone); no lane crosses gaps. A `before` not in the job is refused `history_seed_not_in_job`, one that is not a gap's first chunk `history_seed_not_a_gap_start`, and a seed whose input is missing `history_seed_input_missing`. Without an anchor seed the job's first chunk is the anchor, and `done.lanes[].anchor_note` says so.
- `history` `anchor` generates EVERY chunk with one real recording of the narrator as its only earlier take: never a generated take, no previous take, no lanes, all chunks independent and as wide as `width` allows. The recording is the job's `previous` seed with role `anchor` (text plus an input file; no other seed is allowed), else the voice's stored anchor clip (GET /v1/voices `anchor`: `seconds`, `sha256`, `transcript_preview`; set with `crucible voices set-anchor <voice> <wav> --text "<exact transcript>"`, removed with `clear-anchor`; a wav of at most 30 s kept in the voice's own folder, allowed on checkpoint, adapter and zeroshot voices), else the job is refused `anchor_missing`. A curated zero-shot voice is a zeroshot manifest with stored `clips`; `anchor` works on it too.
- `history` `anchor+recent` (CRU-88) generates every chunk with the voice's REAL anchor recordings (book-wide, never dropped, never a generated take) followed by the most recent `history_chunks` accepted takes of its run, oldest first. A voice keeps any number of anchors, most preferred first (`[[voice.anchor]]`; `crucible voices set-anchor <voice> <wav> --text "..." --add` appends one, each clip at most 30 s); `anchors` (an int >= 0 or `all`, default 3; 0 under `anchor+recent` is history only) says how many of them a render feeds, to `anchor` and `anchor+recent` alike; asking for more than the voice has uses what it has. `history_chunks` is an int >= 0 or `max` (as many as fit, from the last 16), default 3. Both are `[tts.drama3]` settings a job may override. Where the context is fixed (sglang on the PC, `[tts.drama3] context_length`) the OLDEST recent takes are dropped until the anchors, the recent takes, the chunk's text and its frame cap fit; a chunk the anchors alone leave no room for fails by name. Lanes and resume seeds work as for `anchor+previous` (a lane's first chunk gets the anchors plus its `before` seed), with no anchor chunk rendered: job seeds with role `anchor` replace the stored anchors. `done.history_use` reports the anchors used of those asked and had, and the recent takes asked vs used per chunk (min, median, max, how many chunks were trimmed).
- A TTS stream (POST /v1/tts/stream, CRU-90) takes `history` and `anchors` too, for a Drama 3 voice only, with its own speed-first defaults and no `[tts.drama3]` setting: `anchors` 1, and history `anchor` when the voice stores an anchor, else `none`. A stream keeps no accepted takes, so it takes only `none` or `anchor` (`previous`, `anchor+previous` and `anchor+recent` are refused `history_with_stream`) and no `history_chunks`. Every row is generated with the anchors; the open answer's `render_options` (and /v1/activity's `streaming.render_options`) give each value, its source (`request` or `default`), and the anchors `available` and `used`.
- Drama 3 render options, each a machine default in `[tts.drama3]` (PUT /v1/settings/tts/drama3, with a note) that a job may override: `engine` (`mlx` \| `audiocpp`; setting `serving_env`, unset is audiocpp), `width` (the MLX batch; setting `max_num_seqs`; audiocpp renders one at a time), `context_length` (a floor; each chunk's context is sized to what it needs and only memory limits it), `history` and `sampling` (`temperature`, `top_p`, `top_k`, over the voice's own). A resident voice started on another engine, width or context floor is reloaded first. top_k is not the same on the two engines: on mlx it caps the main token and the codebook heads take min(top_k, 30); on audiocpp one top_k caps both. 4097 is every main-token candidate. Other engines refuse these options (`option_unsupported`).
- With `anchor+previous` and a width above 1 the job renders in lanes. `lane_scope` `book` (the default; `[tts.drama3] lane_scope`, a job may override it): the job's first chunk is the ONE anchor; the rest splits into `width` contiguous lanes, each in order with the anchor plus its own previous take, which carries across a chapter boundary inside a lane. With at least as many chapters as lanes, whole chapters are grouped into lanes balanced by characters, so every seam is a chapter start (mode `chapters`), unless a lane would carry over 1.5x the average, when it splits by chunks instead; otherwise lanes are cut between chunks, balanced by characters, a seam moving to a chapter start within 10% of a lane's share, else to a chunk marked `paragraph_start: true` within a third (mode `chunks`). `lane_scope` `chapter`: each chapter renders its own anchor and splits the rest into lanes (the width shared over the chapters by length). No lane is shorter than `min_lane_chunks` (`[tts.drama3]`, default 3, a job may override it; lanes of 4 are used where they still fill the width). `done.lanes` gives the plan: `scope`, `mode` (book), `anchor`, `lanes` and `seams` (`{at, chapter_start, paragraph_start}`).
- A chunk that fails is listed in `failed` and does not fail the job; re-submit only those indexes, at the next take if you like.
- `retake: true` needs `band` (`pace_chars_per_sec`, `min_chars_per_sec`, `max_chars_per_sec`, min < pace < max): `retake_without_band`, `band_malformed`.
- `width` (chunks in flight) above the voice's serving width is refused `width_over_serving` on cuda-linux; left out, the engine runs at the width it was started with.
- A `zeroshot` voice must be loaded with `load-voice` first (`voice_kind_unsupported`); to keep it for several jobs, load it inside a queue session. A resident zeroshot voice is never reloaded for a job's Drama 3 options; another `engine` than it runs on is refused `voice_options_differ`.
- Needs ffmpeg on the server (`ffmpeg_missing`).
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "tts",
  "model": "deathstalker",
  "params": {
    "language": "en",
    "take": 0,
    "chunks": [
      {
        "index": 41,
        "text": "He had been walking for some time."
      },
      {
        "index": 42,
        "text": "The road did not appear to end."
      }
    ]
  }
}
```

### `asr`

Transcribes one audio file to timed text with Whisper (faster-whisper on cuda-linux, mlx-whisper on a Mac) or Qwen3-ASR.

*Model:* An ASR id (GET /v1/catalog), e.g. `qwen3-asr-1.7b`, `whisper-large-v3-turbo`, or `qwen3-asr-1.7b-mlx` on a Mac.

**How to prompt it:** [Qwen3-ASR (0.6B, 1.7B): how to use it](/v1/prompting/qwen3-asr.md); [Whisper (large-v3-turbo, tiny): how to use it](/v1/prompting/whisper.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `language` | string | yes | — | The spoken language as an ISO code, e.g. `en`. `auto` asks Whisper to detect it; Qwen3-ASR takes only en, de, fr, es, it, pt, ru, ja, ko, zh or yue. |
| `vad_filter` | boolean | yes | — | true runs faster-whisper's own voice-activity filter; refused on engines without one (mlx-whisper, Qwen3-ASR) and together with `speech_only: true`. |
| `word_timestamps` | boolean | yes | — | true adds `words` with their own start and end seconds to each segment; on Qwen3-ASR it runs the forced aligner after transcription. |
| `initial_prompt` | string or null | no | `null` | Whisper only: text the model is primed with as if it were the transcript so far (a title, the names in it); not blank. |
| `context` | string or null | no | `null` | Qwen3-ASR only: the instruction and vocabulary it reads in its system turn before every piece; at most 8192 characters, not blank. |
| `piece_s` | number or null | no | `null` | Qwen3-ASR only: the longest piece in seconds the audio is cut into, 5 to 180; null is 30. |
| `overlap_s` | number or null | no | `null` | Qwen3-ASR only: seconds of audio each piece also hears on each side, 0 to 5 and under half a piece; null is 0.4 with word timestamps, else 0. Above 0 needs `word_timestamps`. |
| `speech_only` | boolean or null | no | `null` | true takes stretches without speech out before transcribing and lists them in the transcript's `removed`, keeping the original timeline. Null follows `not vad_filter`, so it is on unless `vad_filter` is true. |
| `speech_threshold` | number or null | no | `null` | With `speech_only`: the detector score at which a frame counts as speech, 0.1 to 0.7 (lower keeps more); null is 0.3. |
| `speech_pad_s` | number or null | no | `null` | With `speech_only`: seconds of audio kept either side of speech, 0.1 to 2; null is 0.3. |
| `speech_min_gap_s` | number or null | no | `null` | With `speech_only`: the shortest stretch without speech that is taken out, in seconds, 1 to 60; null is 2. |
| `resume` | string or null | no | `null` | The `resume_id` of an earlier run of this same job, to read its finished pieces back instead of redoing them. Qwen3-ASR only (`resume_unsupported` on Whisper). |

*Inputs:* Exactly one audio file in any format ffmpeg decodes (m4b, mp3, FLAC, WAV, …); the server decodes it.

*Returns:* `transcript.json`: the model and revision, the language, `duration_s`, and `segments` (`start`, `end` in seconds, `text`, and `words` with their own times when `word_timestamps` is true); with `speech_only`, the stretches taken out are listed in `removed`. Qwen3-ASR with word timestamps first publishes `transcript.text.json` (each piece's text before alignment). A Qwen3-ASR job's `done` event gives `context_echo_pieces` and `decode_loop_pieces`.

- `language`, `vad_filter` and `word_timestamps` are required. Qwen3-ASR takes one of en, de, fr, es, it, pt, ru, ja, ko, zh, yue (`language_unsupported_by_engine`); `"auto"` is Whisper's only.
- Engine-specific knobs are refused on the other engine by name: `initial_prompt` is Whisper's, `context`, `piece_s` and `overlap_s` Qwen3-ASR's; `vad_filter: true` only on faster-whisper; `overlap_s` > 0 needs `word_timestamps`.
- `speech_only` (Crucible's speech detector) defaults to the opposite of `vad_filter`, so it is ON unless you send `vad_filter: true`; send `speech_only: false` to transcribe every stretch. Its knobs (`speech_threshold`, `speech_pad_s`, `speech_min_gap_s`) are refused without it.
- Qwen3-ASR keeps a resume journal: the submit answers `resume_id` beside `job_id`; after a failure or cancel, submit the same job with `params.resume` set to it (docs/RESUMABLE-JOBS.md). Whisper refuses `resume` (`resume_unsupported`).
- More than one input is `invalid_inputs`.
- Pieces decode 8 at a time on cuda-linux and one at a time on a Mac; each job loads its own engine. See Throughput.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "asr",
  "model": "qwen3-asr-1.7b",
  "params": {
    "language": "en",
    "vad_filter": false,
    "word_timestamps": true
  },
  "inputs": {
    "chapter.m4b": {
      "blob_id": "<from POST /v1/uploads>"
    }
  }
}
```

### `align`

Forced alignment: places known text in time inside short audio windows with Qwen3-ForcedAligner, one window per chunk, all in one job.

*Model:* An aligner id (GET /v1/catalog): `qwen3-aligner`.

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `language` | string | yes | — | The spoken language as an ISO code: en, de, fr, es, it, pt, ru, ja, ko, zh or yue. Anything else is refused; there is no fallback to English. |
| `chunks` | array of AlignChunk | yes | — | One per audio input, each window at most 300 s; at least one, indexes unique. |

*Inputs:* One audio file per chunk, named `<index>.<ext>` (e.g. `0.flac`), each at most 300 s, any format ffmpeg decodes. Every chunk needs a file and every file a chunk.

*Returns:* `alignment.json`: model, revision, language, and `chunks`, each `{index, items: [{text, start, end}]}` in seconds from that window's start, or `{index, error}`. Items are the model's own tokens, not your words. A `cue` event goes out as each chunk lands. The `done` event gives `chunks`, `failed` (the failed indexes) and `resident` (what is on the card as the job ends: the model while a session, a claim, a chat or a waiting call holds the card, otherwise null, because the server took it off first and said so in a `note`).

- `language` is one of en, de, fr, es, it, pt, ru, ja, ko, zh, yue; there is no fallback to English.
- A chunk that fails is reported alone in `failed`; the job still ends `done`.
- Cutting a long recording into windows is the caller's job; for a whole audiobook use `align-longform`.
- Needs ffmpeg on the server (`ffmpeg_missing`).
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "align",
  "model": "qwen3-aligner",
  "params": {
    "language": "en",
    "chunks": [
      {
        "index": 0,
        "text": "He had been walking for some time."
      }
    ]
  },
  "inputs": {
    "0.flac": {
      "blob_id": "<from POST /v1/uploads>"
    }
  }
}
```

### `unload-aligner`

Takes the resident aligner off the card now, whichever job put it there (align).

*Model:* The id of the aligner that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `aligner_not_resident` when that id is not the resident aligner; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-aligner",
  "model": "qwen3-aligner",
  "params": {}
}
```

### `align-longform`

Aligns a whole audiobook to its book text: a rough faster-whisper transcript places each sentence, then Qwen3-ForcedAligner places the words, and out comes a WebVTT with one cue per sentence.

*Model:* The aligner id (GET /v1/catalog): `qwen3-aligner`. The rough pass's Whisper model is `params.rough_model`.

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `language` | string | yes | — | The narration's language as an ISO code: en, de, fr, es, it, pt, ru, ja, ko, zh or yue; anything else is refused. |
| `sentences` | array of LongformSentence | yes | — | The whole book, one row per sentence, in reading order; not empty. |
| `rough_model` | string | no | `'small'` | The faster-whisper ASR id for the rough transcript that places each sentence, e.g. `whisper-large-v3-turbo`; it must be installed here. The default `small` names no shipped manifest (`unknown_rough_model`), so send one. |
| `chunk_s` | number | no | `240.0` | Seconds of audio per window the aligner places words in; above 0 and at most 300, the aligner's limit. |
| `hole_min_s` | number | no | `2.0` | Seconds, 0 or more. Accepted and checked, but not read by this build's stages. |
| `snap_silence_s` | number | no | `0.35` | Seconds, 0 or more. Accepted and checked, but not read by this build's stages. |
| `silence_source` | string | no | `'decoded'` | Only `decoded` (the audio this job was given) is accepted; any other value is refused. |

*Inputs:* Exactly one audio file, the whole audiobook (the m4b as it is). The book never crosses: its sentences are in `params.sentences`.

*Returns:* `alignment.vtt` (a cue per placed sentence; `kind: "heading"` cues carry a `NOTE heading`) and `align-report.json` (`sentences`, `placed`, `dropped`, `rate_tokens_per_second`, `chunks`, `capped`, `duration_s`, `rough_model`, `aligner`). Progress events name the stage: `transcribe`, `coarse-align`, `align`, `write`.

- Send `rough_model`: it names a faster-whisper ASR manifest installed on this server (e.g. `whisper-large-v3-turbo`, `whisper-tiny`). The default, `small`, names no manifest this build ships, so leaving it out is refused `unknown_rough_model`; `rough_model_not_installed` and `rough_model_not_on_this_backend` are the other refusals.
- Sentence indexes must be unique and in reading order, and text not blank.
- `chunk_s` (default 240) is at most 300, the aligner's window.
- `nothing_narrated` / `no_cues` mean no sentence could be placed: the wrong book or the wrong language.

```json
{
  "type": "align-longform",
  "model": "qwen3-aligner",
  "params": {
    "language": "en",
    "rough_model": "whisper-large-v3-turbo",
    "sentences": [
      {
        "index": 0,
        "text": "Chapter One",
        "kind": "heading"
      },
      {
        "index": 1,
        "text": "He had been walking for some time."
      }
    ]
  },
  "inputs": {
    "book.m4b": {
      "blob_id": "<from POST /v1/uploads>"
    }
  }
}
```

### `rvc`

Voice conversion: re-voices every input through an RVC model, keeping each input's container, sample format and exact duration.

*Model:* An RVC voice id (GET /v1/catalog), e.g. `sigma`, `deathstalker-rvc-v3`.

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `index_rate` | number | yes | — | How much of the model's .index feature retrieval is blended in, 0 to 1; a model with no .index takes only 0 (`model_has_no_index`). |
| `protect_rate` | number | yes | — | Consonant and breath protection, 0 to 0.5, inverted: lower protects more and 0.5 turns it off. Only matters when retrieval runs. |
| `n_semitones` | integer | yes | — | Pitch shift in semitones, -24 to 24. |
| `f0_method` | string or null | no | `null` | The pitch extractor urvc uses, e.g. `rmvpe`; null leaves urvc's own default. |
| `hop_length` | integer or null | no | `null` | urvc's pitch-extraction hop length in samples, 1 to 512; null leaves urvc's own default. |
| `piece_s` | number or null | no | `null` | The longest piece in seconds a long input is cut into at quiet points, 10 to 600; null is 60. Memory is bounded by a piece. |
| `overlap_s` | number or null | no | `null` | Seconds of real audio converted on each side of a piece and then dropped, 0 to 5 and under half a piece; null is 0.5. |
| `crossfade_s` | number or null | no | `null` | The fade in seconds at each seam, 0 to 1 and at most twice `overlap_s`; null is 0.02. |
| `output_rate` | `'native'` or `'input'` | no | `'native'` | `native`: the higher of the input's rate and the rate urvc writes (48 kHz for the published models); `input`: the input's rate. |
| `output_channels` | `'input'` or `'mono'` | no | `'input'` | `input`: the input's channel count, the one converted voice in every channel; `mono`: one channel. |

*Inputs:* One or more audio files of any length (WAV, FLAC, OGG, MP3 or AIFF, read from the bytes, so names need no extension). Each is converted on its own.

*Returns:* One artifact per input, under the input's name, in its container and sample format (a WAV past 4 GiB comes back RF64), at `output_rate` (`native`: max of the input rate and the model's, 48 kHz for the published models; `input`: the input's) and `output_channels` (`input` or `mono`). The `done` event gives `files`, `pieces`, `model_name`, and `outputs`: per input its `frames`, `sample_rate`, `channels`, `format` and `subtype`.

- `index_rate`, `protect_rate` and `n_semitones` are required. `protect_rate` is inverted: lower protects more, 0.5 turns protection off.
- A model with no .index refuses `index_rate` above 0 (`model_has_no_index`).
- Long inputs are cut at quiet points into pieces of `piece_s` (default 60, 10 to 600) with `overlap_s` each side (default 0.5, under half a piece) and joined with a `crossfade_s` fade (default 0.02, at most twice the overlap), so a 12-hour master can be sent whole.
- A stereo input gets one converted voice in both channels; it is not a per-channel conversion.
- If any input produces no output the job fails `rvc_output_missing`, naming them.
- Needs ffmpeg and ffprobe on the server (`ffmpeg_missing`).
- Send many files as one job: up to 96 pieces share one conversion process and one load of the voice. See Throughput.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "rvc",
  "model": "sigma",
  "params": {
    "index_rate": 0.3,
    "protect_rate": 0.1,
    "n_semitones": -2,
    "f0_method": "rmvpe"
  },
  "inputs": {
    "c000.flac": {
      "blob_id": "<from POST /v1/uploads>"
    }
  }
}
```

### `denoise`

Separates audio into stems with a source-separation model: `vocals-roformer` splits vocals from the instrumental, `instrumental-roformer-becruily` and `instrumental-roformer-unwa-v1e` split the instrumental from the vocals (the instrumental is their target), `bleed-suppressor-roformer` cleans the voice left in an instrumental, and `denoise-roformer` splits dry speech from noise. `resemble-denoise` is not a separator: it is Resemble Enhance's denoiser stage, one mono FLAC of the speech with the noise taken out, on the GPU or the CPU.

*Model:* A separator id: `vocals-roformer`, `instrumental-roformer-becruily`, `instrumental-roformer-unwa-v1e`, `bleed-suppressor-roformer`, `denoise-roformer` or `resemble-denoise` (GET /v1/catalog lists them and whether each is installed).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `stems` | `'primary'` or `'all'` | no | `'primary'` | "primary" returns only the separator's answer (the vocals, the dry voice); "all" also returns what was separated from it (the instrumental, the noise), the primary first. |
| `format` | `'wav'` or `'flac'` or `'mp3'` | no | `'wav'` | Every stem's container: "wav" (the default, the separator's own 16-bit WAV), "flac" (24-bit) or "mp3" (192 kbps CBR), as an audio job writes them. The separator always works on lossless audio; this is the one encode. Not taken by `resemble-denoise`, which always writes mono FLAC. |
| `device` | `'gpu'` or `'cpu'` | no | `'gpu'` | `resemble-denoise` only. "gpu" (the default) runs on the GPU: CUDA on cuda-linux, MPS on mlx-darwin. With the card busy the job waits in the queue like any GPU job; it never drops to the CPU. "cpu" runs on the CPU and takes no card: it holds none of the card's memory, so it may run beside GPU work and while the GPU must stay idle. There is no "auto". The separators run on the GPU only and refuse "cpu" (`denoise_param_unsupported`). |
| `rate` | `'input'` or `44100` | no | `'input'` | `resemble-denoise` only: the answer's sample rate. "input" (the default) returns the input's own rate and exactly its frame count (a stereo or 48 kHz input comes back mono at 48 kHz, as many frames as it had); 44100 returns the model's own 44.1 kHz and the frames that makes of the input. The separators refuse it (`denoise_param_unsupported`). |
| `hop_s` | number or null | no | `null` | Seconds between the starts of two of the separator's windows (11 s for most separators, 8 s for `denoise-roformer` and `bleed-suppressor-roformer`). Smaller means more windows over every sample, so window seams and bleed are averaged out, and proportionally more time. From 0.5 up to the separator's own default, which is what a job that sends none runs at (8 for every separator here); outside that is refused `denoise_hop_out_of_range`. Not taken by `resemble-denoise` (`denoise_param_unsupported`). |

*Inputs:* Exactly one audio file in any format ffmpeg decodes (WAV, FLAC, mp3, m4a, a video's sound...) at any rate. A WAV or FLAC at the separator's own rate (44100 Hz) goes to it as sent; anything else is decoded with the server's ffmpeg and resampled to 44100 Hz first. Another job's held artifact is an input as it is: `{"artifact": {"job_id", "name"}}`.

*Returns:* Stems at the input's own sample rate and exactly its frame count, so they line up sample for sample with what was sent (a 48 kHz song comes back 48 kHz). `stems: "primary"` (the default) returns only the primary stem; `stems: "all"` returns every stem, the primary first. The stems by separator, primary then the other: `vocals-roformer` `…_(vocals)_…` (the vocals) then `…_(other)_…` (the instrumental); `instrumental-roformer-becruily` `…_(Instrumental)_…` then `…_(Vocals)_…`; `instrumental-roformer-unwa-v1e` `…_(other)_…` (the instrumental) then `…_(vocals)_…`; `bleed-suppressor-roformer` `…_(Instrumental)_…` (cleaned) then `…_(Bleed)_…` (what it took out); `denoise-roformer` `…_(dry)_…` then `…_(other)_…`. `format` is every stem's container: `wav` (the default), `flac` or `mp3`, encoded as an audio job's are. The `done` event names `primary_stem`, says what it and the other stem are (`primary_is`, `secondary_is`), lists `stems`, and gives `format`, `sample_rate`, `frames`, `input` (codec, container, rate, frames, channels), `separated` (the rate and frames the separator worked at, whether the input was decoded and resampled, and that said in a sentence; `hop_s` the run used, `hop_s_default`, the model's `window_s`, and `windows_said`), `separate_seconds` and `load_seconds`. `resemble-denoise` returns one stem, `…_(denoised)_resemble-denoise.flac`: mono, 24-bit FLAC, at the input's own rate with exactly its frame count when `rate` is `"input"` (the default; a stereo input is averaged to mono, and the job fails `denoise_length_changed` rather than return another length), or at 44100 Hz with the model's own frame count when `rate` is `44100`. Its `done` event has the same `primary_stem`, `stems`, `sample_rate`, `frames`, `channels`, `format` (always `flac`), `input` and `load_seconds`, with `denoised` (`device` it ran on, `device_asked`, `rate`, the `model_rate` and `model_frames` before the rate was restored, whether it was `decoded` and `downmixed`, the answer's `peak` before clipping, and `said` in a sentence) and `separate_seconds` for the time in the model.

- The separator always works on lossless audio at its own rate; the one lossy encode (`format: "mp3"`) is of the finished stem. A resampled input has every stem resampled back to its rate and frames.
- Needs ffmpeg and ffprobe on the server (`ffmpeg_missing`); `crucible install rvc` places them.
- A stem the separator finds silent (a clean instrumental's vocals) comes back as digital silence, named in `separated.silent_stems`.
- A model not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- `vocals` means every voice in the track, singing included.
- A YuE2 instrumental: a separator checks it, it never fixes it. `vocals-roformer` reliably says whether a seed sang (its `(vocals)` stem is silent, in `separated.silent_stems`, when nothing was sung). A seed that sang is rendered again with another seed. Removing the voice with a separator does not fix the track: never keep a separator's instrumental stem in its place.
- `hop_s` trades time for quality: the separator runs on one window at a time (11 s; 8 s for `denoise-roformer` and `bleed-suppressor-roformer`), one every `hop_s` seconds, and averages where they overlap. The default (8) puts about 1.4 windows over each sample of an 11 s model; 2 puts 5.5 and takes about 4x as long. From 0.5 to the separator's default; anything else is refused `denoise_hop_out_of_range`. It is the job's, so one loaded separator serves jobs at different hops with no reload.
- `bleed-suppressor-roformer` is a second pass: send it an instrumental another separator made (by reference to a held denoise job's stem) and keep its `(Instrumental)`.
- The instrumental separators and the bleed suppressor state no licence of their own; the mirror they are pinned from is MIT-tagged as a whole. Each manifest's `licence` says exactly that.
- The separator stays loaded between jobs; send a file whole rather than in chunks. See Throughput.
- `resemble-denoise` (Resemble Enhance's denoiser stage; its generative `enhance` stage is never run, it distorts a voice) takes `device` and `rate` and refuses `stems`, `hop_s` and any `format` but `flac` by name (`denoise_param_unsupported`); the separators refuse `rate` and `device: "cpu"` the same way. It works in mono at 44.1 kHz, takes any rate ffmpeg decodes, and resamples inside the job: `rate: "input"` (the default) answers at the input's rate and exactly its frame count, `rate: 44100` at the model's.
- `device: "gpu"` (the default) is CUDA on cuda-linux and MPS on mlx-darwin. There is no `auto` and no fallback: with the card busy the job waits in the queue like any GPU job, and never runs on the CPU. `device: "cpu"` runs in a worker of its own that cannot see the GPU, makes nothing resident, counts against no card budget and does not clear the card after it, so it runs beside a GPU job (the side lane, with no memory or utilization weighing) and while the GPU must stay idle. Beside a job the side lane does not take (an LLM, a voice) it still waits for the lane; only one job runs beside the lane's at a time.
- `resemble-denoise` shares the `rvc` env (`crucible install rvc`; an env built before CRU-79 needs it run again) and its weights are pulled with `crucible denoise pull resemble-denoise` (713 MB, MIT).

```json
{
  "type": "denoise",
  "model": "vocals-roformer",
  "params": {
    "stems": "all",
    "format": "mp3"
  },
  "inputs": {
    "song.flac": {
      "artifact": {
        "job_id": "<a held audio job>",
        "name": "audio.flac"
      }
    }
  }
}
```

### `unload-denoiser`

Takes the resident separator off the card now, whichever job put it there (denoise).

*Model:* The id of the separator that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `separator_not_resident` when that id is not the resident separator; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-denoiser",
  "model": "vocals-roformer",
  "params": {}
}
```

### `image`

Makes one picture from a prompt (text-to-image), redraws an input picture (image-to-image), or regenerates the masked region of one (inpainting and outpainting).

*Model:* An image model id (GET /v1/catalog): `qwen-image-2.1`, or `dreamshaper-xl-lightning` (CUDA, 8 GiB cards). Leave it out for the model this server registered for the verb, the biggest its card holds.

**How to prompt it:** [Qwen-Image 2.1: how to prompt it](/v1/prompting/qwen-image-2.1.md); [DreamShaper XL Lightning: how to prompt it](/v1/prompting/dreamshaper-xl-lightning.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `prompt` | string | yes | — | The picture to make, described in full (docs/IMAGE.md); not blank. |
| `negative_prompt` | string or null | no | `null` | What to guide away from; only read, and only allowed, with guidance above 1.0. Null takes the model's default negative prompt where it has one (dreamshaper-xl-lightning's says no text). |
| `width` | integer or null | no | `null` | Pixels, 256 to 2048, a multiple of 16 (32 on cuda-linux); width x height at most 1,048,576. Null with height null is the model's native size (1024x1024 for both models today). |
| `height` | integer or null | no | `null` | Pixels, 256 to 2048, a multiple of 16 (32 on cuda-linux); width x height at most 1,048,576. Null with width null is the model's native size. |
| `seed` | integer or null | no | `null` | 0 to 4294967295; null lets the server choose one and report it. The same seed and params give the same picture on the same backend. |
| `steps` | integer or null | no | `null` | Denoising steps, 1 to 100; fewer is faster and rougher. Null is the model's default (qwen-image-2.1 40, dreamshaper-xl-lightning 6). |
| `guidance` | number or null | no | `null` | 1.0 to 10.0. Above 1.0 runs classifier-free guidance (two passes per step) and needs a negative prompt, sent or the model's default. Null is the model's default (qwen-image-2.1 1.0, dreamshaper-xl-lightning 2.0). |
| `image_strength` | number or null | no | `null` | Image-to-image: how much of the one input image survives, between 0 and 1 (useful range 0.03 to 0.3). With `mask` it is optional and applies to the masked region only. |
| `mask` | string or null | no | `null` | Inpainting and outpainting: the name of the input that carries the mask (white, 128 and up, is regenerated). The job then carries exactly the image and the mask. |
| `mask_blur` | integer or null | no | `null` | Pixels inside the mask's edge over which the new picture fades into the kept one, 0 to 256; only with `mask`, where null is 8. |

*Inputs:* None for text-to-image. Exactly one PNG, JPEG or WebP with `image_strength`. With `mask`, exactly two: the image and the mask, `mask` naming the mask input; the mask is the image's exact size, white (128 and up) is regenerated.

*Returns:* `image.png`, and with a mask also `generated.png` (the model's picture before the paste-back). The `done` event gives `image`, every effective parameter (seed included) plus timings and memory, and `resident` (what is on the card as the job ends: the model while a session, a claim, a chat or a waiting call holds the card, otherwise null, because the server took it off first and said so in a `note`).

- Width and height are 256 to 2048 and multiples of 16 (32 on cuda-linux, `image_size_not_supported`), at most 1,048,576 pixels (`image_too_large`). Left out (both), the model's native size.
- Steps, guidance and the negative prompt default to the model's (GET /v1/playground, each image page's `facts`). Guidance above 1.0 needs a negative prompt, sent or the model's default, and a negative prompt needs guidance above 1.0; `mask_blur` needs `mask`.
- `dreamshaper-xl-lightning` takes no input image or mask (`image_to_image_unsupported`, `inpaint_unsupported`).
- Inputs that do not match the mode are `invalid_inputs`; a mask of a different size is `mask_size_mismatch`, one with no white `mask_empty`.
- The seed reproduces a picture on the same backend only.
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "image",
  "model": "qwen-image-2.1",
  "params": {
    "prompt": "An ordinary documentary photograph of a kitchen table with one red apple on it, natural window light. No text.",
    "width": 1280,
    "height": 720,
    "seed": 1,
    "steps": 40
  }
}
```

### `unload-image`

Takes the resident generator off the card now, whichever job put it there (image or load-image).

*Model:* The id of the generator that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `generator_not_resident` when that id is not the resident generator; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-image",
  "model": "qwen-image-2.1",
  "params": {}
}
```

### `load-image`

Puts an image model on the card and leaves it there, so the first job that uses it starts at once. Nothing is generated.

*Model:* An image model id (GET /v1/catalog): `qwen-image-2.1` or `dreamshaper-xl-lightning`; left out, the one this server registered.

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`, the image model now on the card.

- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-image",
  "model": "qwen-image-2.1",
  "params": {}
}
```

### `audio`

Makes sound from words: sound effects and instrumental music with Stable Audio 3, songs with sung vocals (or instrumentals) with YuE2.

*Model:* An audio model id (GET /v1/catalog): `stable-audio-3-small-sfx` (sound effects), `stable-audio-3-medium` (music), `yue2-3b` (songs).

**How to prompt it:** [YuE2 3B: how to prompt it](/v1/prompting/yue2-3b.md); [Stable Audio 3.0 Medium: how to prompt it](/v1/prompting/stable-audio-3-medium.md); [Stable Audio 3.0 Small SFX: how to prompt it](/v1/prompting/stable-audio-3-small-sfx.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `prompt` | string or null | no | `null` | Sound effects and music (Stable Audio): the sound described (docs/AUDIO.md); required there, refused by a song model. |
| `tags` | string or null | no | `null` | Songs (YuE2): the style as comma-separated genre, instruments, voice, language and tempo; required there, refused by Stable Audio. |
| `lyrics` | string or null | no | `null` | Songs (YuE2): sections tagged [Verse], [Chorus] and so on, separated by blank lines; required unless `instrumental`, where only section tags are allowed. |
| `planning_lyrics` | string or null | no | `null` | Songs (YuE2), with `instrumental` only: lyrics the score is planned from and never sung, so the melody has a sung song's bounded phrases; then it moves to the instrument. Sections tagged [Verse], [Chorus] and so on, at most 36 lines and 2000 characters. Null picks a set from the server's pool by the seed. |
| `planning_set` | string or null | no | `null` | Songs (YuE2), with `instrumental` only and never beside `planning_lyrics` or `lyrics`: the id of the server's pool set to plan the score from (GET /v1/playground lists the ids), so an album can give each track its own structure. Null picks a set by the seed. |
| `negative_prompt` | string or null | no | `null` | Taken only by a model whose manifest lists it; the shipped models refuse it by name. |
| `negative_tags` | string or null | no | `null` | Songs (YuE2), with `cfg` above 1: the style of the song's CFG negative branch, the tags guidance steers AWAY from (e.g. "lead vocals, singing, choir"). The negative is the song's own request with these tags and `negative_lyrics` in place of its own: the same score, cot and seed. Null beside `negative_lyrics` is no tags; both null is YuE2's stock negative, its instruction and the score alone (docs/AUDIO.md "The negative branch"). |
| `negative_lyrics` | string or null | no | `null` | Songs (YuE2), with `cfg` above 1: the lyrics of the song's CFG negative branch, words guidance steers AWAY from, written as YuE2 takes lyrics (sections tagged [Verse], [Chorus] and so on). Null beside `negative_tags` is no lyrics; both null is YuE2's stock negative. |
| `duration_s` | number or null | no | `null` | Seconds of sound, for models that take it (Stable Audio: at most 120 sfx, 380 music); null is the model's default. A song's length follows its lyrics; ask a range with `min_duration_s` and `max_duration_s`. |
| `min_duration_s` | number or null | no | `null` | Songs (YuE2): the short end of a length to aim at, in seconds (30 up to the model's longest). A nudge, never a guarantee: an instrumental planned from the server's pool has its set sized toward the range; a song from the client's words is made as written and the range only recorded. The song is always made in one pass and `audio.length` says where its score landed (docs/AUDIO.md "Song length"). Null: no minimum. |
| `max_duration_s` | number or null | no | `null` | Songs (YuE2): the long end of a length to aim at, in seconds, above `min_duration_s` when both are sent; a nudge as `min_duration_s` is. Null: no maximum beyond the model's own. |
| `seed` | integer or null | no | `null` | 0 to 4294967295; null lets the server choose one and report it. |
| `steps` | integer or null | no | `null` | Denoising steps, for models that take them (Stable Audio, up to its ceiling); null is the model's default. |
| `cfg` | number or null | no | `null` | Guidance toward the tags and lyrics, for models that take it (YuE2, up to its ceiling); above 1 runs the model twice per token. Null is the model's default. |
| `instrumental` | boolean or null | no | `null` | Songs (YuE2): true renders the planned melody on an instrument, so nothing is sung. Null is false. |
| `score` | string or null | no | `null` | Covers (YuE2): the name of the job's input that carries a score (YuE2's two-voice ABC, uploaded or another job's held artifact), rendered instead of a score YuE2 plans. With `instrumental` its Vocal melody moves to the instrument and nothing is sung; without it the melody is sung with `lyrics`, written to the score's phrases. Never beside planning_lyrics, planning_set or a length range (docs/AUDIO.md "Covers"). |
| `chords` | `'keep'` or `'strip'` or null | no | `null` | Covers (YuE2), only beside `score`: keep the score's chord symbols (YuE2 renders with cot `full`, the harmony fixed) or strip them (cot `melody`, the accompaniment free). Null keeps them for an instrumental cover and strips them for a sung one, as YuE2's own skill does. |
| `key` | string or null | no | `null` | Songs (YuE2), planned only (never beside `score`): the key the score is written in, fixed as its `K:` line before YuE2 plans the rest - one of ABC's 15 major keys (Cb Gb Db Ab Eb Bb F C G D A E B F# C#) or 15 minor keys (Abm Ebm Bbm Fm Cm Gm Dm Am Em Bm F#m C#m G#m D#m A#m); no modes. Null: YuE2 chooses (docs/AUDIO.md "Key, meter and tempo"). |
| `meter` | string or null | no | `null` | Songs (YuE2), planned only: the meter, fixed as the score's `M:` line - a fraction such as "4/4", "3/4" or "6/8", 1 to 16 beats over 2, 4, 8 or 16. Null: YuE2 chooses. |
| `bpm` | integer or null | no | `null` | Songs (YuE2), planned only: the tempo in quarter notes a minute, 40 to 240, fixed as the score's `Q:1/4=` line. Null: YuE2 chooses. |
| `format` | `'flac'` or `'wav'` or `'mp3'` | no | `'flac'` | The artifact: `flac` (24-bit), `wav` (24-bit PCM) or `mp3` (192 kbps CBR). |

*Inputs:* None, except a YuE2 cover: exactly one input, the score `score` names (YuE2's two-voice ABC, uploaded or `{"artifact": {"job_id", "name"}}` of a held job). Any other input is `invalid_inputs`.

*Returns:* `audio.flac` (24-bit, the default), `audio.wav` or `audio.mp3` (192 kbps), per `format`; a song adds `score.abc`, the score YuE2 rendered, and a cover `given-score.abc`, the score as it was sent. The `done` event gives `audio`, every effective parameter (seed included) plus timings and memory, and `resident` (what is on the card as the job ends: the model while a session, a claim, a chat or a waiting call holds the card, otherwise null, because the server took it off first and said so in a `note`).

- Which params a model takes is its own: Stable Audio reads `prompt` and takes `duration_s` and `steps`; YuE2 reads `tags` and `lyrics` (sections like `[Verse]`, optional with `instrumental: true`) and takes `cfg`. Anything else is refused `audio_param_unsupported` with the list it does take; a missing one `audio_param_missing`.
- An instrumental sent without `lyrics` plans its score from words it never sings, so its melody has a sung song's bounded phrases: the client's `planning_lyrics`, or a set from YuE2's pool picked by the seed (set number seed mod the pool's size), so the same params and seed plan the same song. `audio.planning_lyrics` in the `done` event (and `settled.planning_lyrics` in a kept request) says which: `{source: pool\|request, id, requested, lyrics}` (docs/AUDIO.md). `planning_set` names a pool set instead (its ids are the `planning_set` options in GET /v1/playground; an unknown one is `planning_set_unknown` with the ids).
- A cover renders a given score instead of planning one (docs/AUDIO.md "Covers"): `score` names the input, `instrumental: true` moves its Vocal melody to the instrument and sings nothing (no `lyrics`), and without it the melody is sung with `lyrics` the client wrote to the score's phrases. `chords` (`keep` or `strip`; null keeps them for an instrumental, strips them for a sung cover) decides cot `full` or `melody`. `planning_lyrics`, `planning_set` and a length range are refused beside a score (`audio_param_conflict`). A score the skill's parser refuses fails the job `score_invalid` before YuE2 loads; one longer than 360 s `score_too_long`; one past the 4096-token planning budget `score_too_many_tokens`. `audio.cover` records the kind, source (`upload` or `reference`), cot, chords, `score_tokens` and `score_seconds`.
- With `cfg` above 1 YuE2 composes against a negative branch: its stock one is its instruction and the score alone. `negative_tags` and `negative_lyrics` (YuE2, either alone) write it instead: the song's own request with those tags and lyrics in place of its own, the same score, cot and seed (the one not sent is empty). The words are the client's; Crucible composes none. Sent with cfg 1, where no negative branch runs, they are refused `audio_param_conflict`. `audio.negative` is `{tags, lyrics}`, or null for the stock negative, and `audio.negative_prefix_tokens` that branch's length (null at cfg 1) (docs/AUDIO.md "The negative branch").
- `key`, `meter` and `bpm` (YuE2, any alone, a planned song only) fix the score's header before YuE2 plans the rest: its `K:` line (one of the 15 major and 15 minor keys ABC spells, e.g. `Em`, `F#m`, `Bb`, `D`; no modes), `M:` line (`n/d`, 1 to 16 beats over 2, 4, 8 or 16) and `Q:1/4=` line (40 to 240). They are written into the one scoring pass as those lines begin, and YuE2 writes everything else - one pass, never a re-plan. Invalid syntax is `invalid_params`; beside `score` (a cover's score has its own header) `audio_param_conflict`. The client parses its own tags; Crucible reads no style text. `audio.header` is `{key, meter, bpm}` as fixed (null where not sent) with `score`: the `K:`, `M:` and `Q:` the rendered score states (docs/AUDIO.md "Key, meter and tempo").
- Past a model's ceiling: `audio_too_long` (120 s sfx, 380 s music), `audio_param_out_of_range`. A song's length follows its lyrics; `min_duration_s` and `max_duration_s` (YuE2, either alone, 30 to 360 s) are a length to aim at, never a guarantee: an instrumental planned from the pool has its set grown or cut by whole sections toward the range before its one score; any other song is made from its words as sent and the range only recorded. A song is always made in one pass and a range never fails it. Every YuE2 song's `done` event carries `audio.length` (`score_seconds`, its score's bars at its tempo; the range; `sized`; the structure; `in_range`) (docs/AUDIO.md "Song length").
- A host with `[audio] low_vram = true` in its config holds only half of YuE2 on the card at a time; Crucible turns it on by itself on a card too small to hold YuE2 whole (an 8 GiB card), and `audio.low_vram` in the `done` event says which ran (docs/AUDIO.md).
- A song's `done` event says how each token stage ended: `audio.decode_stages` gives `scoring` and `composing` their tokens, `cap`, `ended` (`eos`, or `cap` when the model never ended the stage), execution path, `low_vram` and tokens per second, and `audio.stages_at_cap` names the stages that ran to their cap (`[]` when none; null for Stable Audio). A stage at its cap still finishes the job and is never re-run (docs/AUDIO.md).
- The Stable Audio repos are gated: until the licence is accepted on Hugging Face and the server has a token, `409 model_gated` says what to do (docs/AUDIO.md).
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "audio",
  "model": "stable-audio-3-small-sfx",
  "params": {
    "prompt": "TrackType: SFX. A heavy oak door creaks open slowly in a stone hallway, close mic, dry",
    "duration_s": 4,
    "seed": 1
  }
}
```

### `unload-audio`

Takes the resident audio generator off the card now, whichever job put it there (audio or load-audio).

*Model:* The id of the audio generator that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `audio_generator_not_resident` when that id is not the resident audio generator; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-audio",
  "model": "stable-audio-3-medium",
  "params": {}
}
```

### `load-audio`

Puts an audio model on the card and leaves it there, so the first job that uses it starts at once. Nothing is generated.

*Model:* An audio model id (GET /v1/catalog), e.g. `stable-audio-3-small-sfx`.

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`, the audio model now on the card.

- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-audio",
  "model": "stable-audio-3-small-sfx",
  "params": {}
}
```

### `segment`

Makes a mask from a picture: the main subject by itself (`birefnet`, background removal), or the object under your points or inside your box (`sam2.1-hiera-large`).

*Model:* A segment model id (GET /v1/catalog): `birefnet` or `sam2.1-hiera-large`.

**How to prompt it:** [SAM 2.1 Hiera Large: how to use it](/v1/prompting/sam2.1-hiera-large.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `points` | array of SegmentPoint or null | no | `null` | `sam2.1-hiera-large` only: 1 to 64 clicks in the input's pixels, at least one label 1 unless there is a box. `birefnet` refuses it. |
| `box` | array of number or null | no | `null` | `sam2.1-hiera-large` only: [x0, y0, x1, y1] in the input's pixels, top-left first, x1 > x0 and y1 > y0. `birefnet` refuses it. |

*Inputs:* Exactly one PNG, JPEG or WebP of at most 40,000,000 pixels.

*Returns:* `mask.png` (8-bit grey, 255 = selected; soft edges from birefnet, hard from SAM) and `cutout.png` (the input as RGBA with the mask as alpha), both at the input's size. The `done` event gives `segment` (effective parameters, `score`, `coverage`, timings, memory) and `resident` (what is on the card as the job ends: the model while a session, a claim, a chat or a waiting call holds the card, otherwise null, because the server took it off first and said so in a `note`).

- `birefnet` takes no params (`segment_param_unsupported`); `sam2.1-hiera-large` needs `points` (1 to 64, `label` 1 keeps, 0 leaves out), `box` `[x0, y0, x1, y1]`, or both (`segment_param_missing`).
- Coordinates are the input's stored pixels from the top-left; EXIF orientation is not applied. Outside the picture is `segment_prompt_outside_picture`.
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "segment",
  "model": "sam2.1-hiera-large",
  "params": {
    "points": [
      {
        "x": 412,
        "y": 300,
        "label": 1
      }
    ]
  },
  "inputs": {
    "photo.jpg": {
      "blob_id": "<from POST /v1/uploads>"
    }
  }
}
```

### `unload-segment`

Takes the resident segmenter off the card now, whichever job put it there (segment or load-segment).

*Model:* The id of the segmenter that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `segmenter_not_resident` when that id is not the resident segmenter; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-segment",
  "model": "birefnet",
  "params": {}
}
```

### `load-segment`

Puts a segment model on the card and leaves it there, so the first job that uses it starts at once. Nothing is generated.

*Model:* A segment model id (GET /v1/catalog): `birefnet` or `sam2.1-hiera-large`.

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`, the segment model now on the card.

- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-segment",
  "model": "birefnet",
  "params": {}
}
```

### `video`

Makes a video clip with its own sound from a prompt (text-to-video), or brings a start picture to life (image-to-video), with LTX-2.5; on a Mac also makes the picture to a supplied soundtrack (audio-to-video), lips in sync, or (`ltx-2.3-dubit`) re-makes a reference video so its speaker says a new line (lip-dub).

*Model:* A video model id (GET /v1/catalog): `ltx-2.5-distilled`, or `ltx-2.3-dubit` (lip-dub, the Mac only).

**How to prompt it:** [LTX-2.5 Distilled: how to prompt it](/v1/prompting/ltx-2.5-distilled.md); [LTX-2.3 Dub-It: how to prompt it](/v1/prompting/ltx-2.3-dubit.md).

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `prompt` | string | yes | — | The shot, the motion, the light and the sound, in one paragraph (docs/VIDEO.md); not blank. |
| `negative_prompt` | string or null | no | `null` | Refused by name (`video_param_unsupported`): the distilled checkpoint runs without guidance and would never read it. |
| `width` | integer or null | no | `null` | Frame width in pixels, sent with `height` or not at all (null: the model's default, 1280x704). A multiple of 32 (64 on a Mac), sides 256 to 1280, at most 901,120 pixels. |
| `height` | integer or null | no | `null` | Frame height in pixels, sent with `width` or not at all; the same rules as `width`. |
| `duration_s` | number or null | no | `null` | Seconds of clip, rounded to the model's 8k+1 frame grid; null is the model's default (5), or with a soundtrack input the soundtrack's own length rounded down onto the grid. Not with `num_frames`. |
| `num_frames` | integer or null | no | `null` | The exact frame count instead of `duration_s`; must be 8k+1 (49, 97, 121, …). |
| `fps` | integer or null | no | `null` | Frames per second, 24 or 25 for ltx-2.5-distilled; null is the model's default (24). |
| `seed` | integer or null | no | `null` | 0 to 4294967295; null lets the server choose one and report it. A seed reproduces a clip on the machine that made it. |
| `steps` | integer or null | no | `null` | Must equal the model's fixed step count (8 for the distilled checkpoint) or be left out; any other value is refused. |
| `audio` | boolean | no | `True` | false makes a silent clip: the sound is generated with the picture but not decoded. Refused with a soundtrack input, which is the clip's sound, and by a lip-dub model, whose sound is the new line. |
| `reference_strength` | number or null | no | `null` | Lip-dub models only (ltx-2.3-dubit): how strongly the reference video holds the picture outside the mouth, above 0 and at most 1; null is 1.0, Lightricks' recipe. Refused by every other model. |

*Inputs:* Told apart by their bytes, names free: at most one PNG, JPEG or WebP picture (the first frame, cropped to the clip's shape and resized) and at most one WAV, FLAC, MP3 or Ogg soundtrack (the clip's sound, held fixed while the picture is made to it; the Mac only). None for text-to-video. A lip-dub model takes exactly one MP4, MOV, WebM or Matroska reference video, with its sound.

*Returns:* `video.mp4`: H.264 (yuv420p) with AAC stereo at 48 kHz, faststart. The `done` event gives `video`, every effective parameter (mode, size, `num_frames`, `fps`, `duration_s`, seed, …) plus timings and GPU-busy figures, `soundtrack` (what of a supplied soundtrack the clip used: `total_s`, `used_s`; null without one), and `resident` (what is on the card as the job ends: the model while a session, a claim, a chat or a waiting call holds the card, otherwise null, because the server took it off first and said so in a `note`).

- Send `width` and `height` together or neither (default 1280x704); `duration_s` or `num_frames`, not both. `num_frames` is 8k+1 (`video_frames_not_supported`).
- Every limit is refused by name before anything loads: `video_size_not_supported` (multiples of 32, 64 on a Mac; sides 256 to 1280), `video_too_large`, `video_too_long`, and `video_param_unsupported` (`negative_prompt`, `steps` other than 8, `fps` other than 24 or 25). docs/VIDEO.md has the per-backend figures.
- With a soundtrack and no `duration_s` or `num_frames` the clip is as long as the soundtrack, rounded down to the frame grid; a shorter clip uses its first part. Refused by name: `audio_to_video_unsupported` (the PC's arm), `video_soundtrack_too_short` (a clip longer than its soundtrack), `video_param_unsupported` (`audio` false with a soundtrack), `invalid_inputs` (two pictures, two soundtracks, or anything else).
- Lip-dub (`ltx-2.3-dubit`): the clip is the reference's frame count rounded down to 8k+1 at its own frame rate, at most 193 frames; refused by name: `video_reference_too_long` (never cut), `video_reference_too_short`, `video_reference_no_audio`, `video_reference_no_video`, `video_param_unsupported` (`duration_s`, `num_frames`, `fps`, `audio` false), and `backend_unsupported` on the PC. `done.video.reference` and `lora` say what it kept and ran with.
- The model repo is gated: `409 model_gated` says how to accept the licence.
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "video",
  "model": "ltx-2.5-distilled",
  "params": {
    "prompt": "A red fox trots through fresh snow at dawn, the camera tracking alongside at knee height; each step crunches.",
    "width": 1280,
    "height": 704,
    "duration_s": 5
  }
}
```

### `unload-video`

Takes the resident video generator off the card now, whichever job put it there (video or load-video).

*Model:* The id of the video generator that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `video_generator_not_resident` when that id is not the resident video generator; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-video",
  "model": "ltx-2.5-distilled",
  "params": {}
}
```

### `load-video`

Puts a video model on the card and leaves it there, so the first job that uses it starts at once. Nothing is generated.

*Model:* A video model id (GET /v1/catalog): `ltx-2.5-distilled`.

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`, the video model now on the card.

- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-video",
  "model": "ltx-2.5-distilled",
  "params": {}
}
```

### `score`

Transcribes a recorded song into a YuE2-native ABC score with SheetSage2: the melodies (and, with `keep_harmony`, the chords), YuE2's section labels, and the form YuE2 plays an instrumental cover from.

*Model:* A score model id (GET /v1/catalog): `sheetsage2`.

**Params**

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `keep_harmony` | boolean | no | `False` | True keeps the chords: SheetSage2's `full` task, chord symbols in the score's Vocal voice. False (the default, as YuE's cover skill does it) is the `melody-full` task: both melodies, no chords, and YuE2 harmonises the cover itself. |
| `start_s` | number | no | `0.0` | Seconds into the recording to start at; 0 is its start. |
| `max_seconds` | number or null | no | `null` | Transcribe at most this many seconds from `start_s`; null is to the end. At most the model's ceiling (360 s for sheetsage2), which also bounds a recording sent whole. |

*Inputs:* Exactly one recording in any format ffmpeg decodes (WAV, FLAC, MP3, M4A, OGG, a video's audio track), at most 360 s after `start_s` and `max_seconds` crop it.

*Returns:* `score.abc` (the YuE2-native score, its Vocal voice singing), `instrumental.abc` (the same with the sung melody moved to the instrument voice; the form YuE2's validator passed), `sheetsage2.abc` (SheetSage2's score as it came out), `transcription.mid` (SheetSage2's playback MIDI) and `score.json` (the report). The `done` event gives `score`, the same report: SheetSage2's warnings, each window's tokens and whether it reached its 5,120-token limit, every label decision, the checks, each score's nominal seconds, bars and characters, peak memory and seconds; and `resident` (what is on the card as the job ends: the model while a session, a claim, a chat or a waiting call holds the card, otherwise null, because the server took it off first and said so in a `note`).

- Refused by name before the model loads: `invalid_inputs` (not exactly one input), `audio_undecodable` (ffmpeg cannot read it), `audio_too_short` (less than SheetSage2's 1,025 samples, e.g. `start_s` past the end), `audio_too_long` (past 360 s, the longest song YuE2 composes; also `max_seconds` above it). Needs ffmpeg on the server (`ffmpeg_missing`).
- SheetSage2's section labels (`silence`, `post-chorus`, `rap`, `solo`, ...) are mapped onto YuE2's eight and repeats merged; every decision is in `score.yue2_native.labels`. A score that cannot be made native fails `score_label_unknown` or `score_not_yue2_native`, and one SheetSage2 could not write fails `score_not_transcribed`; `sheetsage2.abc` (when there is one) and `score.json` stay with the failed job.
- Loading it takes whatever is resident off the card, a YuE2 included.
- SheetSage2 and its encoder are CC BY-NC 4.0: non-commercial use only (docs/SCORE.md).
- The model comes off the card when the job ends unless something holds it. To run several jobs without a reload between them, open a queue session first (POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.

```json
{
  "type": "score",
  "model": "sheetsage2",
  "params": {
    "keep_harmony": false
  },
  "inputs": {
    "song.mp3": {
      "blob_id": "<from POST /v1/uploads>"
    }
  }
}
```

### `unload-score`

Takes the resident score transcriber off the card now, whichever job put it there (score or load-score).

*Model:* The id of the score transcriber that is resident (GET /v1/activity's `resident`, or the resident rows of GET /v1/catalog).

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`: what is on the card afterwards, normally null.

- Refused 409 `score_transcriber_not_resident` when that id is not the resident score transcriber; the refusal says what is resident instead.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.
- An unload of the subject the server is already clearing is admitted and ends `done`.

```json
{
  "type": "unload-score",
  "model": "sheetsage2",
  "params": {}
}
```

### `load-score`

Puts a score model on the card and leaves it there, so the first job that uses it starts at once. Nothing is generated.

*Model:* A score model id (GET /v1/catalog): `sheetsage2`.

*Params:* none (`{}`).

*Inputs:* None.

*Returns:* No artifacts. The `done` event gives `resident`, the score model now on the card.

- A load that ends `done` leaves the subject resident and held by nothing: the next job to end, a queue session closing or the last chat returning takes it off unless something holds it. Load inside a queue session to keep it for the session.
- A model or env not installed yet is installed on submit where the server allows it: the submit answers 409 `installing`; submit again when it is done.
- Refused 409 `engine_in_use` while something holds the card (a TTS stream session); the refusal names the holder.

```json
{
  "type": "load-score",
  "model": "sheetsage2",
  "params": {}
}
```

## Features

`GET /v1/info` answers `features`, the names below, so an app checks for what it needs instead of comparing versions. A name says the routes and fields exist in this build; whether a job type is enabled on this host is `job_types`. Defined in `crucible/features.py`.

| feature | what it is |
| --- | --- |
| `accelerator` | GET /v1/accelerator: what is on the card and which holders are Crucible's own. |
| `activity` | GET /v1/activity: what the server is doing, in one read. |
| `align` | The `align` job: words placed on audio, chunk by chunk. |
| `align.longform` | The `align-longform` job: a whole book's text aligned to its audio, with cues. |
| `asr` | The `asr` job: speech to text. |
| `audio` | The `audio` job: sound effects, music and songs (docs/AUDIO.md). |
| `catalog` | GET /v1/catalog and DELETE /v1/catalog/{kind}/{id}: what this build can serve, what is on disk, and reclaiming it. |
| `chat` | POST /v1/openai/chat/completions: chat on the resident model, OpenAI-shaped. |
| `chat.verbs` | A chat may leave out `model` and send `verb` (generate, the default and the one chat verb) and `max_params_b`, a ceiling on this server's own pick for the verb that never raises it; the reply's `model` names the one chosen. The same choice on POST /v1/queue/sessions (`max_params_b` beside `act`, the ticket's `model`) and on `load-model` (`params.verb`, `params.max_params_b`). GET /v1/info `verbs` lists each chat verb's registered model (docs/VERB-SIZING.md rule 8). |
| `decide` | POST /v1/decide with `questions`: answer distributions read off the resident model's next-token logprobs. |
| `decide.items` | POST /v1/decide with `items`: one choice answer per item, in one request. |
| `denoise` | The `denoise` job: speech separated from what is behind it. |
| `embed` | POST /v1/embed: unit-length vectors for a list of texts (queries or documents), every answer naming the model, weights file, engine build and scheme that wrote them (`model.fingerprint`); `fingerprint` on a later call serves exactly that or is refused. Its models are the optional retrieval package. |
| `embed.openai` | POST /v1/openai/embeddings and /openai/v1/embeddings: the same, OpenAI-shaped. |
| `events` | GET /v1/events: one SSE stream of every change on the server, opening with a snapshot and resumable with Last-Event-ID (docs/EVENTS.md). |
| `events.topics` | GET /v1/events?topics=job,queue,...: only the named topics. |
| `image` | The `image` job: pictures from words (docs/IMAGE.md). |
| `image.inpaint` | `mask` on the `image` job: only the white region of a start picture is regenerated (docs/IMAGE.md). |
| `jobs.events` | GET /v1/jobs/{id}/events: one job's own SSE stream, resumable with Last-Event-ID. |
| `jobs.hold` | `hold` on a submit and /v1/jobs/{id}/hold: a job's artifacts are kept until the client lets go of them. |
| `jobs.resume` | `params.resume` and /v1/resumable: a resumable job continues the journal an earlier run left (docs/RESUMABLE-JOBS.md). |
| `models.forms` | A model may come in more than one form (precision) of the same weights; each server serves the best form its card holds, GET /v1/models lists them, and `form` on a chat, a decision or `load-model` names one (docs/FITS-AND-THE-CARD.md section 8). |
| `ocr` | POST /v1/ocr: a page image to its regions in reading order (category, box, text), read by the page reader this server registered; no model is named. `ocr` is also a `verb` for GET /v1/resolve, a queue session and `load-model`. |
| `packages` | Optional packages (`crucible install retrieval`): GET /v1/models rows carry `package` and `package_installed`, GET /v1/info `verbs`. |
| `playground` | GET /v1/playground: the pages the operator page's playground draws. |
| `queue.calls` | A chat or a decision is held open in the same line until the resident model has a slot (docs/QUEUE.md). |
| `queue.default` | Every request that can wait (a job, a chat, a decision, a TTS stream) waits in the line by default; `"queue": false` refuses at once instead, and `{"max_wait_s": N}` sets the wait. `"queue": {}` is refused (docs/QUEUE.md). |
| `queue.events` | GET /v1/queue/events: the waiting line's own SSE stream. |
| `queue.jobs` | POST /v1/jobs: a busy server queues the job instead of refusing it; GET/DELETE /v1/queue and its heartbeat (docs/QUEUE.md). |
| `queue.sessions` | /v1/queue/sessions: an app's session holds the machine for a run of requests, waits its turn in the line, and ends on close or idle (docs/QUEUE.md). |
| `rerank` | POST /v1/rerank: a relevance probability per document for one query, P(yes) against P(no), from a dedicated reranker (the retrieval package) or any decide model. |
| `rerank.compat` | POST /v1/openai/rerank and /openai/v1/rerank: the same, Cohere/Jina-shaped (`results` with `index` and `relevance_score`, `top_n`). |
| `resolve` | GET /v1/resolve?verb=&model=&max_params_b=&form=: which model a request would be served by, how it was chosen, whether it is installed and fits, and its facts, or the refusal the door would send; nothing is loaded (docs/VERB-SIZING.md section 11). |
| `rvc` | The `rvc` job: voice conversion. |
| `score` | The `score` job: a recorded song transcribed into a YuE2-native ABC score with SheetSage2 (docs/SCORE.md). |
| `segment` | The `segment` job: subject cutouts and point-and-box selections, as masks (docs/SEGMENT.md). |
| `settings` | GET/PUT /v1/settings: the one door apps configure Crucible through. |
| `tasks` | POST /v1/tasks: operator tasks (pull, install, module, engine, engine-restart) with their own SSE stream. |
| `tts` | The `tts` job: a render of text to audio with a narration voice. |
| `tts.stream` | /v1/tts/stream: a long-lived narration session, text in and audio back over SSE. |
| `uploads` | POST /v1/uploads: bytes too big for a request body, named by `blob_id`. |
| `video` | The `video` job: clips with sound from words or a start picture (docs/VIDEO.md). |
| `voices` | /v1/voices: the narration voices, their manifests and updates. |

## Models in full

Every request and answer schema the routes above refer to, for a reader following a nested field.

### `Activity`

`GET /v1/activity`: what this server is doing, in one read.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `server` | ActivityServer | yes | — | Who answered `GET /v1/activity`. |
| `resident` | ActivityResident or null | yes | — |  |
| `stopping` | object or null | yes | — |  |
| `warming` | string or null | yes | — |  |
| `claim` | object or null | yes | — |  |
| `streaming` | object or null | yes | — |  |
| `chat` | ActivityChat | yes | — | Chat completions in flight and the engine's admission limit. |
| `settings` | ActivitySettings | yes | — | Recent writes through `PUT /v1/settings`. |
| `catalog` | ActivityCatalog | yes | — | Recent removals through `DELETE /v1/catalog/{kind}/{id}`. |
| `session` | SessionState or null | yes | — |  |
| `slots` | ActivitySlots | yes | — | Every lane this server admits work through. |
| `budget` | object or null | no | — |  |
| `updating` | object or null | no | — |  |
| `gpu_marks` | array of object or null | no | — |  |
| `running` | array of ActivityJob | yes | — |  |
| `queued` | array of ActivityJob | yes | — |  |
| `accelerator` | object or null | no | — |  |
| `orphans` | array of object or null | no | — |  |

### `ActivityCatalog`

Recent removals through `DELETE /v1/catalog/{kind}/{id}`.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `removals` | array of object | yes | — |  |

### `ActivityChat`

Chat completions in flight and the engine's admission limit.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `in_flight` | integer | yes | — |  |
| `max_in_flight` | integer or null | yes | — |  |
| `max_in_flight_basis` | string or null | yes | — |  |
| `rows` | array of ActivityChatRow | yes | — |  |

### `ActivityChatRow`

One chat completion in flight.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | integer | yes | — |  |
| `act` | string or null | yes | — |  |
| `model` | string | yes | — |  |
| `client` | string or null | yes | — |  |
| `since` | string | yes | — |  |

### `ActivityHeld`

What keeps the resident subject on the card.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `fact` | string | yes | — |  |
| `who` | string | yes | — |  |
| `details` | object | yes | — |  |

### `ActivityJob`

A running or queued job, as `GET /v1/activity` shows it.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | string | yes | — |  |
| `type` | string | yes | — |  |
| `model` | string or null | yes | — |  |
| `status` | string | yes | — |  |
| `position` | integer or null | yes | — |  |
| `progress` | integer or number | yes | — |  |
| `message` | string or null | yes | — |  |
| `created` | string | yes | — |  |
| `started` | string or null | yes | — |  |
| `client` | string or null | yes | — |  |
| `cancelling` | boolean or null | no | — |  |
| `waited_s` | integer or number or null | no | — |  |
| `max_wait_s` | integer or null | no | — |  |
| `waiting_for` | QueueWaitingFor or null | no | — |  |

### `ActivityResident`

What is on the card.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `kind` | string | yes | — |  |
| `id` | string | yes | — |  |
| `since` | string | yes | — |  |
| `memory_bytes_estimate` | integer or number or null | yes | — |  |
| `engine_exit_code` | integer or null | yes | — |  |
| `reference` | Reference | no | — |  |
| `held_by` | ActivityHeld or null | yes | — |  |
| `unclaimed_since` | string or null | yes | — |  |

### `ActivityServer`

Who answered `GET /v1/activity`.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `name` | string | yes | — |  |
| `version` | string | yes | — |  |
| `api_version` | integer | yes | — |  |
| `backend` | string | yes | — |  |
| `uptime_s` | integer or number | yes | — |  |

### `ActivitySettings`

Recent writes through `PUT /v1/settings`.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `writes` | array of object | yes | — |  |

### `ActivitySlot`

The one accelerated lane. `queue_depth` counts the job on the lane (admitted or running) plus every job waiting in the server's queue.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `busy` | integer | yes | — |  |
| `of` | integer | yes | — |  |
| `queue_depth` | integer | yes | — |  |
| `accepts_work` | boolean | yes | — |  |

### `ActivitySlots`

Every lane this server admits work through.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `accelerated` | ActivitySlot | yes | — | The one accelerated lane. `queue_depth` counts the job on the lane (admitted or running) plus every job waiting in the server's queue. |

### `ArtifactRef`

An artifact of a previous job on this server, taken as an input.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | string | yes | — |  |
| `name` | string | yes | — |  |

### `Body_save_playground_preset_v1_playground_presets__model___name__put`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `params` | object | yes | — |  |

### `Body_upload_v1_uploads_post`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `file` | string | yes | — |  |

### `CandidateScore`

One candidate's reading.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `logprob` | number | yes | — | The summed log-probability of its tokens: ln P(this reply \| the context). NOT calibrated. |
| `tokens` | integer | yes | — | How many tokens were scored: the candidate as it tokenizes after the context, plus the context's last token when the candidate's first characters merged into it (`boundary_tokens`). |
| `mean_logprob` | number | yes | — | `logprob` / `tokens`. |
| `probability` | number | yes | — | By the question's `normalize`. `softmax`: a softmax over the candidates' `logprob` totals, the model's probability of this reply renormalised over the replies offered (they sum to 1). `none`: exp(`logprob`), this reply's own probability, independent of the others. Always from the total, whatever `rank_by` says, because that is the quantity with a meaning. |

### `ChoiceAnswer`

A choice question's distribution.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'choice'` | no | `'choice'` | `choice`. |
| `choice` | string | yes | — | The most probable option (of those returned, in report mode). |
| `probabilities` | object of number or null | yes | — | Option name to probability, in option order, renormalised over the letters so they sum to 1 (a softmax over the label logits). Null only for an option reported missing. |
| `logprobs` | object of number or null | yes | — | Option name to ln of its `probabilities` entry, in option order; add ln `label_mass` (multiply the probability by `label_mass`) for the un-renormalised mass. NOT calibrated: one forward pass's reading, not a measured frequency. Null where the probability is null, or exactly 0 (`-Infinity` is not JSON). |
| `confidence` | number | yes | — | The largest renormalised probability. |
| `label_mass` | number | yes | — | The raw probability the option letters held together before renormalising (over the letters RETURNED, in report mode). Low means the model wanted to say something that is not an option. A renormalised probability times it is the un-renormalised mass. |
| `missing_labels` | array of string or null | no | — | Present only when the request said `missing: "report"` — absent, not null, otherwise: the options whose letter was not among the top tokens the engine returned, in option order, `[]` when none was. Nothing is invented for them; their `probabilities` and `logprobs` are null. |

### `ChoiceQuestion`

Pick one of named options. Labelled A, B, C… in the order given.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'choice'` | yes | — | `choice`. |
| `instructions` | string | yes | — | The question, as a person would ask it: "Which team should handle this?". |
| `options` | object of string | yes | — | Option name to a one-line description, in the order the letters are assigned: the first option is `A`. At least 2; more than 26 is refused as `too_many_options`, because past `Z` there is no one-token label to read. |

### `CompatRerankRequest`

`POST /v1/openai/rerank` (and `/openai/v1/rerank`): the Cohere and Jina rerank request, so their clients work unchanged, with Crucible's members beside it.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `query` | string | yes | — | What the documents are judged against. |
| `documents` | array of string or TextDocument | yes | — | Strings, or `{"text": ...}` objects (Cohere's and Jina's). |
| `model` | string or null | no | — | A Crucible model id: a reranker or any decide model; absent, the model this server registered for rerank. |
| `top_n` | integer or null | no | — | How many results, most relevant first. Absent: every document. |
| `return_documents` | boolean | no | `False` | Each result carries its document's text under `document.text`. |
| `instruction` | string or null | no | — | Crucible's: as on `POST /v1/rerank`. |
| `form` | string or null | no | — | Crucible's: which form of `model`, for a model whose block states several. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling in billions of parameters, when no model is named. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, the request waits in the server's line; `false` refuses at once. |

### `DecideItem`

One item of the items form: its text, and optionally its own options.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `text` | string | yes | — | The item, quoted verbatim into its own question (never referred to by number): a transcript passage, or a question about the image. |
| `options` | object of string or null | no | — | This item's own options (name to one-line description, letters A, B, C… in the order given, 2 to 26), rendered inline under the item. Absent: the request's `options`. |

### `DecideItemsResponse`

An items-form decision: one choice distribution per item, in item order.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | ModelProvenance | yes | — | Which weights answered (`{id, revision, fingerprint}`). |
| `engine` | string | yes | — | The engine kind that answered: `vllm`, `mlx-lm`, `mlx-vlm`. |
| `answers` | array of ChoiceAnswer | yes | — | One choice answer per item, in the request's item order, in the shape a lone choice question answers with. |
| `timing_ms` | ItemsTiming | yes | — | Crucible's clock. |
| `tokens` | ItemsTokens | yes | — | Prompt sizes. |

### `DecidePairing`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `user_code` | string | yes | — |  |
| `allow` | boolean | yes | — |  |

### `DecideRequest`

`POST /v1/decide`: one forward pass per question at the resident model, or a list of items about one state; nothing decoded or loaded.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string or null | no | — | The Crucible model id. One that is not resident is loaded for the decision while it waits in the line (`409 model_not_resident` with `"queue": false`). An upstream id (`<upstream>/<id>`) is refused `400 decide_needs_logprobs`: no upstream returns a distribution. Absent: the model this server registered for `decide` (`GET /v1/capability`, the decide row's `selected`), or, when `images` are sent, the one it registered for a decision with images (that row's `with_images`: the vision form of the same weights when it fits, else the largest model that reads images and fits at or below decide's 9B goal). The answer's `model` names which one served it. |
| `max_params_b` | number or null | no | — | A ceiling, in billions of parameters, on this server's own pick for `decide`, as a chat's `max_params_b` is (docs/VERB-SIZING.md rule 8): the registered model is kept when it is at or below the ceiling, and only a pick above it is replaced by the biggest decide model that fits at or below it; it never raises the pick. Refused beside a `model` (`model_with_ceiling`) and beside `images` (a decision with images is served by the model registered for one). The answer's `model` names the model chosen. |
| `form` | string or null | no | — | Which form of the model serves the decision, for a model whose block here states more than one (`GET /v1/models`, the row's `forms`). Absent: whichever form is resident, and the form this server's card takes when one is loaded. Another form of the same model on the card is a reload; a name the model does not have is refused `400 unknown_form` before anything waits. |
| `state` | State | yes | — | What the questions are about: a string, used verbatim, or any other JSON value, serialised as compact JSON. Required and never null; may be `""` only when `images` carry the state. |
| `questions` | object of ChoiceQuestion or ScoreQuestion or YesNoQuestion or LikelihoodQuestion or null | no | — | Question name to question. Names are single path members (no `/`, `\`, leading dot) and key the answers. Answers come back in this order. Exactly one of `questions` and `items` is sent. |
| `instructions` | string or null | no | — | The items form's ask, written under every item's text: "Which of the categories listed above does the speaker do in this passage?". Each item's question is `text`, a newline, then this; absent, `text` alone. Refused with `questions`. |
| `options` | object of string or null | no | — | The items form's shared options (name to one-line description, letters A, B, C… in the order given, 2 to 26). An item without its own `options` uses these. |
| `items` | array of DecideItem or null | no | — | The items form: an ordered list of choice questions about ONE state, each answered exactly as a lone choice question would be (it sees the state and its own question, never another item), in one request: on the Mac the shared state runs once and every item continues from its cache. Answers come back as a list in this order. At most 512 (`too_many_items`); token caps in docs/internals/api.md. |
| `images` | array of string or null | no | — | Base64 image files (PNG, JPEG, GIF or WebP; standard alphabet, padded, no whitespace, no `data:` prefix), read as part of the state, after its text. At most 8 (`too_many_images`). A named `model` must serve `image` on this backend (`400 model_text_only` otherwise); with no `model`, the server takes the model it registered for a decision with images, and refuses `409 no_image_model_fits` when nothing that reads images fits its card. `[]` is the same as none. |
| `missing` | `'refuse'` or `'report'` | no | `'refuse'` | What to do when a label is not among the top tokens the engine returned. `refuse` (the default): the decision is `502 label_not_in_probs` naming the question and the letter. `report`: the door never invents a number — that option's probability and log-probability are null, it is named in the answer's `missing_labels`, and the renormalisation, `confidence`, `score` and `label_mass` run over the letters actually returned. A question whose EVERY label is missing is refused in both modes: there is no answer to report. |
| `queue` | QueueRequest or `False` | no | — | Absent: while the model is not resident, or every slot on its engine is taken, the request is held open in the server's queue (docs/QUEUE.md) up to an hour, and the model is loaded for it when its turn comes. `{"max_wait_s": N}` changes the wait. `false`: refused at once instead (`409 model_not_resident`, `503 chat_queue_full`, `409 session_open`). |

### `DecideResponse`

A decision: one distribution per question.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | ModelProvenance | yes | — | Which weights answered (`{id, revision, fingerprint}`, docs/internals/jobs-runtime.md "Provenance sidecars"). |
| `engine` | string | yes | — | The engine kind that answered: `vllm`, `llama-server`, `mlx-lm`. |
| `answers` | object of ChoiceAnswer or ScoreAnswer or YesNoAnswer or LikelihoodAnswer | yes | — | Question name to answer, in the request's question order. |
| `timing_ms` | DecideTiming | yes | — | Crucible's clock, per request. |
| `tokens` | DecideTokens | yes | — | Prompt sizes. |

### `DecideTiming`

Where the time went.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `total` | number | yes | — | The decision's run, ms, Crucible's clock: from when it left the server's line to its answer (the wait is `queued`). |
| `queued` | number or null | no | — | Ms the decision waited in the server's line (a model loading, the engine's slots taken) before it ran; `total` is the run alone. Null in a timing built outside the door. |
| `per_question` | object of ForwardTiming | yes | — | Each question's own request. |
| `prime` | ForwardTiming or null | yes | — | The shared prefix sent alone first — present when the decision had more than one question, null when it had one, and null when the engine read every question in one batched request (mlx-lm: each question's timing is then that one request). |

### `DecideTokens`

How big the prompts were.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `per_question` | object of integer | yes | — | `usage.prompt_tokens` for each question's prompt. |
| `images` | integer | yes | — | How many images every prompt of this decision carried. |

### `EmbedModel`

What wrote the vectors: everything that changes a float.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — | The Crucible model id. |
| `revision` | string | yes | — | The weights' revision (the repo commit pinned in the manifest). |
| `file` | string or null | yes | — | The weights file read, for a block that is one file (a GGUF); null for a repo. |
| `form` | string or null | yes | — | The form served, for a model whose block states several; null otherwise. |
| `bits` | integer or null | yes | — | The weights' precision. |
| `engine` | string | yes | — | `llama-server` or `mlx-lm`. |
| `engine_build` | string | yes | — | The engine's build: `llama-server-b13002-llg1.7.6-cuda13.0`, `mlx-lm-0.31.3+mlx-0.32.2`. |
| `scheme` | integer | yes | — | Crucible's own reading of a vector (rendering, pooling, truncation, normalisation). |
| `fingerprint` | string | yes | — | All of the above in one string. Vectors are comparable only with vectors of the same fingerprint: store it beside them, send it on later calls. |
| `dimensions` | integer | yes | — | The model's own vector length (the answer's `dimensions` may be a prefix of it). |

### `EmbedRequest`

`POST /v1/embed`: texts to unit-length vectors, each named by the model that wrote it.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `inputs` | array of string | yes | — | The texts, in order; at most 256 a request. Each may be at most the served context in tokens (`GET /v1/models`, the row's `embed.max_input_tokens`), once the model's format is around it; a longer one is refused `embed_input_too_long` naming it, before anything is embedded. |
| `input_type` | `'query'` or `'document'` | yes | — | `query`: written with the model's instruction prefix (Qwen3-Embedding: "Instruct: <instruction>\nQuery:<text>"). `document`: written as it is. Retrieval embeds the corpus as documents and the searches as queries; the two are meant to be compared. |
| `instruction` | string or null | no | — | What the query is for, in one sentence ("Given a podcast transcript passage, find the passages that discuss the same topic"). Absent: the model's default instruction (the reply says which was used). Refused `instruction_not_taken` on a `document`, or by a model whose queries take none. |
| `model` | string or null | no | — | The Crucible model id. An app that stores vectors names the model that wrote them (better: sends `fingerprint`). One that does not fit this server is refused `model_does_not_fit`, never swapped for another. Absent: the model this server registered for embed (`GET /v1/capability`). |
| `form` | string or null | no | — | Which form of `model`, for a model whose block here states more than one. |
| `fingerprint` | string or null | no | — | An answer's `model.fingerprint`, sent back: this server serves exactly that identity or refuses `fingerprint_mismatch` (409) naming what it would serve instead, so stored vectors are never mixed with incomparable ones. Implies `model` (and `form`); sending them as well, they must agree. |
| `max_params_b` | number or null | no | — | A ceiling in billions of parameters on this server's own pick for embed: kept when it is at or below the ceiling, else the biggest embedding model that fits at or below it (docs/VERB-SIZING.md rule 8, section 11). Beside a `model` or a `fingerprint`: `model_with_ceiling`. |
| `dimensions` | integer or null | no | — | The vector's length: a prefix of the model's own, normalised again (Matryoshka). Any size the model is trained for (`GET /v1/models`, `embed.dimensions_range`; 32 to 4096 on Qwen3-Embedding-8B); refused `dimensions_not_supported` otherwise. Absent: the model's own length. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | no | `'float'` | `float`: JSON arrays of numbers. `base64`: each vector's float32 values, little-endian, base64 (OpenAI's `base64`). `base64_float16`: IEEE half precision, little-endian, base64: half the bytes, about three decimal digits. |
| `queue` | QueueRequest or `False` | no | — | Absent: while the model is not resident, or its engine is busy, the request waits in the server's line up to an hour and the model is loaded for it. `{"max_wait_s": N}` changes the wait; `false` refuses at once (`409 model_not_resident`, `503 chat_queue_full`). |

### `EmbedResponse`

Vectors, in input order, and what wrote them.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `object` | `'crucible.embeddings'` | no | `'crucible.embeddings'` |  |
| `model` | EmbedModel | yes | — | What wrote the vectors: everything that changes a float. |
| `dimensions` | integer | yes | — | Each vector's length. |
| `input_type` | `'query'` or `'document'` | yes | — |  |
| `instruction` | string or null | yes | — | The instruction the queries were written with; null for documents. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | yes | — |  |
| `embeddings` | array of array of number or array of string | yes | — | Unit-length vectors (float arrays, or base64 strings by `encoding_format`). |
| `tokens` | EmbedTokens | yes | — |  |
| `timing_ms` | EmbedTiming | yes | — |  |

### `EmbedTiming`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `total` | number | yes | — | The run, ms, from leaving the server's line to the answer. |
| `queued` | number or null | no | — | Ms the request waited in the server's line (a model loading, the engine busy). |

### `EmbedTokens`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `per_input` | array of integer | yes | — | Tokens each input was, the model's format around it included. |
| `total` | integer | yes | — |  |

### `ErrorBody`

What every refusal carries: branch on `code`, show a person `message`.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `code` | string | yes | — |  |
| `message` | string | yes | — |  |
| `details` | object or null | no | — |  |

### `ErrorEnvelope`

Every error answer: one `error` object.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `error` | ErrorBody | yes | — | What every refusal carries: branch on `code`, show a person `message`. |

### `ForwardTiming`

One request to the engine, timed by Crucible.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `wall_ms` | number | yes | — | Crucible's wall clock around the request, queueing and the one decoded token included. The OpenAI reply carries no prefill time, so this is the only duration there is. |
| `prompt_tokens` | integer | yes | — | `usage.prompt_tokens`: the whole prompt, cached part included. |
| `cached_tokens` | integer or null | yes | — | `usage.prompt_tokens_details.cached_tokens`, or null when the engine did not say. Never 0 for "unknown": a number nobody measured is not a measurement. |

### `HTTPValidationError`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `detail` | array of ValidationError | no | — |  |

### `HoldCreate`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `model` | string | yes | — | The Crucible model id, or voice id (GET /v1/voices), to keep on the card. It need not be resident yet: the lease holds it whenever it is. |
| `client` | string or null | no | — | Who holds it, as shown in /v1/activity and in why the card is held; defaults to the caller's client name. |
| `ttl_s` | number | no | `180.0` | Seconds the lease lives without a renewal (10 to 3600, default 180). Renew well inside it (the launchers renew every 60 s); a client that dies stops renewing, and the lease lapses. |

### `HoldRequest`

`POST /v1/server/updating`.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `seconds` | integer | no | `600` | How long the hold stands if nothing restarts the server or lets it go. |
| `release` | string or null | no | — | The release about to be installed, for the refusals to name. |

### `Info`

`GET /v1/info`: who this server is, what it runs on and what it serves.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `server` | object | yes | — |  |
| `role` | string | yes | — |  |
| `managed_by` | object of string or null | yes | — |  |
| `host` | object | yes | — |  |
| `features` | array of string | yes | — | What this server's API offers, by name (crucible/features.py; the list is in docs/API.md under Features). Check for a name rather than comparing versions. It says the routes exist in this build, not that a job type is enabled here: `job_types` says that. |
| `job_types` | array of string | yes | — |  |
| `capabilities` | array of object | yes | — |  |
| `verbs` | object | yes | — | The embed and rerank verbs (crucible/verbfacts.py): per verb its route, whether this server serves it now (`available`) and with which model (`registered`, and `reason`), its optional `package` and whether it is installed here, the `models` a request may name on this backend, and the per-call `limits`. Each model's own facts (dimensions, templates, token limits) are its `GET /v1/models` row's `embed` and `rerank`. |
| `pages_engine` | object | yes | — |  |
| `terminal_states` | TerminalStates | yes | — | The states after which a job or a task never changes again. |
| `voice_sources` | object of VoiceSourceLabel | yes | — |  |
| `service_commands` | array of ServiceCommand | yes | — |  |

### `ItemsTiming`

Where the items form's time went.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `total` | number | yes | — | The decision's run, ms, Crucible's clock: from when it left the server's line to its answer (the wait is `queued`). |
| `queued` | number or null | no | — | Ms the decision waited in the server's line (a model loading, the engine's slots taken) before it ran; `total` is the run alone. Null in a timing built outside the door. |
| `engine_requests` | integer | yes | — | 1 when the engine read every item in one batched request (mlx-lm, mlx-vlm); otherwise one per item plus the shared prefix sent first. |

### `ItemsTokens`

How big the items form's prompts were.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `shared` | integer or null | yes | — | The tokens every item's prompt shares (system, state, images), run once; null where each item went as its own request. |
| `per_item` | array of integer | yes | — | Each item's whole prompt (shared part included), in item order. |
| `images` | integer | yes | — | How many images every item's prompt carried. |

### `JobBusyDetails`

`server_busy` from the job door: the job that holds the lane.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `door` | `'job'` | yes | — |  |
| `holder` | string or null | yes | — |  |
| `job_id` | string | yes | — |  |
| `type` | string | yes | — |  |
| `model` | string or null | yes | — |  |
| `status` | string | yes | — |  |
| `since` | string | yes | — |  |
| `progress` | integer or number | yes | — |  |
| `message` | string or null | yes | — |  |

### `JobCreate`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | string | yes | — |  |
| `model` | string or null | no | — |  |
| `params` | object | no | — |  |
| `inputs` | object of JobInput | no | — |  |
| `client_ref` | string or null | no | — | The client's own name for this work, echoed on the job record and never read by the server. |
| `hold` | boolean | no | `False` | Hold the job from creation, as `POST /v1/jobs/{id}/hold` would, so its artifacts outlive being fetched. |
| `queue` | QueueRequest or `False` | no | — | Left out, a busy lane queues the job: it waits (status `queued`) up to an hour, or up to a day as an item of the open queue session. `{"max_wait_s": N}` changes the wait; `false` refuses at once with `409 server_busy` instead of waiting. |

### `JobFailure`

Why a job failed.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `code` | string | yes | — |  |
| `message` | string | yes | — |  |

### `JobInput`

One named input: an uploaded blob, inline base64 bytes, or a previous job's artifact.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `blob_id` | string or null | no | — |  |
| `inline_base64` | string or null | no | — |  |
| `artifact` | ArtifactRef or null | no | — |  |

### `JobRemoval`

Why a job left the queue without running: `removed` is not `failed`.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `reason` | `'operator'` or `'client'` or `'expired'` or `'server_restart'` or `'session_closed'` | yes | — |  |
| `message` | string | yes | — |  |
| `waited_s` | integer or number or null | yes | — |  |
| `at` | string | yes | — |  |

### `JobStatus`

`GET /v1/jobs/{id}`. A job type adds its own `done_extra` keys beside these.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | string | yes | — |  |
| `type` | string | yes | — |  |
| `model` | string or null | yes | — |  |
| `status` | string | yes | — |  |
| `progress` | integer or number | yes | — |  |
| `message` | string or null | yes | — | What the job last said it is doing: its latest progress or warming message (a load's engine start, phase by phase). |
| `position` | integer or null | yes | — |  |
| `error` | JobFailure or null | yes | — |  |
| `artifacts` | array of string | yes | — |  |
| `created` | string | yes | — |  |
| `started` | string or null | yes | — |  |
| `finished` | string or null | yes | — |  |
| `client_ref` | string or null | yes | — |  |
| `interrupted_at` | string or null | yes | — |  |
| `held_by` | string or null | yes | — |  |
| `held_since` | string or null | yes | — |  |
| `chunks_done` | array of integer | yes | — |  |
| `chunks_total` | integer or null | yes | — |  |
| `chunk_at` | string or null | yes | — |  |
| `resume_id` | string or null | yes | — |  |
| `resumed` | boolean | yes | — |  |
| `sampling` | object or null | no | — |  |
| `removal` | JobRemoval or null | no | — |  |
| `request` | object or null | no | — | An audio job's request as it runs: its `params` with the seed it uses written in, the values the server settled, and a `reproduce` sentence. Kept from the moment it starts; dropped when it ends `done` (`audio` is the record then) and kept when it ends failed, cancelled or interrupted, until the job is reaped. Null for every other job type (docs/AUDIO.md). |

### `LikelihoodAnswer`

A likelihood question's reading: every candidate's log-likelihood.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'likelihood'` | no | `'likelihood'` | `likelihood`. |
| `winner` | string | yes | — | The candidate with the largest `logprob` (`rank_by: "total"`) or `mean_logprob` (`"mean"`); on a tie, the first in request order. With `"mean"` it need not hold the largest `probability`. |
| `rank_by` | `'total'` or `'mean'` | yes | — | The measure `winner` was picked by, echoed from the question. |
| `normalize` | `'softmax'` or `'none'` | yes | — | What `probability` is, echoed from the question. |
| `candidates` | object of CandidateScore | yes | — | Candidate name to its reading, in the request's order. |
| `context_tokens` | integer | yes | — | The context's tokens: the state, the request and the opened reply. |
| `boundary_tokens` | integer | yes | — | Context tokens read again with the candidates because a candidate's first characters merged with the context's last token: 0 or 1. |

### `LikelihoodQuestion`

Score free-text candidate replies by how likely the model is to say each, instead of generating one. Nothing is decoded, so nothing can fail to parse or run away.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'likelihood'` | yes | — | `likelihood`. |
| `instructions` | string | yes | — | The request the candidates answer, as the user turn says it: "Write out the second sentence of the passage, spelled as it should be." Each candidate is scored as the start of the model's reply to it (thinking off). |
| `candidates` | object of string | yes | — | Candidate name to the reply text to score, in the order the answer lists them. 2 to 256 (`too_many_candidates`), each text unique, starting and ending on a non-space (a chat template's open reply drops trailing space), at most 256 tokens as it tokenizes after the context (`candidate_too_long`). |
| `rank_by` | `'total'` or `'mean'` | no | `'total'` | Which measure picks the `winner`. `total` (the default): the summed log-probability, the model's probability of the whole reply; right for variants of the same content ("cooperate" against "co-operate", OCR readings of one line), where the mean would reward a variant for being split into more, individually likely tokens. `mean`: the log-probability per token, for candidates whose lengths differ by content (chapter titles), where the total penalises every extra token. |
| `normalize` | `'softmax'` or `'none'` | no | `'softmax'` | What each candidate's `probability` is. `softmax` (the default): the totals renormalised over the candidates offered, so they sum to 1; right when exactly one candidate is the answer (which spelling, which title, which one genre). `none`: exp(`logprob`), the model's own probability of that reply, each candidate on its own and nothing summed; for reading how likely one reply is in absolute terms, or comparing it across requests. Neither answers "which of these apply": a reply's probability falls with its length and is shared out among every way of saying it, so it is no "does this apply" score. Ask that as the items form, one yes/no item per option. |

### `MarkCreate`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `who` | string | yes | — | Who is using the GPU: a program or agent name a person can read. |
| `why` | string or null | no | — | What for, in a few words. |
| `pid` | integer or null | no | — | The process to watch. When it is gone the mark is released ("process exited"). Leave it out and the mark ends by `until` or by being released. |
| `pid_space` | `'windows'` or `'wsl'` or `'mac'` or null | no | — | Whose process table `pid` is from. Defaults to this server's own (`wsl` on Linux, `mac` on macOS). A pid from another space is recorded but not watched. |
| `host_process` | string or null | no | — | The process's name, for people (for instance `python.exe`). |
| `until` | string or null | no | — | When the user expects to be done, ISO 8601. Past it the mark shows as `stale`; it is not removed. |

### `MarkUpdate`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `why` | string or null | no | — | A new reason. |
| `until` | string or null | no | — | A new expected end, ISO 8601. |

### `ModelProvenance`

The weights that made the decision, as an artifact sidecar names them.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — | The Crucible model id. |
| `revision` | string | yes | — | The revision the resident engine was started on. |
| `fingerprint` | string | yes | — | `<id>@<revision>`. |

### `OcrRegion`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `category` | string | yes | — | `Title`, `Section-header`, `Text`, `List-item`, `Table`, `Formula`, `Picture`, `Caption`, `Footnote`, `Page-header` or `Page-footer`. |
| `box` | array of number | yes | — | `[x1, y1, x2, y2]` in pixels of the image sent. |
| `text` | string or null | yes | — | Markdown; a Table is HTML and a Formula LaTeX. Null for a Picture. |

### `OcrRequest`

`POST /v1/ocr`: one page image to its regions.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `image` | string | yes | — | The page: a PNG or JPEG file, base64. Render a PDF page at 200 dpi (`dpi` in `GET /v1/info` `pages_engine.request`). |
| `max_tokens` | integer or null | no | — | A lower limit on the answer than the server's own. Absent: the server's. |
| `model` | string or null | no | — | A Crucible model id. Leave it out: the server serves its page reader. |
| `form` | string or null | no | — | Which form of the named `model`. |
| `queue` | QueueRequest or `False` | no | — |  |

### `OcrResponse`

One page's regions, in reading order, and the model that read them.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `object` | `'crucible.ocr'` | no | `'crucible.ocr'` |  |
| `model` | string | yes | — |  |
| `width` | integer | yes | — |  |
| `height` | integer | yes | — | The sent image's size, the frame of every `box`. |
| `regions` | array of OcrRegion or null | yes | — | Null when the answer could not be read as regions; `problem` says why. |
| `problem` | string or null | yes | — | Why `regions` is null: the answer was cut off, or was not the layout asked for. |
| `truncated` | boolean | yes | — | Whether the answer reached its token limit, so the page is incomplete. |
| `raw` | string | yes | — | The model's answer as written, boxes in the model's own frame. |
| `tokens` | OcrTokens | yes | — |  |
| `timing_ms` | OcrTiming | yes | — |  |

### `OcrTiming`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `total` | number | yes | — | The run, ms, from leaving the server's line to the answer. |
| `queued` | number or null | no | — | Ms the request waited in the server's line (a model loading, the engine busy). |

### `OcrTokens`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `prompt` | integer or null | yes | — |  |
| `completion` | integer or null | yes | — |  |

### `OpenAIEmbeddingRequest`

`POST /v1/openai/embeddings` (and `/openai/v1/embeddings`): OpenAI's embeddings request, so an OpenAI client works unchanged, with Crucible's members beside it.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `input` | string or array of string | yes | — | One text or a list of texts. Token arrays are refused (`400 invalid_request`): the model's format is written around text, by Crucible. |
| `model` | string or null | no | — | A Crucible model id; absent, the model this server registered for embed. An OpenAI model name (`text-embedding-3-small`) is refused `model_not_for_verb`. |
| `encoding_format` | `'float'` or `'base64'` or `'base64_float16'` | no | `'float'` | `float` or `base64` (float32 little-endian), as OpenAI's; `base64_float16` is Crucible's. |
| `dimensions` | integer or null | no | — | As on `POST /v1/embed`. |
| `user` | string or null | no | — | OpenAI's end-user tag. Read and not used. |
| `input_type` | `'query'` or `'document'` | no | `'document'` | Crucible's: `query` writes the model's instruction prefix. Absent: `document`, the text as it is, which is what an OpenAI client means. |
| `instruction` | string or null | no | — | Crucible's: as on `POST /v1/embed`. |
| `fingerprint` | string or null | no | — | Crucible's: as on `POST /v1/embed`. |
| `form` | string or null | no | — | Crucible's: which form of `model`, for a model whose block states several. |
| `max_params_b` | number or null | no | — | Crucible's: a ceiling in billions of parameters, when no model is named. |
| `queue` | QueueRequest or `False` | no | — | Crucible's: absent, the request waits in the server's line; `false` refuses at once. |

### `Ping`

`GET /v1/ping`: enough for a client to tell a Crucible from anything else.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `crucible` | `True` | yes | — |  |
| `name` | string | yes | — |  |
| `api_version` | integer | yes | — |  |
| `pairing_version` | integer | yes | — |  |
| `auth` | `'token'` or `'none'` | yes | — | Whether every other route needs `Authorization: Bearer <token>` (`token`) or nothing (`none`, like Ollama: a bearer sent anyway is ignored). Answered here, without a token, so a client or an agent can tell before it asks anyone for one ([auth] mode, docs/DESIGN.md section 9). |
| `pid` | integer or null | no | — | The serving process's id on its machine. |
| `supervised` | boolean or null | no | — | Whether this process is the one the machine's service runs: false when a service is installed but this server was started some other way (by hand), and so holds the port the service needs; null where there is no service to be under. |

### `PollPairing`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `device_code` | string | yes | — |  |

### `QueueItem`

One job waiting in the server's queue.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `position` | integer | yes | — |  |
| `job_id` | string | yes | — |  |
| `type` | string | yes | — |  |
| `model` | string or null | yes | — |  |
| `client` | string or null | yes | — |  |
| `client_ref` | string or null | yes | — |  |
| `submitted` | string | yes | — |  |
| `waited_s` | integer or number | yes | — |  |
| `max_wait_s` | integer | yes | — |  |
| `expires_at` | string | yes | — |  |
| `session` | string or null | yes | — |  |
| `kind` | `'job'` or `'call'` or `'session'` | yes | — |  |
| `waiting_for` | QueueWaitingFor or null | no | — |  |

### `QueueList`

`GET /v1/queue`: the waiting jobs in order, and the queue's limits.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `items` | array of QueueItem | yes | — |  |
| `depth` | integer | yes | — |  |
| `limits` | object | yes | — |  |
| `open_session` | SessionState or null | no | — | The queue session open now, which holds the lane (its items go first), as GET /v1/queue/sessions/{id} answers; null when none is open. It is not a row of `items` and not counted in `depth`. |

### `QueueRemoved`

`DELETE /v1/queue/{job_id}`: the job left the queue.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `job_id` | string | yes | — |  |
| `status` | `'removed'` or `'closed'` | yes | — |  |
| `reason` | `'operator'` | yes | — |  |

### `QueueRequest`

How long this request may wait in the server's line.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `max_wait_s` | integer | yes | — | How long the request may wait for its turn before it is removed `expired`. |

### `QueueWaitingFor`

Why an item waits beyond its turn. `accelerator_busy`: it is at the front and the lane is free, but memory on the accelerator is held by a process this Crucible does not own; `message` is the guard's sentence naming the holder (pid, name and bytes, or the unattributed bytes), and the item is checked again at `next_check_at`. `memory_busy`: the same, for host memory: the model's measured footprint does not fit in what this machine has available until other programs let go. `keeping_calls_together`: it would take a resident model that keeps its calls together off the card, so that model's queued calls run first; `details` names the `model`, how many go `ahead` (`ahead_ids`) and whether its `turn_taken` already fixed them, and `next_check_at` is null. `session_open` (a queued session only): another queue session holds the lane; `details` names it (`session_id`, `client`, `act`, `model`, `last_activity`, `idle_deadline`), `since` is when it opened, and `next_check_at` is null. A session whose client died holds the lane until it idles out; its owner closes it with DELETE /v1/queue/sessions/{id}, an operator with DELETE /v1/queue/{id}. Either way it leaves the line `expired` when its `max_wait_s` runs out.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `code` | `'accelerator_busy'` or `'memory_busy'` or `'keeping_calls_together'` or `'session_open'` | yes | — |  |
| `message` | string | yes | — |  |
| `details` | object or null | yes | — |  |
| `since` | string | yes | — |  |
| `next_check_at` | string or null | yes | — |  |

### `RerankModel`

What judged the documents.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `revision` | string | yes | — |  |
| `file` | string or null | yes | — |  |
| `form` | string or null | yes | — |  |
| `engine` | string | yes | — |  |
| `engine_build` | string | yes | — |  |
| `template` | string | yes | — | `model`: the reranker's own prompt. `crucible-general-1`: Crucible's general template, for a decide model. |
| `fingerprint` | string | yes | — | Scores are comparable across calls with the same fingerprint. |

### `RerankRequest`

`POST /v1/rerank`: how relevant each document is to one query.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `query` | string | yes | — | What the documents are judged against. |
| `documents` | array of string | yes | — | The documents, in order; at most 256. A document and the query together may be at most the served context in tokens; a longer one is refused `item_prompt_too_long` naming it. |
| `instruction` | string or null | no | — | What relevant means here, in one sentence ("Given a question about a podcast, find the transcript passages that answer it"). Absent: the model's default (the reply says which was used). |
| `model` | string or null | no | — | The Crucible model id: a dedicated reranker, or any decide model (qwen3.5-9b and the like), which is judged with Crucible's general template. Absent: the model this server registered for rerank (`GET /v1/capability`). |
| `form` | string or null | no | — | Which form of `model`, for a model whose block here states more than one. |
| `max_params_b` | number or null | no | — | A ceiling in billions of parameters on this server's own pick for rerank: kept when it is at or below the ceiling, else the biggest that fits at or below it (docs/VERB-SIZING.md section 11). Beside a `model`: `model_with_ceiling`. |
| `queue` | QueueRequest or `False` | no | — | Absent: while the model is not resident, or its engine is busy, the request waits in the server's line up to an hour and the model is loaded for it. `{"max_wait_s": N}` changes the wait; `false` refuses at once. |

### `RerankResponse`

A relevance probability per document, in document order, and the same sorted.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `object` | `'crucible.rerank'` | no | `'crucible.rerank'` |  |
| `model` | RerankModel | yes | — | What judged the documents. |
| `instruction` | string | yes | — | The instruction the documents were judged under. |
| `scores` | array of number | yes | — | Each document's relevance, in the request's order. |
| `results` | array of RerankResult | yes | — | Every document, most relevant first (a tie keeps the request's order). |
| `tokens` | RerankTokens | yes | — |  |
| `timing_ms` | RerankTiming | yes | — |  |

### `RerankResult`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `index` | integer | yes | — | The document's position in the request. |
| `relevance_score` | number | yes | — | P(yes) / (P(yes) + P(no)), from 0 to 1. |

### `RerankTiming`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `total` | number | yes | — | The run, ms, from leaving the server's line to the answer. |
| `queued` | number or null | no | — | Ms the request waited in the server's line. |

### `RerankTokens`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `per_document` | array of integer | yes | — | Each document's context: the prompt up to where the reply opens. |
| `total` | integer | yes | — | Every document's prompt with its query, once per candidate (yes and no), as llama-server is sent it: cached ones included. |
| `cached` | integer or null | yes | — | Of those, what no pass read again (the query shared by every document, a held cache), so `total - cached` is what the engine read; null when it did not say. |

### `ScoreAnswer`

A score question's distribution and its expected level.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'score'` | no | `'score'` | `score`. |
| `score` | number | yes | — | Σ (1-based level index × p) over the levels returned: 1.0 is certainly the lowest level. |
| `level` | string | yes | — | The most probable level (of those returned, in report mode). |
| `probabilities` | object of number or null | yes | — | Level to renormalised probability, lowest level first. Null only for a level reported missing. |
| `logprobs` | object of number or null | yes | — | Level to ln of its `probabilities` entry, lowest first; add ln `label_mass` for the un-renormalised mass. NOT calibrated. Null where the probability is null, or exactly 0 (`-Infinity` is not JSON). |
| `confidence` | number | yes | — | The largest renormalised probability. |
| `label_mass` | number | yes | — | The raw probability the level letters held together before renormalising (over the letters RETURNED, in report mode). Low means the model wanted to say something that is not an option. A renormalised probability times it is the un-renormalised mass. |
| `missing_labels` | array of string or null | no | — | Present only when the request said `missing: "report"` — absent, not null, otherwise: the levels whose letter was not among the top tokens the engine returned, in level order, `[]` when none was. Nothing is invented for them; their `probabilities` and `logprobs` are null. |

### `ScoreQuestion`

Place the state on an ordered scale. `score` is the expected level.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'score'` | yes | — | `score`. |
| `instructions` | string | yes | — | The question: "How frustrated is the customer?". |
| `levels` | array of string | yes | — | The scale, lowest first, 2 to 10 unique levels. Level i (1-based) is the value the expected `score` is computed with. |

### `ServerBusy`

The `409 server_busy` envelope.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `error` | ServerBusyBody | yes | — | A `409 server_busy` refusal; `details.door` says which door refused. |

### `ServerBusyBody`

A `409 server_busy` refusal; `details.door` says which door refused.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `code` | `'server_busy'` | yes | — |  |
| `message` | string | yes | — |  |
| `details` | JobBusyDetails or SessionBusyDetails | yes | — |  |

### `ServiceCommand`

A command, typed on the server itself, that runs it as a machine service.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `command` | string | yes | — |  |
| `does` | string | yes | — |  |

### `SessionBusyDetails`

`server_busy` (or `session_open`) because a queue session holds the server: nothing but its own items runs until it closes.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `door` | `'session'` | yes | — |  |
| `holder` | string or null | yes | — |  |
| `session_id` | string | yes | — |  |
| `type` | `'session'` | yes | — |  |
| `act` | string | yes | — |  |
| `model` | string or null | yes | — |  |
| `status` | string | yes | — |  |
| `since` | string | yes | — |  |

### `SessionList`

`GET /v1/queue/sessions`: every queue session open or queued, the open one first (it holds the lane), then the queued ones in line order. Closed ones are not listed.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `sessions` | array of SessionState | yes | — |  |

### `SessionOpen`

`POST /v1/queue/sessions`: ask for the server for a run of requests. `act` has no default.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `act` | string | yes | — | Your label for the run, shown on the bench: one lowercase word (letters, digits, hyphens; at most 32). Anything else is `invalid_act`. |
| `verb` | string or null | no | — | Which verb's model the session opens with when it names no `model`, as a chat's `verb` is: this server's registered model for the verb, capped by `max_params_b`. Beside a `model`, that model is held to the verb's rules. Absent: the `act` when it names a sized verb (as before 2.0.32), else `generate` when `max_params_b` is sent, else no particular model. |
| `model` | string or null | no | — | A model, or a TTS voice (GET /v1/voices), to have resident when the session opens; it is loaded for the session (a load-model or load-voice job attributed to it) when it is not. A voice takes no `verb`, `max_params_b` or `context_tokens` (`not_a_text_model`). |
| `max_params_b` | number or null | no | — | In place of `model`: open with the model this server registered for `verb`, capped at this many billions of parameters (docs/VERB-SIZING.md rule 8). This server's own pick for the verb is kept when it is at or below the ceiling, and a pick above it is replaced by the biggest that fits this card at or below it; the ticket's `model` names the one chosen. Refused for an `act` with no size goal (`verb_not_sized`), beside a `model` (`model_with_ceiling`), and when nothing fits (`nothing_fits_ceiling`). |
| `context_tokens` | integer or null | no | — | The context, in tokens, the session's work measured: what its largest request needs, prompt and answer together. A model loaded for the session starts at this (at least 2048), not at its default, so a smaller context leaves the card room for more requests in flight; a resident model started at this or more is kept, and one started at less is loaded again. The session's `context` says what it got. A card that cannot give this much ends the session `insufficient_kv_cache`, naming it; above this host's ceiling, `context_over_limit`. Needs a `model`, `verb` or `max_params_b` (`context_without_model`). |
| `idle_s` | integer | no | `300` | Close the session after this long with nothing in flight, no item and no touch. A running job or an answer in flight always counts as activity. |
| `max_wait_s` | integer | no | `3600` | How long it may wait in the line to open before it is removed `expired`. |

### `SessionState`

A queue session: one client's claim on the server for a run of requests. Not a TTS stream session.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | string | yes | — |  |
| `status` | `'queued'` or `'open'` or `'closed'` | yes | — |  |
| `act` | string | yes | — |  |
| `client` | string or null | yes | — |  |
| `model` | string or null | yes | — |  |
| `context` | integer or null | yes | — | The context, in tokens, its model was started at: set when it opens on a text model, and what a client sizes its work to. A session that stated `context_tokens` gets that figure (never under 2048), or a resident model already started longer; one that stated none gets the model's default or, when the card cannot hold that, the most it affords (never under 2048). Null while queued and for a session with no text model. |
| `position` | integer or null | yes | — |  |
| `idle_s` | integer | yes | — |  |
| `max_wait_s` | integer | yes | — |  |
| `created` | string | yes | — |  |
| `opened_at` | string or null | yes | — |  |
| `last_activity` | string or null | no | — | When it was last heard from: an item arrived or ran, something of its was in flight, or its client touched it; a queued one's, when its client last followed, read or touched it in the line. |
| `idle_deadline` | string or null | yes | — |  |
| `first_work_deadline` | string or null | yes | — | When an open session that has sent no work and no touch yet closes `unused` (90 s after it opened, whatever its idle_s); null once it has sent any or been touched, and while it is queued or closed. |
| `max_hold_deadline` | string or null | yes | — |  |
| `items_run` | integer | yes | — |  |
| `in_flight` | array of object | yes | — |  |
| `stream_session` | object or null | yes | — |  |
| `load_job` | string or null | yes | — |  |
| `closed_at` | string or null | yes | — |  |
| `reason` | string or null | yes | — |  |
| `message` | string or null | yes | — |  |
| `error` | object or null | yes | — |  |
| `waiting_for` | QueueWaitingFor or null | no | — | A queued session's: what holds it back beyond its turn (a held card, or `session_open`: the open session holding the lane). Absent once open. |

### `SessionTicket`

`POST /v1/queue/sessions`: the session asked for, and where it stands.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `session_id` | string | yes | — |  |
| `status` | `'queued'` or `'open'` or `'closed'` | yes | — |  |
| `position` | integer or null | yes | — |  |
| `model` | string or null | yes | — | The model the session opens with resident: the one it named, or the one its `max_params_b` chose; null when it named neither (it opens on whatever is resident). |
| `context` | integer or null | yes | — | The context, in tokens, its model was started at, when the session opened at once on a text model (status `open`); null while queued, where the `opened` event carries it, and for a session with no text model. |

### `StartPairing`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `client_name` | string | yes | — |  |

### `StreamOp`

`POST /v1/tts/stream/{id}`: one op. `say` needs `id`, `text` and `take` (no default); `cancel` needs `id`; `cancel_all` and `close` take nothing.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `op` | string | yes | — |  |
| `id` | string or null | no | — |  |
| `text` | string or null | no | — |  |
| `take` | integer or null | no | — |  |

### `StreamOpen`

`POST /v1/tts/stream`: the voice and language of a streaming session; neither has a default.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `voice` | string | yes | — |  |
| `language` | string | yes | — |  |
| `idle_s` | integer | no | `900` | When the client holds no queue session, the stream opens one for itself with this idle_s: no row being said, no op and no touch for this long closes the session and the stream with it. Ignored inside the client's own session. |
| `queue` | QueueRequest or `False` | no | — | Left out, the stream's queue session waits in the line to open, up to an hour; `{"max_wait_s": N}` changes the wait. `false`: refuse (`session_open`, `server_busy`) rather than wait when the server is not free now. |
| `history` | `'none'` or `'previous'` or `'anchor+previous'` or `'anchor'` or `'anchor+recent'` or null | no | — | Drama 3 (CRU-90): `anchor` generates every row with the voice's first `anchors` stored anchor recordings as its only earlier takes; `none` renders each row alone. Left out: `anchor` when the voice stores an anchor, else `none`. A stream keeps no accepted takes, so `previous`, `anchor+previous` and `anchor+recent` are refused `history_with_stream`; history `anchor` on a voice with no stored anchor is refused `anchor_missing`. The book render's `[tts.drama3]` settings don't apply to a stream. Another engine's voice takes only `none` (`option_unsupported`). |
| `anchors` | integer or `'all'` or null | no | — | Drama 3 with history `anchor` (CRU-90): how many of the voice's stored anchors every row is fed, in manifest order (first = most preferred), 0 or more, or `all`; more than the voice has uses what it has. Left out: 1 (speed first). `anchor` needs 1 or more. Another engine's voice refuses it (`option_unsupported`). The open answer's `render_options` says what was used. |

### `TaskCreate`

`POST /v1/tasks`: one operator task. `type` decides which fields are required and which are refused.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | string | yes | — |  |
| `kind` | string or null | no | — |  |
| `id` | string or null | no | — |  |
| `job_type` | string or null | no | — |  |
| `narrator_engine` | string or null | no | — |  |
| `module` | object or null | no | — |  |
| `target` | string or null | no | — |  |
| `scope` | object or null | no | — |  |
| `model` | string or null | no | — |  |
| `form` | string or null | no | — |  |
| `context` | integer or null | no | — |  |
| `cap_bytes` | integer or null | no | — |  |
| `free_floor` | number or null | no | — |  |
| `hard_cap_bytes` | integer or null | no | — |  |
| `single` | boolean or null | no | — |  |
| `confirm` | boolean or null | no | — |  |
| `speed` | boolean or null | no | — |  |
| `consent` | boolean or null | no | — |  |
| `download` | boolean or null | no | — |  |
| `only` | array of string or null | no | — |  |
| `margin` | number or null | no | — |  |

### `TerminalStates`

The states after which a job or a task never changes again.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `jobs` | array of string | yes | — |  |
| `tasks` | array of string | yes | — |  |

### `TextDocument`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `text` | string | yes | — |  |

### `ValidationError`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `loc` | array of string or integer | yes | — |  |
| `msg` | string | yes | — |  |
| `type` | string | yes | — |  |

### `VoiceInfo`

One row of `GET /v1/voices`: a voice and where it stands on this server.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `id` | string | yes | — |  |
| `display` | string | yes | — |  |
| `kind` | string or null | yes | — |  |
| `language` | string or null | yes | — |  |
| `narrator_engine` | string or null | yes | — |  |
| `backend_supported` | boolean | yes | — |  |
| `installed` | boolean | yes | — |  |
| `resident` | boolean | yes | — |  |
| `orphan` | boolean or null | yes | — |  |
| `loadable` | boolean | yes | — |  |
| `reason` | string or null | yes | — |  |
| `revision` | string or null | yes | — |  |
| `fingerprint` | string or null | yes | — |  |
| `source` | string or null | yes | — |  |
| `identity_basis` | string or null | yes | — |  |
| `memory_bytes_estimate` | integer or number or null | yes | — |  |
| `estimate_basis` | string or null | yes | — |  |
| `serving` | object or null | yes | — | The server narrator starts for this voice (`[voice.serving]`, Higgs v3 only): `max_num_seqs`, `mem_fraction`, `context_length` with their notes, and `stall_guard`, the EFFECTIVE runaway-silence guard: `{enabled, frames, rate, max, window, env, basis, note}`, where `env` is the exact `HIGGS_STALL_GUARD` value narrator is started with (`off` when disabled) and `basis` is `default` or `manifest`. |
| `max_chars` | integer or null | yes | — |  |
| `max_chars_basis` | string or null | yes | — |  |
| `pace_basis` | string or null | yes | — |  |
| `inherited_from` | string or null | yes | — |  |
| `manifest` | string or null | yes | — |  |
| `sample_rate` | integer or null | yes | — |  |
| `takes` | integer | yes | — |  |
| `needs_reference` | boolean | yes | — |  |
| `pace` | object or null | yes | — |  |
| `ref` | string or null | no | — | The tag this voice follows on its repo (`crucible`); null for an exact-sha pin. |
| `latest_revision` | string or null | no | — | The commit the tag named at the last explicit check (`POST /v1/voices/updates`, `crucible voices check-updates`, or a pull); never looked up by this GET. |
| `update_available` | boolean | no | `False` | A pull would move this voice from `revision` to `latest_revision`. |
| `update_checked_at` | string or null | no | — | When the tag was last looked up. |
| `update_error` | string or null | no | — | Why the last look-up failed; the voice stays on the revision it has. |
| `sampling` | object of integer or number or null | no | — | `{temperature, top_p, top_k}` this backend's arm renders take 0 with: the sampling Crucible writes into narrator's voice document. |
| `edge_fade_ms` | object of integer or number or null | no | — | `{in, out}`: raised-cosine fades, in milliseconds, at each chunk edge on this arm. |
| `edges` | object or null | no | — | How this voice's chunks join, what an assembler reads: `pads` (true: the engine bakes the silence into each chunk and the assembler concatenates; false: it emits bare speech, and the assembler fades each edge and inserts the gaps), and `fade_in_ms`, `fade_out_ms`: the engine's numbers, or the `edge_fade_ms` the voice states instead. Null where this backend has no arm of the voice. |
| `chunk_gap` | object or null | no | — | The silence to add after each chunk: `inject_s` (net of the model's own tail), `target_join_s`, `model_self_tail_s`, optional `reader_sentence_gap_s` and `model_internal_gap_s`, and `rule`, `method`, `source`, `measured_on`. Null: not measured (keep the app's default join), never a zero gap. |
| `reference_seconds_cap` | integer or number or null | no | — | The most reference-clip audio this arm takes, in seconds. Null: the manifest states none and the engine's own cap applies (30 s on Higgs v3 and Drama 3). |
| `allowed_controls` | array of string or null | no | — | The inline control tokens (`<\|group:name\|>`) this arm allows; `[]` allows none. Null: the manifest states none and the engine's own list applies. |
| `history_modes` | array of string | no | — | The render histories a tts job may ask this voice for (`params.history`): `none` renders every chunk alone; `previous` generates each chunk with its chapter's previous accepted take (text and audio); `anchor+previous` adds the chapter's first; `anchor` generates every chunk with the voice's real recordings as its only earlier takes; `anchor+recent` with those recordings and then the most recent `history_chunks` accepted takes of its run. Drama 3 voices take all five; a job that states none renders with `[tts.drama3] history`, default none. |
| `anchor` | object or null | no | — | The voice's first (most preferred) stored anchor clip (`crucible voices set-anchor`): `seconds`, `sha256`, `transcript_preview`. Null: none stored. |
| `anchors` | array of object | no | — | Every stored anchor clip, most preferred first (CRU-88; `set-anchor --add` appends one), each `{seconds, sha256, transcript_preview}`. `history: anchor` and `anchor+recent` feed the first `anchors` of them (default 3). |
| `anchor_layout` | string or null | no | — | Where a Drama 3 voice's anchors go in the prompt (`[voice] anchor_layout`, `crucible voices anchor-layout`): `history` (the default) as earlier user/assistant turns ahead of the recent takes; `references` as numbered references in the system block, the layout a voice finetuned that way trained on. Null: not a Drama 3 voice. |
| `target_chars` | integer or null | no | — | The chunk length this voice packs toward, in characters (`[voice.pace] target_chars`); null states none. |
| `adapter` | string or null | no | — | The Drama 3 LoRA adapter this voice runs, as its sha256's first 12 hex digits (the `lora-` part of `fingerprint`); null for a voice with none. The same voice on two machines has the same id and adapter. |
| `base_revision` | string or null | no | — | The weights this voice runs over: the base's revision under an adapter (it differs per machine by design: the PC's GPTQ int4, the Mac's pin), else the voice's own `revision`. |

### `VoiceSourceLabel`

How to name a voice row's `manifest` source to a person, and the tone to show it in.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `label` | string | yes | — |  |
| `tone` | `'ok'` or `'warn'` or `'floor'` | yes | — |  |

### `WaiterCreate`

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `who` | string | yes | — | Who is waiting for the GPU. |
| `why` | string or null | no | — | What for. |

### `YesNoAnswer`

A yesno question's probability.

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'yesno'` | no | `'yesno'` | `yesno`. |
| `p` | number | yes | — | Renormalised P(Yes). In report mode with `A` or `B` missing it is the returned one renormalised alone — 1.0 or 0.0, which is honest and useless: gate on `label_mass`. |
| `logprob` | number or null | yes | — | ln `p`; add ln `label_mass` for the un-renormalised mass. NOT calibrated. Null when `p` is exactly 0 (`-Infinity` is not JSON) — a report-mode answer with `Yes` missing. |
| `label_mass` | number | yes | — | The raw probability the letters `A` and `B` held together before renormalising (over the letters RETURNED, in report mode). Low means the model wanted to say something that is not an option. A renormalised probability times it is the un-renormalised mass. |
| `missing_labels` | array of string or null | no | — | Present only when the request said `missing: "report"` — absent, not null, otherwise: `["Yes"]` or `["No"]` when that letter was not among the top tokens the engine returned, `[]` when both were (both missing is refused). |

### `YesNoQuestion`

Is a statement true of the state? `p` is P(Yes).

| field | type | required | default | what it is |
| --- | --- | --- | --- | --- |
| `type` | `'yesno'` | yes | — | `yesno`. |
| `instructions` | string | yes | — | The statement to judge: "The message conveys urgency". |
