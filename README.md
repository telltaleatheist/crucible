# Crucible

An inference server for Owen's apps. One server binary per backend, one API, any client.

Start with [the intent of Crucible](docs/INTENT.md) for the product contract:
app-managed setup, independent Windows operation, optional WSL, shared model
ownership and external providers. It takes precedence over older phase plans on
product direction; release validation records what is actually verified.

BookForge, Foundry, Content Studio and Briefcase all need the same class of hardware: a
GPU with a language model, a vision-language model, a TTS model, an aligner or a voice
converter resident on it. Crucible is the thing that gets hot. It runs the models. It
never knows what an audiobook or a cleanup pass is.

**Two roles, and the word for each.** A Crucible process is an **engine** — it serves job
types on a backend (`cuda-linux`, `mlx-darwin`, `llama-windows`) — or an **orchestrator**:
a hollow thing that keeps time and plays nothing, managing exactly one engine and carrying
no model data itself. On Windows the controller (`crucible orchestrator`, formerly
`crucible host`) manages the native engine or the WSL2 guest it sets up; the tray is its
independent desktop control. A Mac or a rented box is an engine with
no orchestrator. Apps always hold ONE address per machine and it is the engine's. See
`docs/internals/host-and-platform.md`.

Which model to ask for, for which work, measured: `docs/WHICH-MODEL.md`.

See `docs/DESIGN.md` for the architecture and `docs/internals/` for the rules each part of
the code keeps; the phase plans that built it are in `docs/history/` and are not maintained.
An app that wants a Crucible on *this* machine uses `sdk/bootstrap/` (`@crucible/bootstrap`, `docs/internals/bootstrap.md`): detect the host, install the server, make sure its service is running, read its config, ask its health — never a child process.

**Status: every job type is built.** Every model, voice and aligner manifest says, per
backend block, whether its memory figure was **measured** on a real card or **declared**
(an engine's own configured reservation, or the weights plus a stated overhead), and the
two are never blurred. Most text and page figures, the aligner and the Mac's ASR are
measured; the CUDA ASR engines and the narrator voices are declared
(`docs/internals/asr-and-align.md`, "Manifest figures"; `docs/internals/voices.md`).

`scripts/keeper-tts-live.sh` measures `tts`: one command on a machine
with a free card, which renders a chapter and prints the measured lines to paste back.

What exists: config, token, backend detection, API v1, the queue, provenance sidecars,
manifests with pinned revisions, per-job-type envs, managed vLLM / mlx-lm / narrator
engines, the accelerator guard and the probe over it, and a TypeScript client that speaks
all of it.

## Hosts

| Backend | Host | Detected by |
|---|---|---|
| `cuda-linux` | Linux with an NVIDIA card | `nvidia-smi` (PATH, then `/usr/lib/wsl/lib/nvidia-smi`) |
| `mlx-darwin` | Apple Silicon macOS | `arm64` + `import mlx.core` |
| `llama-windows` | Native Windows | NVIDIA when available; otherwise the CPU build of llama.cpp |

Windows installation starts a native engine immediately, and then the tray moves the
machine to a Linux engine inside WSL2 BY ITSELF (docs/history/PHASE19-AUTOMATIC-WSL.md):
nothing to click, beyond the administrator prompt and the restart Windows may ask for. A
machine that cannot host WSL2 stays on the native engine and the tray's menu says why; one
set to `[orchestrator] wsl = "never"` in its `config.toml` keeps the native engine by choice.
Linux without a working `nvidia-smi`, Intel Macs, and unsupported platforms are
refused by name. Native Windows explicitly supports its CPU backend.

## Install

### One line, per machine

Every sequence, in both directions, is `docs/INSTALL-UNINSTALL.md`. The short of it:

```bash
# Linux with an NVIDIA card, or macOS on Apple Silicon
curl -fsSL https://github.com/telltaleatheist/crucible/releases/latest/download/install.sh | sh

# a rented Linux GPU box, reached over the network — the bearer token is the lock
curl -fsSL https://github.com/telltaleatheist/crucible/releases/latest/download/install.sh \
  | CRUCIBLE_INIT_TOKEN="$CRUCIBLE_TOKEN" sh -s -- --token-env --host 0.0.0.0 --install llm --min-free-gib 60

# and off again, keeping the weights
curl -fsSL https://github.com/telltaleatheist/crucible/releases/latest/download/install.sh | sh -s -- --uninstall
```

```powershell
# Windows: native engine and desktop controls, then the tray moves it to WSL2 by itself
irm https://github.com/telltaleatheist/crucible/releases/latest/download/install.ps1 | iex

# and off again, the Windows half and the guest with it
irm https://github.com/telltaleatheist/crucible/releases/latest/download/install.ps1 -OutFile install.ps1
.\install.ps1 -Uninstall -WslToo
```

**From another device.** After an install only the machine itself can reach Crucible: the
Linux engine listens on `127.0.0.1` inside WSL2. On a Windows PC, opening it to the network
is the owner's choice and one action, in PowerShell on Windows (not inside WSL):

```powershell
crucible lan enable     # one administrator prompt, on this PC's screen
crucible lan status     # what still stands in the way, if anything does
crucible lan disable    # removes exactly what enable added
```

It adds a port forward on 7100 into the guest and a firewall rule for TCP 7100 on **Private
networks only**. A network Windows has marked **Public** stays shut: `lan enable` says so by
name and offers to mark it Private (`--make-private` says yes without asking); answer no on a
cafe, hotel or other shared network. Left Public, sharing is on and still nothing gets in,
and `lan enable` and `lan status` end `degraded` and say so. Nothing on this PC can see a router
that keeps its devices apart (guest Wi-Fi often does); the final test is the other device
connecting (`crucible pair <this PC's address>` on it). The Crucible window's Settings →
"Share on your network" runs the same code. On Linux or a Mac there is no forward: install
with `--host 0.0.0.0` (or set `[server] host`) and open the port in that machine's firewall.
`docs/INSTALL-UNINSTALL.md` §4.1 has the whole of it.

The `latest` URLs select the promoted stable release. To validate a prerelease, use
its explicit `releases/download/v<version>/install.sh` or `install.ps1` URL. A
candidate is not promoted until its complete assets and installation checks pass.

`crucible uninstall --dry-run` prints every step and touches nothing; `--json` is the same
plan for an app. Weights are KEPT unless `--purge-weights`, and the bearer token is not —
`config.toml` goes on every uninstall, so a reinstall re-pairs.

### An environment comes from its publisher, once

`crucible install <type>` builds that job type's environment from its recipe
(`crucible/envs/<type>/<recipe>.txt`) with pip, into
`~/.crucible/envs/<type>/`, from PyPI and the indexes the recipe pins
(`docs/internals/config-envs-weights.md`, "Code, not environments"):

```bash
crucible install asr            # ~2.9 GB on disk, from the mirrors
crucible install llm
crucible install tts --narrator-engine higgs-v3
crucible install rvc            # also installs denoise, which shares the env
```

Nothing about this depends on the machine's own Python, its version or its
packages. The venv is made from the server's own interpreter, or — for a recipe
that names a version the server does not run, as the CUDA SGLang Higgs one does
— from a CPython downloaded from python-build-standalone at a pinned digest,
into `~/.crucible/interpreters/<version>/`, once. There is no PATH search: an
interpreter nobody pinned is `interpreter_not_pinned` before `venv` runs.

**An env is touched only when its own recipe moved**, and then by
`pip install -r` into the venv that is already there — pip skips what is
satisfied, so the cost is the difference. `--force` is the one thing that
deletes an env, for one that is genuinely broken. The recipe's two halves are
stamped apart, because they move for different reasons: a moved git sha on a
`name @ git+…` line costs one `pip install --no-deps` of that line and leaves the 13 GB around
it alone.

```bash
crucible install tts --narrator-engine higgs-v3          # bring it to the recipe
crucible install tts --narrator-engine higgs-v3 --force  # delete it and start again
```

`crucible doctor` says, per env, which recipe it was installed from and what an
install would do to it now — nothing, `narrator_sha_drift` or
`env_recipe_drift`.

### The server itself

```bash
conda create -n crucible python=3.11 -y
conda activate crucible
pip install -e .            # add [test] for the test suite: pip install -e '.[test]'
```

A conda env is how a DEVELOPER runs a checkout. A machine that only runs
Crucible gets `install.sh` or `install.ps1`, which download the pinned CPython
and pip the release's wheel into it, and need no conda at all
(`@crucible/bootstrap`'s job).

## Use

```bash
crucible init --enable-echo     # detect the backend, mint a token, write the config
crucible doctor                 # probe the host; exit 0 only when healthy
crucible orchestrator           # win32: the tray that manages this machine's engine
                                # (`crucible host` is the same verb, deprecated)
crucible doctor --json          # the same report, machine-readable
crucible token --show           # print the bearer token
crucible serve                  # foreground; 127.0.0.1:7100 by default
crucible service install        # …or run it as this machine's service (docs/internals/host-and-platform.md);
                                #   also start|stop|status|uninstall, all idempotent
crucible install llm            # build the llm env from envs/llm/<backend>.txt
crucible install tts --narrator-engine higgs-v3   # ...and a tts env, one per engine
crucible install llm --force    # ...or delete a broken one and build it again
crucible capability             # what this host's card can hold, and why (dry run)
crucible capability --write     # record that verdict in config.toml
crucible ladder                 # measure what this card can do (install runs it too);
                                #   --no-gpu for the nvidia-smi rung alone
crucible models list            # model manifests and their standing here
crucible models pull <id>       # fetch a model's weights at its pinned revision
crucible voices list            # voice manifests and their standing here
crucible voices pull <id>       # fetch a voice at the commit its `crucible` tag names now
crucible voices pull --all      # move every installed voice to its tag's commit
crucible voices check-updates   # look the tags up; say which voices a pull would move
crucible rvc list               # RVC voice-conversion manifests and their standing
crucible rvc pull <id>          # fetch and unpack one RVC model's archive
crucible denoise list           # separator manifests and their standing here
crucible denoise pull <id>      # fetch one separator's checkpoint and its config
```

Every verb above acts on **this machine's installation** and takes no address.
`crucible api …` is the other half — a **client**, over HTTP, against a server that may be
this machine's, the one in WSL, or one across the tailnet:

```bash
crucible api info                                    # the local engine
crucible api info --url http://192.168.68.20:7100 --token <token>   # or anywhere
crucible api job submit --type tts --model deathstalker \
    --params @chunks.json --follow --artifacts-dir ./out
crucible api stream open --voice sigma --language en  # serialized tts, one row at a time
crucible api chat --model qwen3.5-9b --message "…"    # the cleanup / translation door
crucible api decide --model qwen3.5-9b --state @ticket.txt \
    --yesno refund "The customer asks for a refund"  # the decision door, snap's grammar
```

One binary, two kinds of verb; the full command list, the job-type bodies and what a
fine-tuning script calls are in `docs/API-CLI.md`.

### The web console and the playground

Every server serves its own web console at `http://<host>:<port>/` (127.0.0.1:7100 by
default). The easy way in: right-click the Crucible icon in the tray (the menu bar on a
Mac) and choose **Open web console**; the browser opens already signed in. `crucible local
open-console` does the same from a terminal.

The console's **Playground** button (or **Open playground** in the tray, or `crucible local
playground`) opens one page per image, video and audio model: Qwen-Image, LTX-2.5, Stable
Audio 3 sound effects and music, YuE2 songs, and whatever model a later build declares. Type
a prompt, press **Generate**, and the picture, clip or sound plays on the page with a
download link. A job sent while the server is busy waits its turn in the queue, and the
page shows its place in line and then its progress. A model this server does not have yet
is still offered: the first Generate downloads its engine and weights (the page shows the
download's progress) and then sends the job by itself. Only a model this machine cannot run
(no build for its backend, a card too small, a gated model with no Hugging Face token) is
listed with the reason instead. The page is for trying a model out, with the few settings
each one takes; editing, inpainting and voices stay in the apps.

`crucible init` refuses if a config already exists (`--force` replaces it and mints a
**new** token, which every client then needs). It refuses outright if no backend is
viable, naming the reason.

### What this server can hold

`crucible install <type>` does not only build an env. When the env is in place it
compares this host's accelerator against the models that type needs, writes the
`[jobs] enable_<type>` flag from the answer, and records the **reason** in a
`[capability]` table beside it (`docs/internals/engines-and-capability.md`). A type turned off records the
number that turned it off, so the refusal a client gets names it:

```
'tts' is disabled on this server: tts — disabled: the smallest of 7 voices is
zeroshot at 17.7 GiB and there is only 3.0 GiB available (6.0 GiB card less a
3.0 GiB desktop allowance) — short by 14.7 GiB. Higgs v3 is not quantized and will
not be, so this is not a tuning choice — the engine is disabled on this
accelerator. Turning [jobs] enable_tts on would not change any of those numbers;
it would only move the failure to the first request.
```

That last sentence is the point. The old refusal said *"set `[jobs] enable_tts = true`
in config.toml"*, which on a card that cannot hold Higgs is an instruction to produce
an OOM. A refusal that recommends a fix which cannot work is worse than one that just
says no.

`crucible capability` asks the same question without building anything, and is a **dry
run** unless given `--write`. Even with `--write` it may only turn a type **off**: a
flag means "this server offers this type", which needs the card to fit *and* the env to
exist, and only `crucible install` knows the second.

Selection runs on the **declared** `memory_bytes_estimate` in each manifest, against
`total` accelerator memory less `[accelerator] desktop_allowance_bytes` — 3 GiB flat on
`cuda-linux`, 25% of unified memory on `mlx-darwin`. Free VRAM is deliberately not
consulted: a capability is a fact about the host, not about the second `install` ran in,
and the accelerator guard already refuses `insufficient_memory` at load time with the
measured figure.

### Binding and the tailnet

`crucible serve` binds `127.0.0.1:7100` by default, which only this host can reach. To
serve other machines — the expectation is Owen's headscale tailnet, where no port is
public — bind wider:

```bash
crucible serve --host 0.0.0.0          # every interface
crucible serve --host 100.x.y.z        # just the tailnet address
```

The bearer token is the lock either way. `serve` prints which of the two it did.

### State on disk

Everything lives under `$CRUCIBLE_HOME`, default `~/.crucible`:

```
config.toml        mode 0600 — server name, bind defaults, backend, and the token
jobs/<id>/inputs/  the job's inputs, materialised before it is queued
jobs/<id>/artifacts/   its outputs and their .provenance.json sidecars
uploads/<blob_id>  blobs from POST /v1/uploads
envs/llm/          the llm job type's env, built by `crucible install llm`
envs/tts-<engine>/ the tts job type's env, one per narrator engine on cuda-linux
                   (one shared `envs/tts/` on mlx-darwin, where they can share)
envs/<type>/       a worker job type's env — `asr`, `align`, `rvc` — built by
                   `crucible install <type>` from `envs/<type>/<backend>.txt`
interpreters/<v>/  a CPython a RECIPE asked for that the server does not run,
                   from python-build-standalone at a pinned digest, once
server/            the server's own CPython with the release's wheel in it,
                   stamped `.crucible` with that interpreter's digest
downloads/         an interpreter archive or a wheel, while one installs.
                   Empty afterwards
models/<id>/<backend>/  weights, stamped with the revision they were pulled at
voices/<id>/<backend>/  the same for voices — a separate namespace on purpose
rvc/<id>/<backend>/     the same for RVC models — a third namespace, because
                        `sigma` is both a voice id and an RVC model id
rvc-base/          urvc's shared embedder and pitch predictors — the engine's
                   rather than any model's, placed by `crucible rvc pull-base`
                   (docs/internals/jobs-runtime.md 10.3)
denoise-models/    audio-separator's model_file_dir: the separator checkpoint
                   and its YAML config, under the names the library resolves by,
                   placed by `crucible denoise pull` — a FLAT directory, so the
                   stamp is `crucible-pull-<id>.json`, one per model
                   (docs/internals/jobs-runtime.md 10.4)
logs/engine-<id>.log    one engine's stdout and stderr, command line first
logs/<type>-<job id>.log  one worker's stderr, for `asr` and `rvc` — one file per
                        job, because their workers live and die with one. The
                        resident aligner's is `engine-<id>.log`, like any other
                        thing that holds the card across jobs
```

`CRUCIBLE_HOME` is read on every call, so a second server (or a test, or the live
keeper) can be pointed somewhere else:

```bash
CRUCIBLE_HOME=/tmp/crucible-a1 crucible init --enable-echo
CRUCIBLE_HOME=/tmp/crucible-a1 crucible doctor --json
```

### The token

`crucible init` mints 32 random bytes (`secrets.token_urlsafe(32)`) and writes them to
`[auth] token` in `config.toml`. The file is created at mode 0600 under a 0700 home, so
it is never briefly world-readable. Nothing else stores it: no keyring, no env var, no
copy. `crucible token --show` prints it (the `--show` flag is required so it cannot be
printed by accident); `crucible doctor` reports the file's mode and calls the server
unhealthy if it is not 0600.

## API v1

Base `http://<host>:<port>/v1`. Every route except `ping` needs both
`Authorization: Bearer <token>` and `X-Crucible-Api: 1`. Auth is checked first, so a
request with neither is answered 401.

| Route | Auth | Notes |
|---|---|---|
| `GET /ping` | no | `{crucible, name, api_version}` — tells "wrong token" from "not a Crucible" |
| `GET /info` | yes | server, host, `job_types` (what you can POST) and `capabilities` (what it can serve — **one row per capability**, so a model is described once, in one shape, wherever you find it) |
| `GET /health` | yes | `{status, queue_depth, resident_models, resident_kind}` |
| `GET /models` | yes | every model manifest and where it stands here |
| `GET /voices` | yes | every voice manifest and where it stands here |
| `GET /openai/models` | yes | the resident model in OpenAI's list shape |
| `POST /openai/chat/completions` | yes | proxied to the resident engine, streaming or not; **never loads one** |
| `POST /decide` | yes | a probability distribution over each question's fixed answers, from one forward pass at the resident model; **never loads one** (`docs/internals/engines-and-capability.md`, "The decision door") |
| `GET /accelerator` | yes | what is on the card right now, who is holding it, and which of them are Crucible's. It **reports and never evicts** |
| `POST /uploads` | yes | multipart `file=@...` → `{blob_id, bytes, sha256}` |
| `POST /jobs` | yes | `{type, model?, params, inputs}` → 202 `{job_id}`, or **409 `server_busy`** naming who has the card — one job at a time, and the server does not queue |
| `GET /jobs/{id}` | yes | status, progress, position, error, artifacts |
| `GET /jobs/{id}/events` | yes | SSE, resumable with `Last-Event-ID` |
| `GET /jobs/{id}/artifacts/{name}` | yes | bytes; `{name}.provenance.json` always exists |
| `DELETE /jobs/{id}` | yes | cancel |

### One known break between client versions, measured

`api_version` is 1 and stays 1: every route, job type and event kind added since
v0.2.0 is additive, and a v0.2.0 client's `ping`, `health`, `models`, `chat` and the whole
job path keep working against a v0.3.0 server. **`info()` is the exception**, and only on
a server with `tts` enabled: the v0.2.0 client read every capability with API v1's
descriptor shape, and a voice row carries no `source`, so it throws
`info.capabilities[2].models[0] has no field "source"` and the call is lost. Measured
against a real server on 2026-09-13 rather than reasoned about.

That was the client being over-strict rather than the wire breaking, and it is fixed in
v0.3.0 for good: a capability whose rows this build cannot read is now **carried** as
`{jobType, models, unreadable}` instead of ending the call, exactly as an unknown event
kind is. The two shapes the client claims — `llm` and `tts` — stay strict.

The practical rule: **upgrade the client before enabling a new capability on a server an
old client talks to.**

Errors are always `{"error": {"code", "message", "details"?}}`. Refusals name the thing
refused: `unauthorized`, `api_version_mismatch` (426, naming both versions),
`unknown_job_type`, `job_type_disabled`, `unknown_model`, `unknown_blob`, `unknown_job`.

**`server_busy` (409) is the one to build a client around.** Crucible runs one job at a
time and **refuses a second rather than queueing it** — queues belong to clients, admission
belongs to the server (Owen, 2026-09-13; `docs/ARCHITECTURE.md` section 3), and the
streaming door has always answered this way. The refusal carries the facts a client needs
to explain itself and to back off, so it never has to poll blind:

```json
{"error": {"code": "server_busy",
  "message": "this server is busy with job 51e14d2c… (tts 'sigma'), running since …",
  "details": {"holder": "bookforge/owens-pc crucible-client/0.4.0",
              "job_id": "51e14d2c…", "type": "tts", "model": "sigma",
              "status": "running", "since": "2026-09-13T18:02:11Z",
              "progress": 0.42, "message": "rendering 118 of 280"}}}
```

`holder` is the recorded User-Agent, and is `null` when the client sent none — **null means
it did not say**, never "nobody". `status` is what dates `since`: `running` from `started`,
`queued` from `created`. A streaming session busies the card without busying the lane, so
the job types that talk to the resident engine or move it are additionally refused
`engine_in_use`, naming the holder.

Inputs come either inline or by blob:

```json
{"type": "echo",
 "params": {"delay_ms": 25},
 "inputs": {"page.png": {"blob_id": "…"},
            "note.txt": {"inline_base64": "aGVsbG8="}}}
```

SSE events are `queued`, `progress {fraction, message, ...}`, `artifact {name}`, `done`,
`failed {error}`, `cancelled {status}`, each with an integer `id`, plus whatever a job
type adds: `tts` sends `chunk`, `align` sends `cue`. **A kind your client has never heard
of is not an error.** The vocabulary grows without moving `api_version`, on the ground
that a client which does not know a kind still sees every `progress`, `artifact` and
`done` it saw before — so `@crucible/client` carries one through as
`{event: 'unknown', kind, data}` and never treats it as terminal. It stays strict about
every kind it does know: a `chunk` missing `capped` is still a protocol error. Reconnect with
`Last-Event-ID: <n>` to get everything after `n`, including the replay of a job that has
already finished. A job type may add its own measurements to a `progress` event beside
the fraction and the message — `asr` sends `stage`, `processed_s`, `total_s` and `cues`,
because a percentage that is still rounding to zero six minutes into an eighteen-hour
book is not the useful number.

### `echo`

The phase-1 test job type: it copies each input to an artifact of the same name,
emitting progress between the copies. It is registered only when
`[jobs] enable_echo = true` (`crucible init --enable-echo`); otherwise
`POST /jobs {"type": "echo"}` is refused with `job_type_disabled`. Its one parameter is
`delay_ms` (0-60000, default 25), which exists so SSE ordering and cancellation are
testable. Unknown parameters are refused, not ignored.

Cancellation is cooperative: a queued job is cancelled immediately, a running one is
told to stop and ends `cancelled` at its next checkpoint (`DELETE` answers
`{"status": "cancelling"}` in that case).

### `llm`

The first capability that touches the accelerator. Crucible runs one language model at a
time and puts an OpenAI-compatible surface in front of it; the prompts, the chunking and
the rubrics stay in the app.

Three models ship. **`qwen3.5-9b`** is Owen's cleanup model, measured at 20.95 GB on the
3090 Ti at its 12288-token context and 20.38 GB on the Mac Studio, and the model both
machines have actually run. **`qwen3.8-27b`** is the same 27B the Mac Studio runs at
bf16: roughly 56 GB with KV, so it loads on 64 GB of unified memory and is refused on the
3090 Ti by name, which is the point of carrying a `cuda-linux` block it can never satisfy.
**`qwen3.8-27b-4bit`** is that 27B quantized to int4 — Crucible's equivalent of Owen's
Ollama tag `qwen3.8:27b-24g`, the 27B he actually runs on the 3090 Ti.

That last one is where the two backends stop agreeing. Its `[model] context_default` is
the tag's 98304, which `mlx-darwin` serves; on a 24 GB card 98304 tokens of its KV is
7.9 GiB that is not there once 18.6 GB of weights are down, and `load-model` is refused
by name for it. So its `[backends.cuda-linux]` block carries a `context_default` of its
own, 16384 — measured, and the same context BookForge's own text server runs this model at
on this card. **A model is FOR a context; an accelerator has room for one.** Where the
two differ the backend block says so, and where it is silent the model's number stands.

```bash
crucible init --enable-llm        # or add [jobs] enable_llm = true to an existing config
crucible install llm              # pip envs/llm/<backend>.txt into ~/.crucible/envs/llm
crucible models list              # what this build ships and where each one stands here
crucible models pull qwen3.5-9b   # ~19 GB from HuggingFace at the manifest's pinned sha
crucible doctor                   # reports the env's presence and the versions installed
```

Then, over the API (`AUTH` is the two headers every route needs):

```bash
# load it — a normal job, on the same exclusive lane as everything else
curl "${AUTH[@]}" -H 'Content-Type: application/json' \
  -d '{"type": "load-model", "model": "qwen3.5-9b"}' "$BASE/jobs"
curl -N "${AUTH[@]}" "$BASE/jobs/$JOB_ID/events"    # queued, warming..., done {resident}

# chat — proxied verbatim to the engine, streaming or not
curl "${AUTH[@]}" -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.5-9b", "messages": [{"role": "user", "content": "hello"}]}' \
  "$BASE/openai/chat/completions"

# unload — the card comes back
curl "${AUTH[@]}" -H 'Content-Type: application/json' \
  -d '{"type": "unload-model", "model": "qwen3.5-9b"}' "$BASE/jobs"
```

| Route | Notes |
|---|---|
| `GET /v1/models` | every manifest, with `backend_supported`, `installed`, `resident`, `loadable`, `reason`, `memory_bytes_estimate`, `context_default` |
| `POST /v1/jobs {type: "load-model", model}` | events `queued`, `warming {message}` (several, from the engine's readiness), `done {resident}` |
| `POST /v1/jobs {type: "unload-model", model}` | a normal job; `done {resident: null}` |
| `POST /v1/openai/chat/completions` | proxied to the resident engine, `stream` honoured |
| `GET /v1/openai/models` | the resident model in OpenAI's list shape, or an empty list |

`GET /v1/info` gains an `llm` capability carrying the `/v1/models` rows, and
`GET /v1/health` reports `warming` while a load runs plus `resident_models`.

#### One resident model at a time

Phase 2 holds exactly one model on the accelerator. Loading a second **unloads the
first** — you see that in the load job's `warming` stream. LRU across several comes
later.

The chat proxy never loads a model. If the body's `model` is not the resident one the
answer is **409 `model_not_resident`**, naming what is resident (or that nothing is):

```json
{"error": {"code": "model_not_resident",
           "message": "'gpt-4' is not resident on this server; 'qwen3.5-9b' is. Crucible never loads a model to answer a chat request — submit a {\"type\": \"load-model\"} job first.",
           "details": {"requested": "gpt-4", "resident": "qwen3.5-9b"}}}
```

#### Models are manifests

`models/<id>.toml` in this repo is the whole definition of a model: its id, family,
default context, and one block per backend naming the engine, the HuggingFace repo, the
**pinned commit sha**, a memory estimate and the engine's args. Validation is strict —
an unknown key is refused, every listed key is required, and a branch name is not a pin.
Weights land in `~/.crucible/models/<id>/<backend>/` and are only considered installed
once the pull has stamped `crucible-pull.json` there at the revision the manifest names.

The HF token for a private repo comes from `$HF_TOKEN` or `[hf] token` in `config.toml`;
without one, a private repo is refused by name.

#### Envs are recipes

`envs/llm/cuda-linux.txt` (vLLM) and `envs/llm/mlx-darwin.txt` (mlx-lm) are pinned pip
requirements, and they are THE source of truth: `crucible install llm` installs them into
`~/.crucible/envs/llm/` with pip and stamps `crucible-env.json` with what it installed.
The stamp records the recipe's two halves apart — the environment's digest and each
direct reference's commit — so `crucible doctor` can say which moved, and
`crucible install` can answer each with the command that costs what that change is
worth. Engines are spawned from that env's python, so the API server process never
imports torch or mlx.

Heavy wheels never come from GitHub Releases: they come from PyPI and the indexes the
recipe pins, per machine, and only when the recipe moved.

#### The accelerator guard

Before any engine starts, Crucible looks at the card and **refuses rather than
competing**. It never evicts anything.

They are checked in this order — what can never be fixed, then what an install or a pull
would fix, then what the accelerator says right now — so a 27B on a 24 GB card is refused
for being a 27B on a 24 GB card rather than for needing a 55 GB download first:

| Refusal | When |
|---|---|
| `unknown_model` (400) | no manifest with that id |
| `backend_unsupported` (400) | the manifest has no block for this host |
| `insufficient_memory` (409) | the estimate exceeds the accelerator's **total** — never loadable here |
| `card_lacks_feature` (409) | this card cannot start the model's engine at ANY precision, whatever its memory — today, the measurement ladder (`crucible ladder`) found vLLM does not start on it. Quotes that run. A card merely without bf16 is NOT refused: a bf16 block runs in fp16 there (Owen, 2026-09-26: *"we can quantize if we need to. no less than 4"*) |
| `env_missing` (409) | `~/.crucible/envs/llm` is not installed |
| `model_not_installed` (409) | no weights at the manifest's pinned revision |
| `accelerator_busy` (409) | a process that is not Crucible's holds more than 1 GiB — named, with its pid. On `llama-windows` only a stray `llama-server` counts: a Windows desktop shares its card with the compositor and the shell by design, so there the guard asks for room and not for solitude |
| `insufficient_memory` (409) | not enough **free** memory right now — both numbers named, with whoever else is on the card in `details.processes` |

All of these happen **before the job is queued**, so a client is told by name instead of
watching a job fail a minute later.

> **Measured limitation, WSL2.** The driver shim inside WSL2 answers
> `nvidia-smi --query-compute-apps` with an **empty list** even while a process in that
> same VM holds 17 GB of the card. `memory.free` under WSL2 *is* accurate for the whole
> card, so Crucible also refuses when VRAM is in use that no listed compute app accounts
> for, past `[accelerator] desktop_allowance_bytes` — the host desktop's own graphics
> memory, a declared fact in `config.toml` (3 GiB by default; use `0` on a headless box).
> On Apple Silicon that rule does not apply: "used" unified memory is the OS and the
> user's apps, so the free figure is the whole check.

#### Measured on the cards

Each text and page model's backend blocks in `crucible/models/<id>.toml` carry its memory
figure with its basis (`measured` on a real card, with the run it came from, or `declared`); `docs/MEASUREMENTS.md` says how each figure was
taken. The engine settings those runs forced (vLLM's pinned-memory and sampler variables,
a `--gpu-memory-utilization` that leaves the desktop its share, `--max-num-seqs`,
`--skip-mm-profiling` on text-only blocks) are in `docs/internals/engines-and-capability.md`,
"vLLM", and in each manifest's own notes. `./scripts/keeper-llm-live.sh` is the live check
on either backend, locally or over the tailnet (`CRUCIBLE_URL`, `CRUCIBLE_TOKEN`).

#### Logs

Each engine's stdout and stderr go to `~/.crucible/logs/engine-<model id>.log`, starting
with the exact command line that was run. That is where a failed load's reason is, and
the `engine_failed` error quotes its last 40 lines.

#### Engines stop with SIGTERM

`stop()` signals the engine's process group and waits. Crucible **never** SIGKILLs a
process holding CUDA — that wedges WSL2 until Windows reboots. If an engine will not go
within 180 s, the refusal says so and names the log rather than escalating.

### `tts`

Narration (`docs/internals/jobs-runtime.md` section 10, `docs/internals/voices.md`). The largest job type, and the only one where the thing that
produces the bytes is not called a model: **`model` is the voice id**, because for Higgs
that is not a pun — a v3 voice *is* the merged checkpoint the engine was started on.

```bash
curl -sS -X POST "$BASE/v1/jobs" -H "$AUTH" -H 'X-Crucible-Api: 1'   -H 'Content-Type: application/json' -d '{
    "type": "tts", "model": "deathstalker",
    "params": {"language": "en", "take": 0, "chunks": [
      {"index": 41, "text": "He had been walking for some time."}]}}'
```

Out come `<index>.flac`, mono 24 kHz PCM_16 — byte for byte the format BookForge's
assembly and resume already expect — plus one `chunk` event per row:

```
chunk {index, seconds, chars, chars_per_sec, tokens, capped, take, guard}
```

The division it draws is the point of the design: **the model judges, the server forwards,
the client orders** (Owen's ruling of 2026-09-13; it amends the first TTS design, which
said "the server measures and the client judges"). Crucible measures
the first seven and still decides nothing about a chunk — no retake, no re-split, no
substitution. `guard` is the verdict narrator's own retake ladder reached, forwarded
verbatim and `null` when narrator sent none; Crucible does not read inside it.

**`capped` and `tokens` are `null` today, and null is not `false`.** narrator computes a
frame cap and never puts it on its wire, so Crucible publishes "narrator did not say"
rather than inventing an answer. Until narrator carries it, the event cannot tell a long
sentence from a runaway — which is the one thing it exists to tell — and that is written
down as owed rather than papered over.

**A render loads its own voice**, unlike a chat, which never does. A chat is fine-grained
and unattended and two clients alternating would thrash the card; a render is an
operator's explicit order that owns the exclusive lane for its whole duration. It emits
`warming` while it loads.

Voices are manifests in `voices/`, advertised by `GET /v1/voices`, and everything that
tunes an engine to one — sampling, the EOS levers, the token-budget formula, the cap
certificate per (voice, backend) — stays on the server. The wire carries a voice id, the
text, and a take number. Owen's ruling: the client knows what the operator ordered and
which server to send it to; the server knows how to run it.

**The take ladder is the retake.** `[[voice.takes]]` per voice: take 0 is the boson
default, take 1 the measured alternative, and a client asks for a NUMBER. Crucible resolves
the rung and sends narrator the numbers on each item; a take past the end of the ladder is a
SEED LANE at the voice's own sampling (2026-09-19) and is never clamped, and
`GET /v1/voices` carries `takes` so a client can ask how long the ladder is before it
submits. Owen's ruling, 2026-09-14: a retake must not reuse the settings that produced the
problem — so a client climbing the ladder reads `takes` to know where the DIFFERENT settings
run out, while a screening sweep asks for nothing but the lane.

**A zero-shot voice loads with its clip.** `load-voice` takes
`params.reference {data, transcript, name?}` — a base64 WAV and the book-exact text spoken in
it — required of a `kind = "zeroshot"` voice (`reference_required`), refused on any other
(`reference_not_allowed`), and checked before the job is queued
(`reference_malformed`). The weights are the server's and the clip is the client's; the row
says `needs_reference` so a picker knows which is which.

**The guard is the caller's to ask for.** `retake: true` on a render runs narrator's
guarded driver — the PaceTracker, the re-roll, the split ladder — against the `band` the
same request states (`{pace_chars_per_sec, max_chars_per_sec, min_chars_per_sec}`). Omit it
and every chunk is rendered once as sent, nothing judged, `guard` null on every row.
`retake: true` with no band is `retake_without_band`; the server never looks a band up,
because an inherited band is indistinguishable from a measured one at the point of use.
`width` caps what is in flight, under the voice's own `[voice.serving].max_num_seqs`.

A chunk over the voice's `max_chars` is **rendered**, not refused (2026-09-19). Chunking
stays the client's and the cap is still on the row, but the server stopped acting on a
number a screening checkpoint may not have. Crucible still never re-splits.

FLACs are encoded through **ffmpeg**, which this server already requires for `asr`.
`soundfile` would mean a compiled audio dependency in a process that deliberately imports
no engine at all.

#### The streaming door

The render door is a job. The **streaming** door is a live session, and its requirements are
different in kind rather than in degree: sub-sentence audio while a row is still generating,
rows retired out of order, and a cancel that aborts work in flight. It is what BookForge's
Listen path and the browser extension use.

```
POST   /v1/tts/stream            -> 201 {session_id, voice, fingerprint, sample_rate, backend}
GET    /v1/tts/stream/{id}/events   SSE: ready, audio, done, restart, error, closed
POST   /v1/tts/stream/{id}       -> 202  {"op": "say" | "cancel" | "cancel_all" | "close", ...}
DELETE /v1/tts/stream/{id}       -> 200
```

**It is not a WebSocket, and that was measured rather than preferred.** Node 20 has no global
`WebSocket` (it is behind a flag until 22) and Electron 33 bundles Node 20.18, with the SDK
running in the main process where the renderer's browser `WebSocket` is out of scope. The
three ways to have one all cost something: raising the floor does not help, because Electron's
Node is Electron's; `ws` breaks the SDK's zero-dependency rule; and hand-writing RFC 6455 is
two hundred lines of masking and close codes inside a client whose whole job is to be boring.

The cost of SSE is base64 PCM, 33% over the wire — nothing at 48 KB/s, and not even a
regression, since narrator already base64s its PCM over its own pipe. The gain is that
**`Last-Event-ID` already works**, so a Listen connection that drops in a tunnel reattaches
mid-sentence instead of losing the row. A dropped stream opens a 15-second grace window
rather than cancelling on the spot.

**`restart {id, from_seq, reason}` is the frame the contract did not anticipate.** narrator's
`cancel` aborts everything in flight, so a per-row cancel drops the rows not yet started,
aborts the batch, and resubmits the survivors — and a resubmitted row would otherwise have
its first seconds concatenated twice with nothing saying so. On `higgs-v3` this costs
nothing, because its measured batch width is 1 and the in-flight row *is* the batch; on an
engine with a width of N, up to N-1 other rows regenerate. `higgs-v3` is the only narrator
engine this build names (the ruling of 2026-09-14).

**One session at a time** (`stream_session_open`), and a render job and a session cannot both
hold the card (`engine_in_use`). That is not tidiness: narrator has one stdin, and two
conversations on it do not fail loudly — they read each other's replies.

### `asr`

Transcription (`docs/internals/asr-and-align.md`). One audio file in, one
`transcript.json` out, on the same exclusive lane as everything else.

```bash
crucible init --enable-asr          # or add [jobs] enable_asr = true to an existing config
crucible install asr                # build ~/.crucible/envs/asr from envs/asr/<backend>.txt
crucible models pull whisper-large-v3-turbo
```

```json
{"type": "asr",
 "model": "whisper-large-v3-turbo",
 "params": {"language": "en", "vad_filter": true, "word_timestamps": true},
 "inputs": {"audio.m4b": {"blob_id": "…"}}}
```

**There is no default model.** A job names one or it is refused: an ASR pass at the wrong
size is a transcript that looks fine, is worse, and says nothing about it. **Three are
shipped, and the caller picks** (Owen, 2026-09-24): `qwen3-asr-1.7b`,
`whisper-large-v3-turbo` and `whisper-tiny`, each ONE id on both backends — faster-whisper
(CTranslate2) on `cuda-linux` and mlx-whisper on `mlx-darwin` for the two whispers, vLLM and
mlx-audio for Qwen — as manifests in `asr/<id>.toml`, every block pinned to a commit sha.
Every other whisper size was removed that day, and the old backend-prefixed ids
(`faster-whisper-*`, `mlx-whisper-*`) are refused `unknown_model` with the replacement
named, never aliased. Turbo's cuda-linux conversion is the one not from Systran, which
publishes no turbo conversion: it is `dropbox-dash/faster-whisper-large-v3-turbo`, the repo
faster-whisper's own model table names, and its manifest says why that source is allowed.

All three params are required. `language` is a faster-whisper code or the literal `"auto"`,
which means "detect it" — a choice, not an absence. A fourth, `initial_prompt`, is
optional (`null` or absent means none): a string whisper is primed with — a title and the
proper nouns in it — applied to **every** 900-second window, because each window is its own
whisper call and whisper's own conditioning does not cross one. It is recorded in
`transcript.json`; a blank one is refused, and one longer than the 223 tokens whisper keeps
fails the job by name (`docs/internals/asr-and-align.md`, "Whisper runs").

Everything about *how* it runs is the server's and is nowhere on the wire: `float16` (there
is no CPU backend, and the app's one-shot CPU fallback deliberately does not come across —
a transcript that quietly ran at `int8` on a CPU is a different transcript), 900-second
windows each reaching 15 s past their own boundary, and a single decode to 16 kHz mono
through **ffmpeg**, which is required and refused by name if it is missing.

Both backends. faster-whisper is CTranslate2, which has no Metal backend, so a whisper id's
`mlx-darwin` block runs a second engine, mlx-whisper, on `mlx-community`'s own conversion
(`envs/asr/mlx-darwin.md`). One id is therefore two conversions, and a transcript's
provenance sidecar names the backend, engine, repo and revision that produced it
(2026-09-24).

#### Workers

`asr` is the first job type whose work is a **library** rather than a server, so it cannot
be talked to over HTTP the way vLLM and mlx-lm are. Crucible runs it instead:
`crucible/jobs/asr/worker.py` is a standalone script — stdlib plus faster-whisper, importing
nothing from `crucible` — spawned with the `asr` env's python, handed its parameters on
stdin, and answering newline-delimited JSON on fd 1 with everything else on stderr and into
`~/.crucible/logs/asr-<job id>.log`.

fd 1 carries results and nothing else, and a line on it that is not a message Crucible knows
is a refusal quoting the line. That rule is not tidiness: a library's logger writing to
stdout is what corrupted narrator's aligner stream on a 401-chunk book. Results are matched
to work **by position** and carry no index, for the same reason from the same incident.

`crucible/workers.py` is that plumbing, and `align` and `rvc` share it.

### `align`

Forced alignment with Qwen3-ForcedAligner-0.6B (`docs/internals/asr-and-align.md`, "Align"). Chunks of audio
and the text they speak go in; one timestamped item per the model's own token comes out.

```bash
crucible init --enable-align        # or add [jobs] enable_align = true
crucible install align              # build ~/.crucible/envs/align
crucible models pull qwen3-aligner  # 1.7 GB from HuggingFace at the manifest's sha
```

```json
{"type": "align",
 "model": "qwen3-aligner",
 "params": {"language": "en",
            "chunks": [{"index": 41, "text": "He had been walking for some time."}]},
 "inputs": {"41.flac": {"blob_id": "…"}}}
```

One input per chunk, named `<index>.<ext>`; a chunk with no audio or an input with no chunk
is refused, because a book aligned with 1,399 of its 1,400 chunks reads as a complete
answer. Out comes one `alignment.json`, plus a **`cue` event per chunk as it lands**, so a
killed run costs only the chunks it had not reached.

**This is the first model that stays resident across jobs.** A book is hundreds of chunks
and the checkpoint is 1.7 GB, so the worker is held open — `workers.WorkerSession`, in
`Residency` beside a model and a voice. One card holds one thing, whatever kind it is, so
loading an aligner unloads a voice and vice versa. The load happens inside the first `align`
job; `{"type": "unload-aligner"}` takes it off.

`denoise` is the second, on the same machinery and for the same reason (2026-09-15): a
book is ~44 blocks, so the separator stays on the card across them and
`{"type": "unload-denoiser"}` takes it off. **A queue session is what keeps either of them there
across a run** — this server clears the card the moment nothing holds it, and "one more
block is coming" is a fact only the client has.

**No retries and no second backend, ever.** A failed chunk is named in the artifact and the
run continues; nothing else is tried. A chunk over **300 seconds** is refused rather than
split, because splitting it would silently change the alignment.

What stays in the client, and it is most of the value: the item-to-word mapping, the check
that refuses a model which rewrote the text, every derived score, and the coverage report.
Crucible returns what the model said and asserts nothing about words.

`cuda-linux` only — not because the Mac cannot (this is torch, and torch has MPS) but
because **nobody has measured it**. `envs/align/mlx-darwin.md` says what would settle it.

### `rvc`

Voice conversion with ultimate-rvc (`docs/internals/jobs-runtime.md` 10.3). A directory of sentence
audio in, the same sentences in another voice out, one artifact per input under the same
name.

```bash
crucible init --enable-rvc          # or add [jobs] enable_rvc = true
crucible install rvc                # build ~/.crucible/envs/rvc
crucible rvc list                   # the seven published models and their standing here
crucible rvc pull deathstalker-rvc-v1
```

```json
{"type": "rvc",
 "model": "deathstalker-rvc-v1",
 "params": {"index_rate": 0.3, "protect_rate": 0.1, "n_semitones": -2,
            "f0_method": "rmvpe"},
 "inputs": {"41.flac": {"blob_id": "…"}, "42.flac": {"blob_id": "…"}}}
```

**Model identity is a manifest, not a folder name.** `rvc/<id>.toml` names the repo, the
revision, the archive inside it and its SHA-256, and declares `has_index` — which is what
BookForge infers from a missing `.index` file. RVC models get their own `crucible rvc`
command and their own subtree, because `sigma` is also a narrator voice id.

Three things worth knowing before you send params:

- **`protect_rate` reads backwards.** Lower protects more, 0.5 is protection OFF, and it
  does nothing at all at index rate 0. The bound is [0, 0.5] and the name is urvc's.
- **An absent `f0_method` or `hop_length` means the flag is omitted**, so urvc keeps its own
  tuned default. The one place in this server where absence is a value rather than a refusal.
- **Every input must produce an output.** A missing one fails the job and publishes nothing:
  a book with one sentence in the wrong voice looks exactly like a book without one.

- **Any length in, the same length out.** A 12-hour master can go in whole: the job cuts it
  at quiet points (`piece_s`, `overlap_s`, `crossfade_s` — optional, defaults 60 / 0.5 / 0.02)
  and stitches the conversion back to the input's exact duration and format. The rate is
  never below the model's (`max(input, urvc's)`, 48 kHz for the published models;
  `output_rate: "input"` keeps the input's), and the channel count is the input's, with the ONE
  converted voice in every channel — not a per-channel conversion (`output_channels: "mono"`
  for one). Input names need no extension; the format is read from the bytes.

Batching — a recycled urvc process per 96 pieces, or sooner when the audio it has converted or
the memory it holds reaches a budget taken from the host's RAM — is the server's and never
crosses the wire. It is a **memory** bound, not a throughput choice: each ten-minute file grows
the process ~1.5 GB for good (measured on the Mac and kylies-pc). Each input is published the
moment it finishes, so a cancelled or failed job keeps the inputs it had already converted.

One thing it needs before the first conversion: urvc's shared base assets — the contentvec
embedder and the rmvpe/fcpe predictors, the engine's rather than any model's.

```bash
crucible rvc pull-base              # ~0.6 GB, four files, each digest verified
```

They come from the repo urvc's **own** first-run downloader uses
(`JackismyShephard/ultimate-rvc`, read out of the installed fork), at a pinned revision
instead of `main`. Every digest is checked before any file is placed, because a
half-placed base tree is one urvc starts against and fails inside. A job without them is
still refused by name — the refusal names this command.

### `denoise`

Stem separation with audio-separator (`docs/internals/jobs-runtime.md` 10.4). One audio file in,
the model's primary stem out, and `done` names every stem it produced. Two separators
ship, and the id is the only thing that differs on the wire:

| id | checkpoint | keeps |
|---|---|---|
| `denoise-roformer` | Mel-Band Roformer Denoise (aufr33) | `dry` — the signal minus room hiss |
| `vocals-roformer` | Mel-Band Roformer Vocals (Kimberley Jensen) | `vocals` — the voice minus everything else |

`denoise-roformer` is what strips the faint room hiss a fine-tuned narration voice
reproduces — those voices are trained on a hiss bed, which is load-bearing for reliable
end-of-audio. `vocals-roformer` lifts speech off music, crowd or effects. The stem kept is
the manifest's `primary_stem`; nothing in the job names either one.

```bash
crucible init --enable-denoise      # or add [jobs] enable_denoise = true
crucible install rvc                # denoise SHARES the rvc env; this builds both
crucible denoise list               # the separators this build ships, and their standing
crucible denoise pull denoise-roformer   # ~0.9 GB, two files, both digests verified
crucible denoise pull vocals-roformer    # the same mirror, the same ~0.9 GB shape
```

```json
{"type": "denoise",
 "model": "denoise-roformer",
 "params": {},
 "inputs": {"block_00.wav": {"blob_id": "…"}}}
```

**No params at all**, and that is the contract: every separation knob is an engine default
and `use_autocast` is decided by the backend (it is CUDA-only). **The input must already
be at the model's native 44.1 kHz** — nothing is resampled here, because a stem returned
at a rate the caller did not send has offsets that no longer mean anything. Blocking stays
in the client, which is where chunking lives for every type.

The checkpoint and its YAML config live in `~/.crucible/denoise-models/`, under the two
names audio-separator resolves by — which are **not** the paths they come from, so the
manifest carries both halves. `crucible denoise pull` places them from a HuggingFace
mirror at a pinned revision, verifying both digests before it places either; the library's
own downloader is never allowed to run, because it pulls from a GitHub release. A job
without them is still refused by name, and the refusal names this command.

### `image`

Text to image with Qwen-Image 2.1 (`docs/IMAGE.md`, `docs/internals/image.md`): mflux on the
Mac, diffusers on a CUDA card, the same bf16 weights on both. One prompt in, `image.png` out,
and `done.image` carries every effective parameter (the seed included) so a picture can be
made again.

```bash
crucible init --enable-image        # or add [jobs] enable_image = true
crucible install image
crucible models pull qwen-image-2.1 # ~33 GB; a Mac that already has it in ~/.cache/huggingface links it
```

```json
{"type": "image",
 "model": "qwen-image-2.1",
 "params": {"prompt": "A kitchen table with one red apple, low angle, natural light. No text, no letters, no numbers, no logos.",
            "width": 1280, "height": 720, "seed": 1, "steps": 40}}
```

The model's three parts run one after another and only one is ever loaded, so the memory the
guard admits is the largest part's peak (measured on the Mac), not the 33 GB download. A
batch runs inside a queue session (docs/QUEUE.md) so the model is not reloaded for each picture.

### `audio`

Sound effects, music and songs (`docs/AUDIO.md`, `docs/internals/audio.md`): Stable Audio 3
Small SFX and Medium on a CUDA card and on the Mac (Metal), YuE2 3B (songs with vocals, from
lyrics and style tags) on CUDA only. One `audio.flac` out, plus `score.abc` for a song, and
`done.audio` carries every effective parameter.

```bash
crucible init --enable-audio
crucible install audio                        # one env per engine
crucible models pull stable-audio-3-small-sfx # gated: accept the licence on Hugging Face first
```

```json
{"type": "audio",
 "model": "stable-audio-3-small-sfx",
 "params": {"prompt": "TrackType: SFX. A heavy oak door creaks open slowly, close mic", "duration_s": 4}}
```

### `segment`

Masks for apps (`docs/SEGMENT.md`, `docs/internals/segment.md`): BiRefNet cuts the main subject
out of a picture by itself, SAM 2.1 Hiera Large selects the object under the caller's points or
inside a box, both on a CUDA card and on the Mac (Metal). One picture in; `mask.png` (8-bit, 255 =
selected) and `cutout.png` (the picture with the mask as alpha) out, at the input's size, and
`done.segment` carries every effective parameter.

```bash
crucible init --enable-segment
crucible install segment                # one env for both models
crucible models pull birefnet
crucible models pull sam2.1-hiera-large
```

```json
{"type": "segment",
 "model": "sam2.1-hiera-large",
 "params": {"points": [{"x": 412, "y": 300, "label": 1}]},
 "inputs": {"photo.jpg": {"inline_base64": "…"}}}
```

### `video`

Video clips with synchronized sound (`docs/VIDEO.md`, `docs/internals/video.md`): LTX-2.5
distilled, from a prompt or from a prompt and a start picture, up to 6 s at 1280x704 (from a
picture 3 s on the PC, 5 s on the Mac). On the PC the 22B model fits a 24 GB card one
component at a time: the Gemma 4 text encoder in torchao int8, the transformer as GGUF Q6_K.
On a Mac with 48 GB or more it runs through ltx-2-mlx on the MLX int8 pack, 8 steps at half
size then 3 at full size. One `video.mp4` (H.264 and AAC) out, and `done.video` carries every
effective parameter and each stage's memory peak.

```bash
crucible init --enable-video
crucible install video                        # diffusers on the PC, ltx-2-mlx on the Mac
crucible models pull ltx-2.5-distilled        # gated: accept the licence on Hugging Face first
```

```json
{"type": "video",
 "model": "ltx-2.5-distilled",
 "params": {"prompt": "A red fox trots through fresh snow at dawn, the camera tracking alongside; low golden light, snow crunching underfoot, a crow calling", "duration_s": 5}}
```

### `score`

A recorded song transcribed into a YuE2-native ABC score, for covers (`docs/SCORE.md`):
SheetSage2 on the MERT-v2-FullSong encoder, on a CUDA card (and, unverified, the Mac). One
recording in, at most 360 s; `score.abc` (YuE2's section labels, the Vocal voice singing),
`instrumental.abc` (the form YuE2's validator passed), `sheetsage2.abc` (SheetSage2's own),
`transcription.mid` and `score.json` out, and `done.score` carries the report. CC BY-NC 4.0.

```bash
crucible init --enable-score
crucible install score                  # SheetSage2's own env
crucible models pull sheetsage2         # SheetSage2 and its encoder, hash-verified
```

```json
{"type": "score",
 "model": "sheetsage2",
 "params": {"keep_harmony": false},
 "inputs": {"song.mp3": {"blob_id": "…"}}}
```

## The client

`sdk/ts/` is `@crucible/client`, the TypeScript client for this API: ESM and CommonJS
builds, `.d.ts` for both, and **no runtime dependencies** — Node 20+, bun and the
Electron main process all have `fetch`, `ReadableStream`, `FormData` and `Blob`.

```bash
npm install https://github.com/telltaleatheist/crucible/releases/download/v0.6.1/crucible-client-0.6.1.tgz
npm install https://github.com/telltaleatheist/crucible/releases/download/v0.6.1/crucible-bootstrap-0.6.1.tgz
```

```ts
const crucible = new CrucibleClient({ url: 'http://127.0.0.1:7100', token, clientName: 'bookforge' });
const jobId = await crucible.submit({ type: 'echo', params: {}, inputs: { 'note.txt': { inline: bytes } } });
for await (const event of crucible.events(jobId)) console.log(event.event, event.data);
```

See `sdk/ts/README.md` for the whole surface and the error types. There is no npm
registry publish: the tarball on the release is the distribution.

## Releases

```bash
./scripts/ship.sh patch              # bump, commit, push, cut
./scripts/ship.sh patch --dry-run    # everything up to creating anything
./scripts/ship.sh patch --deploy     # and install it on every machine afterwards
```

`ship.sh` is the one door, and the steps below are what it runs in order. Each is
also usable alone, which is what to reach for when one of them is what went wrong.

| | | |
|---|---|---|
| 1 | `scripts/bump.py patch` | writes the version to all seven places and regenerates the modules and the API reference |
| 2 | `scripts/release.sh` | builds the assets, cuts `v<ver>` as a prerelease |
| 3 | `scripts/deploy.sh --release <ver>` | installs it on every machine and proves each one took it |
| 4 | `scripts/promote_release.py` | validates the candidate and that every machine runs it, and on `--publish` makes it `latest` |

**There is no CI to wait for.** `scripts/tests.sh` is still how a branch is
tested, on the branch, before it is merged; a deploy runs none, because by then
what is being shipped is meant to be known-good
(`docs/internals/config-envs-weights.md`, "Code, not environments"). A code patch is about three
minutes end to end.

**A release carries CODE.** `v<ver>` carries the Python source archive
`crucible-<ver>.tar.gz`, the wheel `crucible-<ver>-py3-none-any.whl` and its
digest `crucible-<ver>-py3-none-any.whl.sha256`, both SDK packages
`crucible-client-<ver>.tgz` and `crucible-bootstrap-<ver>.tgz`, and the two
generated installers. Nothing else, ever: everything a Crucible also needs comes
from whoever publishes it, pinned by version and digest where it is used —
CPython from python-build-standalone, each job environment from PyPI and the
pinned indexes through its own recipe, the WSL image from Canonical,
`llama-server` from ggml-org, the weights from Hugging Face. Before 2026-09-18 a tag
uploaded about 190 MB of other people's bytes for a 1 MB change of ours, and
every environment archive was rebuilt whether or not its recipe had moved.

**An upgrade is a wheel.** `install.sh` and `install.ps1` fetch the pinned
interpreter ONCE — an install that finds its digest already stamped skips it —
and pip the release's wheel into it, so a patch is the wheel and whatever of
its dependencies actually moved.
A job environment is touched only when its own recipe moved, and then by
`pip install -r` into the venv that is already there.

Server, client and bootstrap version declarations and the bootstrap client peer pin
must agree (`python scripts/bump.py --check`), and every generated file must be
current (`./scripts/check-generated.sh`). A dirty tree, an unpushed HEAD, and an
existing tag are refused.

**Cutting and promoting are two jobs.** Every release is created
`--prerelease --latest=false` on purpose: it is a candidate until somebody has
installed it. `promote_release.py --publish` requires `--confirmed-install-smoke`,
which attests that a fresh install passed — metadata cannot prove that, so no
script here passes the flag on its own. It also refuses unless every machine
`deploy.sh` can ask already runs the tag; a machine that cannot be asked blocks it
too, unless named with `--allow-unreachable <machine>`. Between 0.6.1 and 0.6.6 the second job was
simply forgotten six times, and `releases/latest/download/install.sh` went on
serving the 0.6.0 script. Installers no longer bake a version (they ask GitHub for
the newest release at run time), and `deploy.sh` installs from the tag rather than
from `latest`, so a missed promotion no longer silently installs an old release —
but it still leaves `latest` pointing at the wrong one.
## Tests

```bash
pip install -e '.[test]'
pytest                       # in-process, FastAPI TestClient, temp CRUCIBLE_HOME
./scripts/tests.sh --changed # only the tests the diff since the last tag reaches
./scripts/keeper-live.sh     # a real server on a free port, driven with curl
./scripts/keeper-llm-live.sh # a real server, a real engine, a real model
```

`tests.sh --changed` maps each changed file to the test files that name it and
runs only those. A changed file that no test names is reported by name and runs
nothing; `--all` is the proof when that is a surprise (`--all -- <pytest args>`
passes arguments on, e.g. `--all -- --ignore=tests/test_x.py`). It widens to the
whole suite only when it cannot fetch the tags that say what "changed" means, or finds
no tag at all.
`--list` shows what it would run and why, without running it.

Both exit non-zero on any failure — trust the exit code, not the log. The pytest suite
never touches a real `~/.crucible`: every test gets a `CRUCIBLE_HOME` under pytest's
`tmp_path`, and backend detection is monkeypatched, so the suite is host-independent.
The live keeper is not: it runs `crucible init`/`serve`/`doctor` for real and asserts
that `/info` reports one of the two real backends.

`keeper-llm-live.sh` goes one further and loads a model. It needs the host ready — the
llm env installed and the model pulled — and **refuses by name** if either is missing
rather than skipping. It checks the card is idle first, loads `qwen3.5-9b` (override with
`CRUCIBLE_LLM_MODEL`), reads the `warming` stream, runs a non-streamed and a streamed
chat through the proxy, asserts the 409 for a wrong model name, unloads, and confirms the
accelerator returned to the figure it started at. The unit suite proves the same refusals
with monkeypatched probes and an in-process `Engine`, so a machine with no GPU still runs
every rule.

The SDK has its own two:

```bash
cd sdk/ts && npm ci && npm run test:unit   # the error map, in-process http fixture
./scripts/e2e.sh                           # Linux/macOS: real server, real client
./scripts/e2e-from-windows.sh              # Windows (Git Bash): server in WSL2, client native
```

The e2e needs `CRUCIBLE_URL` and `CRUCIBLE_TOKEN` and **fails by name** if either is
missing — it never skips. Both scripts set them up around a throwaway server on a free
port and stop it with SIGTERM.

The Python suite is maintained on Linux and macOS; on Windows `scripts/tests.sh` runs
pytest inside WSL2, and `scripts/e2e-from-windows.sh` keeps the client native so the
Windows -> WSL2 seam is what gets tested.
