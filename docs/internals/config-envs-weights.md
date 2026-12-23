# Config, environments, weights and the model catalog

Internals for `crucible/config.py`, `settings.py`, `upstreams.py`, `jobenv.py`,
`envpatches.py`, `envs/**`, `weights.py`, `manifests.py`, `models/*.toml`,
`catalog.py`, `tasks.py`, `modules.py`, `apiclient.py` and the package constants in
`crucible/__init__.py`. This covers what the code alone does not say: the
constraints, the measured numbers and the owner's rulings behind them.

## Package constants (`crucible/__init__.py`)

- `VERSION` is the build. `API_VERSION` is the HTTP contract, and it changes only on a
  breaking change. `API_HEADER`, `CLIENT_HEADER` and `USER_AGENT_HEADER` live in
  `crucible/protocol.py` rather than in the api package because the controller half
  (`peer.py`, running inside the Windows tray) has to send them and must not import
  FastAPI or uvicorn.
- `CLIENT_HEADER` exists because browsers cannot set `User-Agent`. It is a
  forbidden header, so a browser client would otherwise be recorded as a
  `Mozilla/5.0 ...` string.
- `KEEP_ALIVE_SECONDS = 75` is set by the one uvicorn door, `api.serving.server_for`,
  which both entry points use (`cli.cmd_serve`, `host/child_lifecycle.run_owned_server`).
  The server must hold an
  idle connection longer than the client pool does. uvicorn's default is 5 s and
  undici keeps idle sockets about 4 s. With those two defaults, align's first request
  after a render sometimes got `ECONNRESET` (measured 2026-09-18 to 09-20). 75 s is
  well above both and above the usual 60 s proxy idle timeout. It was chosen, not
  measured. The SDK also retries an idempotent request once on a reset that arrives
  before any response byte.

## Leaf modules

`config.py` sits under nearly everything, so it imports only modules that import
nothing heavier than `backend` and `errors`. Each fact below has one owner, and every
caller imports it from there (the older locations no longer answer; `tests/test_leaf_modules.py` holds them to it):

| leaf | owns | used to be imported from |
|---|---|---|
| `capabilityrecord` | `CapabilityRow`, `CapabilityRecord`, `desktop_reserve_words`, the `DESKTOP_BASIS_*` names | `config` |
| `classnames` | `CLASS_NAMES`, `ROUTABLE_CLASSES`, `SELECTABLE_CLASSES` | `capability` (gone; `capabilityclasses` refuses to import if its `CLASSES` disagree) |
| `narratorengines` | `HIGGS_V3`, `NARRATOR_ENGINE_SAMPLING`, `NARRATOR_ENGINES`, `DOCUMENT_READERS`, `ESTIMATE_BASES`, `EngineFootprint`, `declared_tts_footprints`, `VoicesDocumentView` | `config`, `voices`, `engines`, `narratorvoices`, `ttsplan` |
| `enginespec` | `dtype_of`, `declared_dtype`, `stated_dtype`, `run_dtype`, `dtype_on`, `bf16_fallback`, `card_needs`, `card_args`, `UNSTATED_ENGINE_CONCURRENCY` | `engines.vllm`, `decide` |
| `tomltable` | `check_table` and the `REVISION_PATTERN`, `MODEL_ID_PATTERN`, `HF_REPO_PATTERN`, `VOICE_ID_PATTERN`, `SHA256_PATTERN` rules | `manifests` |
| `upstreamrecord` | `UPSTREAM_NAMES`, `UPSTREAM_FIELD`, `UPSTREAM_DISPLAY`, `UpstreamRecord` and the `require_*` / `record_from_patch` validators | `upstreams` |

- A stated dtype has one rule (`enginespec.declared_dtype`): the block's `dtype`,
  else `--dtype` in its `engine_args`; `auto` or neither means none stated.
  `capability`, `precision` and the vLLM adapter all read it.
- Every manifest-table checker (`manifests`, `asrmodels`, `alignmodels`,
  `rvcmodels`, `denoisemodels`, `rvcbase`, `voices`, `voicerepo`, `config`) calls
  `tomltable.check_table` with its own error class.

## config.toml

### Location and writing

- The home is `$CRUCIBLE_HOME` when set, otherwise `~/.crucible`, and on Windows
  `%LOCALAPPDATA%\Crucible`. A dot-directory in the Windows profile may be roamed or
  backed up, and this directory holds tens of GB of weights. A Windows session
  without `LOCALAPPDATA` is refused rather than falling back to another location.
- `write_config` creates the home at 0700 and the file at 0600. It serialises the
  whole document with `tomli_w` into a temp file, fsyncs it and replaces the
  original, so a failed write cannot truncate the token or provider keys. It writes
  no comment lines. The token line is `token = "<...>"`, and the ladder reads it
  with `^\s*token\s*=\s*"([^"]+)"`.
- **Every rewriter must pass the loaded values.** `write_config` rebuilds the whole
  document from its arguments. A caller that leaves out `routes`, `upstreams`,
  `local_models`, `tts_engines` or `retention_days` silently erases them. If
  `[tts.*]` is lost, every repo-manifest voice fails with `engine_footprint_unset`.
  `install_on_submit=None` and `enable_image=None` keep whatever the file on disk says
  (`_kept_jobs_flag`), so an older rewriter cannot turn an operator's `false` back to
  true, nor a rewriter written before `image` existed turn the image type off. A config
  with no `enable_image` key (every config before 2026-09-28) reads it as false.
  `enable_audio`, `enable_segment` and `enable_video` (all 2026-09-29) and `enable_score`
  (2026-10-11) follow the same rule.
- **`rewrite_config(config, flags=, audio_low_vram=AudioLowVram, ...)`** writes a loaded
  config back with only the named settings changed: every keyword left None (`name`,
  `host`, `port`, `token`, `open_pairing`, the advertise lists, `cors_origins`,
  `install_on_submit`, `retention_days`, `tts_engines`) is written as it was read, and the
  capability record, routes, upstreams, local models and every unowned table are passed
  through. `unowned={"queue": {...}, "hf": {...}, "video_desktop": {...}}` sets keys in a
  table this writer does not own (None removes one, an emptied table is dropped) and keeps
  the rest of that table; naming an owned table there is refused. It is the door for
  `crucible jobs enable|disable`, `crucible audio low-vram` and every Settings route,
  which exist because the only other way to turn a type on after install was a hand edit
  in a distro the operator may not know exists, or `init --force`, which mints a new
  token (2026-10-08, a laptop install).
- `load_config` checks `[server] name` (one line), `host` (an IP address or host name,
  no scheme or port) and `port` (1-65535) with `check_server_name`, `check_bind_host` and
  `check_port`, the same checks the Settings door refuses with.
- `carried_tables` (used only by `crucible init --config-from`) copies whole tables
  unchanged, so keys this build does not know are preserved. A table that is both
  typed and carried is refused.
- The pairing file is written only by `crucible/pairing.py`.

### Defaults and rulings

Each default is set once as a module constant. An absent key means the ruled
default. Values of the wrong type are refused, not coerced; for example,
`open_pairing = "false"` is a truthy string.

| key | default | ruling |
|---|---|---|
| `[auth] open_pairing` | true | Owen 2026-09-17: *"ollama allows anybody to connect if they can reach it. make that the case with crucible servers as well"* |
| `[jobs] retention_days` | 7 | Owen 2026-09-18. This is a backstop: a job is reaped as soon as its artifacts are fetched. 0 and negative values are refused, because retention cannot be turned off. |
| `[jobs] install_on_submit` | true | Owen 2026-09-26: *"yes, we need to install a missing environment when a job is submitted"*. `POST /v1/jobs` reads it on every request. |
| `[audio] low_vram` | absent (off, Crucible decides) | Owen 2026-10-08: *"a configuration for systems with low ram, not for high ram systems like this pc. only for victoria's laptop"*. Holds only the half of YuE2 a stage uses on the card (docs/AUDIO.md); a model without a `low_vram_memory_bytes_estimate` ignores it. Read at each load (the server follows the file). Who decided it is the second key: `low_vram` alone is a person's and nothing else changes it; `low_vram = true` with `low_vram_auto = true` is Crucible's, written by `capabilitystore.write_capability` with the record on a card that needs it (crucible/lowvram.py), and decided again with every record; neither key is Crucible's off. `low_vram_auto` without `low_vram` is refused by name. `write_config` does not own `[audio]`, so a rewrite keeps it; `write_config(audio_low_vram=AudioLowVram)` sets the two keys and keeps the rest of the table. An older Crucible reads `low_vram` and ignores `low_vram_auto`, so a rollback keeps the value. |
| `[hf] token` | absent | Read for gated pulls (`weights.hf_token_at`); `$HF_TOKEN` in the server's environment wins over it. Set from Settings write-only (`hf_token`), shown only as `hf.token_hint`. `write_config` does not own `[hf]`; Settings sets `token` and keeps any other key in the table. |
| `[queue] max_session_hold_s` | absent (no limit) | Owen 2026-10-01: some runs take a day, so a queue session stays open as long as its client keeps using it. Set it to end any session open longer than this many seconds (reason `max_hold`); 0 is no limit, a negative value is refused. Read live. `write_config` does not own `[queue]`, so a rewrite keeps it. |

Always-written keys (`install_on_submit`, `retention_days`,
`desktop_allowance_basis`) are written so an operator can find them in the file.
Tables that are optional (`routes`, `local_models`, `tts`, `upstreams`) are written
only when they are non-empty.

### Desktop reserve (`[accelerator]`)

- On `cuda-linux` the reserve is VRAM the desktop holds that belongs to no job. The
  WSL2 driver shim does not list desktop apps as compute apps. `crucible init`
  measures it on NVIDIA (`ladder.measure_desktop_reserve`). The measurement is capped
  at `DEFAULT_DESKTOP_ALLOWANCE_BYTES` (3 GiB). When nothing can be measured, a card
  keeps `CARD_DESKTOP_ALLOWANCE_FRACTION` (an eighth) of itself, between 1 GiB and
  3 GiB (Owen 2026-10-09, docs/VERB-SIZING.md 1b: *"we shouldnt plan to hit the 8 gb
  wall, but we can get pretty close in most cases"*). An eighth agrees with both cards
  measured: the 24 GiB 3090 Ti at 3 GiB and Victoria's 8 GiB laptop at 1 GiB. The
  flat 3 GiB it replaced left an 8 GiB card 5 GiB and held back half of kylies-pc's
  6 GB card. A CPU build (system memory) keeps the flat 3 GiB. The default applies
  when a config is written; an existing `declared` reserve keeps its number until
  `crucible capability --measure-desktop` or a fresh init.
- On `mlx-darwin` the reserve is `MLX_DESKTOP_ALLOWANCE_FRACTION` (25%) of unified
  memory. That is the complement of Metal's `recommendedMaxWorkingSetSize`, which is
  about 75%. A flat 3 GiB would let the 64 GB Studio select the bf16 27B and leave
  macOS 8.5 GB. At 25% it selects the 4-bit, which is what Owen runs.
- `desktop_allowance_basis` is one of `measured`, `declared` or `stated`. A
  **stated** reserve is never changed automatically (Owen 2026-09-26: owens-pc keeps
  3 GiB on purpose because it streams). Only `crucible capability --measure-desktop`
  replaces it, and it prints the old and new values. `desktop_reserve_words` is the
  one sentence every surface uses to report the reserve.

### Tables and records

- `[capability]` is a record of the last decision, not the authority; `[jobs]
  enable_*` is the authority. An absent table means nothing has decided yet. It must
  never become an empty record, because that would read as "probed and nothing
  fit". `backend_kind` and `total_bytes` are the inputs the decision was made on,
  which is how `crucible doctor` notices a swapped GPU. TOML has no null, so
  `selected = ""` and `shortfall_bytes = 0` are used instead. `desktop_allowance_bytes`
  is stored twice, in `[accelerator]` (the authority) and in the record (the input it
  was decided on); `load_config` refuses a record whose `backend_kind` or
  `desktop_allowance_bytes` disagrees with the authority (`_record_agrees`), naming
  both values and `crucible capability --write`, which is the command that rewrites
  the record. `load_config(..., tolerate_stale_record=True)` is for that command and
  for `doctor`, which report the disagreement instead.
- `tts_engine_footprints` raises the `ConfigError` for a missing or unreadable file
  rather than answering `{}`; `voicerepo.voice_for_pin` turns it into one
  `config_unreadable` refusal for that pin, and `footprint_unset` names the command
  that writes a `[tts.<engine>]` table (`crucible init --force` for the engines
  `declared_tts_footprints` knows).
- `[routes]`: no entry means the class runs locally. `"local"` is never written.
  Upstreams are validated first, then routes, in the same order a `PUT
  /v1/settings` applies them.
- `[upstreams.*]`: the table's presence is what "configured" means. An entry
  without its one field (`key` or `url`) fails to load.
- `[local_models]`: no entry means "automatic". Whether the chosen model fits is
  decided by `capability`, not stored here.
- `[tts.<engine>]` holds the serving footprint for one narrator engine on this
  machine. It used to be repeated in all seven voice manifests with the same values,
  which showed it describes the machine and engine rather than a voice.
  `declared_tts_footprints` holds the values `crucible init` writes (the owner may
  instead leave the table unset until measured). Sources:
  - cuda-linux `19_000_000_000`: the SGLang `--mem-fraction-static 0.60`
    reservation on the 3090 Ti (BookForge, 2026-09-05). Basis `declared`.
  - mlx-darwin `12_133_000_000`: an 11.3 GiB peak at a 900-character chunk
    (mlx-audio 0.4.8, 2026-09-05). Basis `declared`.
  - `max_num_seqs = 16`: vllm-omni's stage-0 default. On owens-pc, 16 in flight
    measured 11,387-11,584 chars/min, and 32 stalled.
  - `llama-windows` serves no narrator engine and writes no `[tts]` table.

  A declared number must carry a note and a measured number must not.
  `mem_fraction` and `context_length` are machine facts here because
  `[voice.serving]` is refused in a repo manifest.

  `serving_env` (with `serving_env_note`, cuda-linux) picks which env the engine is
  served from. Unset is the engine's own, `tts-<engine>` from `<engine>-cuda-linux`.
  A name from `narratorengines.SERVING_ENVS[engine]` is `tts-<engine>-<name>` from
  `<name>-cuda-linux`: for higgs-v3, `sgl020` is sglang-omni 0.2.0 (CRU-53), the
  engine the Fish models run on, under the v3 stall guard. `jobenv.tts_env` reads it,
  so a render, the doctor and install-on-submit all follow it; a voice on the card
  keeps its server until it loads again. `crucible install tts --narrator-engine
  higgs-v3-sgl020` builds that env whatever the setting says, and env sync, repair
  and the doctor keep both envs current, so the one not chosen is the rollback.
- `[server] advertise`, `tailscale_advertise` and `lan_advertise` are authorities
  (`host[:port]`), not URLs, and a scheme is refused. These are addresses that
  forward to this server from outside it; for example, `tailscale serve` on Windows
  forwards into WSL. They are added to the derived addresses, never used instead of
  them. Each has its own owner, so disabling the LAN door does not drop a tailnet
  address.
- `own_engine_backend`: a config with no `[server]` section runs no engine, and a home
  with no `config.toml` runs none either. On Owen's PC the Windows half is an
  orchestrator-only config; a Windows home whose engine has only ever been the WSL guest
  has no config at all.

### One Config per process

`Config.adopt` replaces the whole document in place, because every route,
`Residency`, `JobStore` and plugin closes over the same object. Rebinding them
would leave two sources of truth. `adopt` is the only place that writes to the
frozen dataclass. It loops over `__dataclass_fields__`, so a new field is adopted
automatically. A config from a different path or home is refused, because that is a
different server. `follow_file()` re-reads when the file's `(mtime_ns, size)` stamp
changes, so a write from another process (`crucible install`, `crucible capability
--write`) reaches a running server. The stamp is taken before the read. A file that
does not parse leaves the last good document in place.

## Every key from the operator page

Owen 2026-10-09: *"we should be able to change everything in the config file from the
crucible ui. for things that require it to restart to take effect, it should ask the
user if they want it to restart."* Every key is in one of four places:

| how it applies | keys | door |
|---|---|---|
| live, on the next request | `[server] name`, `advertise`, `tailscale_advertise`, `lan_advertise`, `cors_origins`; `[auth] open_pairing`; `[jobs] install_on_submit`, `retention_days`; `[queue] max_session_hold_s`; `[hf] token`; `[video_desktop] *` (mlx-darwin); plus routes, upstreams, local models, the desktop allowance, `[audio] low_vram`, `[llm.concurrency]` | `PUT /v1/settings` (and the low-vram and concurrency routes) |
| live, with the same refusals as the CLI | `[jobs] enable_<type>` | `PUT /v1/settings/jobs/{job_type}` = `crucible jobs enable|disable` (`crucible/jobflags.py`) |
| when a voice loads | `[tts.<engine>]` | `PUT /v1/settings/tts/{engine}` (`crucible/ttslevers.py`); the document's `tts_engines[].resident` names the voice on the card and the numbers it started with, and the page offers its reload (`unload-voice`) |
| when the server restarts | `[server] host`, `port` | `PUT /v1/settings`, then `POST /v1/server/restart`; until then `restart_pending` lists them and `bound` says the address in use |
| shown, set by an act | `[auth] token` (`POST /v1/settings/token/rotate`), `[capability]` (`POST /v1/capability/record` = `crucible capability --write`; re-records are a person's act, never automatic), `[backend] kind` (the install), `[video_trial]` (shown read-only; a measurement knob) | |

Not shown: `[orchestrator]` lives in the Windows host's config, not this server's.

- **`[auth] open_pairing` is read live.** `PairingRequests` asks the live config at every
  request instead of holding the value it started with, so a change in Settings or in the
  file applies to the next app that asks.
- **A new token or name rewrites the pairing file at once** (`pairing.sync_pairing_file`):
  the Windows host reads a guest's token from it and apps on this computer connect with it.
  Rotating the token answers the new one once; every paired app has to pair again.
- **A port change is refused on a PC** (`port_fixed_by_windows_host`): the Windows host
  reaches its engine, WSL guest or its own child, on `ENGINE_PORT` (7100) and has no
  setting to follow another.
- **`[video_desktop]` refuses out of range by name** (`video_desktop_out_of_range`,
  `video_desktop_unknown_key`; ranges in `crucible/videodesktop.py`, which the engine's
  reader shares). The engine still skips a hand-edited value out of range; the document's
  row for it says so (`problem`).
- **The restart** (`crucible/selfrestart.py`). A server a Windows host started is
  restarted by that host (the `engine-restart` task). A server systemd or launchd runs
  takes the update hold (reason "to take up a settings change"), refuses
  `server_working` if anything is working, stops cleanly and exits
  `service.SELF_RESTART_EXIT` (75), and the definition `crucible service install` wrote
  starts it again (`Restart=always`; KeepAlive `SuccessfulExit = false`). Both are
  checked, not assumed: the service's MainPID must be this process
  (`restart_not_supervised` otherwise: a `crucible serve` by hand would not come back),
  and the definition must restart on exit and carry the config's host and port. The
  address is written into the definition, which the server cannot rewrite from inside
  it (a system unit needs root, and launchd re-reads a plist only on bootstrap), so a
  changed address is refused `restart_needs_service_install` with `details.command`
  (`crucible service install`, or `crucible guest service install` for a WSL guest),
  which writes it and restarts the server onto it.

## The settings door (`settings.py`)

Owen 2026-09-14: apps configure Crucible through the engine, and an app's settings
page is a window onto the server's settings, not a copy of them.

- **A refusal applies nothing.** The whole patch is resolved in memory, validated,
  and only then written. Resolution order: upstreams, then routes, then the
  allowance, then local-model choices. Removing an upstream is checked against the
  final routes, so one PUT can re-route and remove together.
- `resolve` is a loop over `SECTION_RESOLVERS`, (patch key, resolver) pairs in that
  order, then `tailscale_advertise` and `lan_advertise`. Each `_resolve_<section>`
  refuses and records only its own section; `_validate` checks the whole result. A new
  settings section is one resolver and one row in that tuple.
- **Keys are write-only.** A key is returned only as `key_hint`: `…` (U+2026) plus
  the last four characters. Foundry renders the hint verbatim. Keys never appear in
  a response, log line or activity row.
- **Routes, never fallbacks** (Owen, 2026-09-14). Work goes to an upstream only because
  a route the operator (or an app on the operator's behalf) set says so, visible on the
  page and in `/v1/capability` before any request. Nothing is sent to an upstream because
  something local failed.
- A route to an unconfigured upstream is never stored, and a hand-edited `[routes]` table
  that names one is refused when the config loads (`route_bad_model`,
  `route_upstream_unconfigured`), so a server never starts with a route it cannot serve.
- The document carries `upstream_labels` (`upstreamrecord.UPSTREAM_DISPLAY`), the display
  name of each upstream, so the operator page has no copy of that table.
- Setting a local model to null restores the automatic choice. A model that is not
  installed is **not** refused (Owen 2026-09-16). A model that does not fit is
  refused, with the arithmetic in the message.
- A local-model choice is refused while there is no `[capability]` record, because
  nothing has probed the card.
- Capability is recomputed on every write, using the card numbers from the record
  (not a new probe) and the live vendor and card facts.
- `apply` writes the file, then adopts it into the running Config. History
  (`HISTORY_LIMIT`) is in memory only and records field paths, never values of keys.

## Upstreams (`upstreams.py`)

- There are exactly three: `anthropic`, `openai` and `ollama`. Hosted base URLs are
  fixed, with no per-upstream `base_url`, so a typo cannot send a key to another
  host.
- A hosted (`anthropic`, `openai`) chat is **never resent once it may have reached
  the upstream**, because it may already have been billed: `api/proxy.py`
  `sent_before_any_byte` sends again only on `ConnectError` / `ConnectTimeout` (no
  connection, so no byte sent), and a connection lost after that is `502
  upstream_unreachable` saying it was not resent. Ollama's chats are not billed and keep
  `sent_across_the_wire`. A 429 is passed back with `Retry-After`. The model list is
  never invented or cached. An upstream rejection is `502`, never `401`, because `401`
  means the Crucible token was wrong.
- Anthropic: the OpenAI body is translated member by member and anything without a
  faithful form, or that the named model does not take (`ANTHROPIC_MODEL_RULES`, one row
  per model-id prefix), is refused by name — `upstream_field_unsupported`,
  `upstream_param_unsupported`. `response_format` `json_schema` is the Messages API's
  `output_config.format` (never a forced tool: Opus 5.5 and Fable 5.1 refuse forced
  `tool_choice`); `reasoning_effort` is `output_config.effort`. `max_tokens` defaults to
  4096, reported as `upstream default 4096`. Leading system messages become the
  top-level `system`. `thinking` is dropped for Anthropic and OpenAI and reported as
  `dropped`. The full table is docs/API-CLI.md, "The anthropic upstream".
- **Ollama uses its native `/api/chat`.** The OpenAI-compatible endpoint has no
  `num_ctx`, so long prompts were silently cut from the front. Every Ollama chat
  sends `options.num_ctx`. The value comes from the request's `context_tokens`,
  else the tag's own `PARAMETER num_ctx` (it wins over the trained maximum: Owen's
  `qwen3.8:27b-24g` is 98304 because 262144 does not fit 24 GB), else
  `model_info.<arch>.context_length`. It is never a made-up default.
  `X-Crucible-Context` reports the value and its source.
- `OllamaContexts` caches by (address, tag) and is valid only while `/api/tags`
  reports the same digest. Rebuilding a tag with `ollama create` changes the digest.
- The context lookup (`/api/show`, `/api/tags`) retries: 3 attempts, 10 s timeout,
  0.5 s and 2 s waits. A 4xx is not retried.
- Only the fields in `_OLLAMA_READS` are accepted; any other field is refused
  (`upstream_field_unsupported`).
- An Anthropic stream without `message_stop`, and an Ollama stream without
  `done: true`, get an error frame and **no** `[DONE]`, because that last event is the
  only evidence the answer is complete. Both send a usage chunk before `[DONE]` when
  asked (`stream_options.include_usage`).

## Code, not environments

Owen, 2026-09-18: *"the unit of deployment is the code."* A deploy ships Crucible's code and
nothing that is published elsewhere; an environment is downloaded once, at install, from its
publisher, and is never rebuilt, re-hosted or re-downloaded because code changed.

- **A release carries only our code**: the wheel and sdist, the two SDK tarballs and the two
  generated installers (`scripts.md`, "What a release carries"). No environment pack, no
  rootfs, no re-hosted wheel.
- **Everything else comes from its publisher, pinned by version and digest**: CPython from
  python-build-standalone (`interpreter.py`), Crucible's own dependencies from PyPI
  (`pyproject.toml`), a job env from PyPI and the indexes its recipe names
  (`envs/<type>/<recipe>.txt`, exact pins), the WSL
  image from Canonical with Canonical's `SHA256SUMS`, `llama-server` from ggml-org's release,
  weights from Hugging Face.
- **An upgrade** is `pip install` of the new wheel into the interpreter already there, then a
  restart. A job env is touched only when its recipe's hash changed, and then by
  `pip install -r` into the existing venv, never delete-and-rebuild (the plan below). A moved
  commit on a `name @ git+url` line alone reinstalls that one line.
- **Repair is install.** `crucible doctor` names a missing or drifted env and `crucible
  install <job>` repairs it from its recipe: one path for a first install and a repair.
- **A normal deploy runs no tests** (`scripts.md`, "Tests"). The tests that matter ran on the
  branch before the merge; nothing that touches a GPU is on a release or deploy path.

### Archive sizes (`# archive-bytes:`)

Every recipe's first line is `# archive-bytes: <int> <citation>`, which the disk guard reads
before a fresh build (`jobenv.refuse_without_room`). The figures are the sizes of the
third-party wheels one install downloads, measured on 2026-09-18 when those wheels were last
re-hosted as packs. They are archive sizes, so they are floors for the unpacked env.

| env | archive bytes |
|---|---|
| `tts` (cuda-linux) | 5.3 GB |
| `llm` (cuda-linux) | 3.3 GB |
| `rvc` (cuda-linux) | 3.3 GB |
| `align` (cuda-linux) | 2.9 GB |
| `asr` (cuda-linux) | 1.3 GB |
| every mlx-darwin env | 0.9 GB, the combined mlx total, which can only overstate |

A recipe measured on its own replaces its row here and its header line together.

## Job environments (`jobenv.py`)

- There is one venv per job type (`~/.crucible/envs/<key>/`), built from a recipe
  under `envs/<job type>/`. The server never imports torch, vLLM, mlx or narrator.
  Worker types (`align`, `asr`, `rvc`) run their library as `<env python>
  worker.py`. `denoise` has no env of its own and runs in `rvc`'s, because
  audio-separator wants the same torch and a second env would be another 3 GB.
- On cuda-linux, `tts` has one env **per narrator engine** (`tts-higgs-v3`),
  because engines pin conflicting serving stacks and torches. On mlx-darwin every
  engine shares `tts`.
- **What a tts env is for, and what proves it.** The Higgs worker is Crucible's
  own (`crucible/jobs/tts/higgs/`, voices.md "The narrator engine") and ships in
  the wheel, so a tts env is the runtime it runs on: its headline package
  (`TTS_HEADLINE_PACKAGE`) is `sglang-omni` on cuda-linux and `mlx-audio` on
  mlx-darwin, and its smoke import (`HIGGS_WORKER_SMOKE_IMPORT`) is what the
  worker imports beyond its own package: `numpy, num2words, regex, soundfile`.
  Both used to be `narrator`. Neither recipe pins narrator any more (REORG C3):
  `num2words` and its `docopt` are pinned outright, and the mlx-darwin recipe is a
  freeze of the working Mac env without narrator and `snac`. `torch` stays on the
  Mac: mlx-audio reads Higgs's codec tensors with safetensors' mlx framework,
  which refuses bfloat16, and falls back to torch, so a bf16 voice does not load
  without it. No import shows that; a load does.
- **Serving stack: SGLang-Omni.** Owen 2026-09-15: *"we dont use vllm-omni. we use
  sglang. vllm-omni doesnt work for higgs."* vllm-omni's batched talker corrupts the
  newest batch row. Measured on the same 50 chunks: vllm-omni had 13/50 damaged at
  10,752 chars/min; SGLang had 5/50 at 26,666. `CUDA_LINUX_SERVING_STACK` names the
  stack the recipe installs. On mlx-darwin the worker renders in-process and reads no
  `HIGGS_STACK`. The `HIGGS_SGL_*` knobs are left unset because
  `serve_higgs_sgl.sh` already defaults them to the catalog's values: mem 0.60,
  7500 new tokens, CUDA-graph max batch = `HIGGS_MAX_NUM_SEQS`.
- **Interpreter.** `RECIPE_PYTHON` pins `higgs-v3-cuda-linux` to 3.12, because
  sglang-omni 0.1.4 pulls torch 2.13.0+cu130 and flashinfer for 3.12. Any other
  version is either the server's own interpreter or a pinned
  python-build-standalone, downloaded and digest-checked into
  `<home>/interpreters/`. Crucible never searches `PATH` for a Python.
- **Stamp.** `crucible-env.json` is written only by `_write_stamp`, only after pip
  returned 0 and the patches were applied. It records two halves: the environment
  hash (all lines except direct references) and the commit of each `name @ url`
  line, plus the recipe text.
- **Status.** `env_status` builds `EnvStatus` in one place. `_env_findings` walks venv,
  stamp, stamp readable, backend, then `_contents_findings` compares pins
  (`_pin_drift`) and direct references (`_reference_drift`); the first finding that is
  not installed is the reason. `install_env` is `_build_venv` (fresh build),
  `_install_recipe` or `_reinstall_references` (the plan), the patches, then the stamp.
- **Hashing.** The only normalisation is CRLF to LF. It is not the git blob hash,
  because recipes ship inside the wheel, where there is no git. A worktree with
  `core.autocrlf=true` once hashed differently from main. The environment hash
  ignores comment lines.
- **Plan** (`plan_install`, shared with `crucible doctor`):
  - A moved direct reference only: reinstall those lines with `--no-deps
    --force-reinstall`.
  - A moved pin: `pip install -r` into the existing venv.
  - A changed option line (`--index-url` and similar) or a removed requirement:
    rebuild. pip does not re-fetch a pin that is already satisfied, and it never
    removes packages. See `unverifiable_recipe_changes`.
  - A comment-only edit: nothing.
- **Disk guard.** `refuse_without_room` runs only for a fresh build, before pip
  touches the network. It reads the recipe's `# archive-bytes: <int> <citation>`
  line. That comment line is data and must stay. The value is an archive size
  ("Archive sizes" above, measured 2026-09-18), so it is a floor. Every mlx recipe
  carries the combined mlx total (0.9 GB), which can only overstate. Replace it
  when one mlx env is measured on its own.
- `recipe_index_urls` reads every index from the recipes, plus pip's default and
  `HF_ENDPOINT`, for the network probe (`docs/history/PHASE19-AUTOMATIC-WSL.md` 2.12).
- **Compiler.** The standalone CPython records `CC = clang`, and WSL Ubuntu has no
  clang. When the recorded compiler is missing, `build_environment` sets gcc, else
  cc, else clang, with the matching C++ compiler. This was measured on `diffq`
  (2026-09-26).
- **Triton's compiler (`CC`).** At run time, not at build time: Triton JIT-compiles a C
  launcher the first time a kernel runs, and Triton reads `$CC` first. Every env on
  cuda-linux except `asr` holds Triton. `hosttools.compiler_environment(env_dir)` is the
  one owner of `CC`: `SubprocessEngine.start` (vLLM, narrator and the stack it starts)
  and `workers._spawn` (every job worker) merge it over what they inherit, and their
  children inherit it in turn. It is `<home>/tools/bin/cc`, the wrapper around
  Crucible's pinned Zig (`zig cc -target x86_64-linux-gnu.2.28`, zig's own glibc and
  crt, so no system toolchain), placed by `crucible install` (see
  [cli.md](cli.md), `_ensure_tools`). Ours wins over a `CC` the server inherited: this
  is an appliance. An env with Triton on a host whose compiler is not placed is refused
  before launch, `c_compiler_missing`, naming that env's `crucible install` command;
  `crucible doctor` reports the same. Nothing is set on mlx-darwin or Windows (no pin),
  nor for an env without Triton. The env build's own `CC` (above) is separate and
  unchanged.
- `PipFailure` extracts one line naming the failing package and reason. The cause
  used to scroll out of the tail, 40 lines up.
- A direct reference must pin a 40-character commit. `pip list` reports declared
  versions only (for example, `ultimate-rvc` is 0.5.11 in both the fork and PyPI),
  so commits are checked against PEP 610 `direct_url.json`.

## Recipes (`envs/*/*.txt`)

Every recipe is a `pip freeze` of a real, working env, recorded exactly so an
install does not drift to a different torch. `crucible doctor` reports NOT READY if
any line is missing or at a different version. Regenerate after a deliberate bump
with `<env>/bin/python -m pip freeze`. Nothing is pruned: packages such as gradio,
flask and twine are declared dependencies, and trimming them needs its own measured
install.

- **llm cuda-linux**: `vllm==0.29.0` chosen. Resolved on owens-pc 2026-09-12:
  196 s, 8.0 GB env.
- **llm mlx-darwin**: `mlx-lm==0.31.3` chosen. Resolved on the Studio 2026-09-12,
  14 s. It includes `mlx-vlm==0.7.1` (the pages engine, run in-process by
  `engines/mlx_vlm_serve.py`), resolved with every older pin held as a constraint.
  0.6.10 fails on `mlx==0.32.2` (`mx.repeat` with an array count), and 0.7.1 fixes
  that. It also pulls `mlx-audio==0.5.5`, which is unused here; the tts env pins
  its own.
- **asr cuda-linux** (faster-whisper): numpy is 2.4.6, because 2.5.x requires
  Python 3.12 or later. The cuBLAS 12 and cuDNN 9 wheels are pinned so the env is
  self-contained; a system cuDNN of the wrong major version aborts inside
  CTranslate2. **Never add torch**: torch and CTranslate2 in one process corrupt
  CUDA state.
- **asr mlx-darwin**: `mlx-whisper==0.4.3`. `torch` is present only because
  mlx-whisper declares it. `mlx-metal` is the GPU half; without it the env silently
  runs on the CPU.
- **align** (Qwen3-ForcedAligner, `qwen-asr==0.0.6`, `torch==2.14.0`): never add
  faster-whisper or ctranslate2. The Mac recipe is the cuda set without the 19
  `nvidia-*`/`cuda-*` wheels and `triton`. The torch wheel for macOS arm64 already
  includes Metal support.
- **rvc**: `ultimate-rvc` is pinned to a commit of Owen's fork, because only the fork
  has `generate convert-dir`, which loads the model once per batch. torchaudio must
  be a CUDA build, because a CPU build silently moves resampling off the card.
  `diffq==0.2.4` comes from Crucible's `wheels` GitHub release (`--find-links`),
  because a stock WSL guest has no compiler. `onnxruntime-gpu==1.26.0`, not 1.27.0:
  1.27.0 links CUDA 13 (`libcudart.so.13`), while this env is CUDA 12.8.
  static_ffmpeg is gone on cuda-linux, where Crucible's own ffmpeg comes first on
  `PATH`, and kept on the Mac until a darwin build is pinned. The base assets
  (contentvec, rmvpe) are not in the recipe; they are the `rvc-base` subject. On the
  Mac, BookForge's MPS memory patch for urvc is not applied. The 96-file process
  recycle bounds memory. `use_autocast` is CUDA-only.
- **image** (mflux 0.20.0 on the Mac, diffusers at a pinned commit on CUDA): see
  [image.md](image.md), "Recipes". The cuda-linux recipe is a resolution, not yet a freeze.
- **audio** (one env per engine: `stable-audio-3-<backend>.txt`, `yue2-cuda-linux.txt`): see
  [audio.md](audio.md), "Envs". Resolutions, not yet freezes of a working env. The cuda
  Stable Audio recipe installs the flash-attn wheel from its GitHub release by URL, pinned by a
  `#sha256=` fragment: a direct reference is pinned by `@<commit>` or, for a wheel URL, by its
  digest, and `installed_direct_references` reads either back from pip's `direct_url.json`.
- **segment** (`envs/segment`, one worker env for BiRefNet and SAM 2.1: torch 2.14,
  transformers 5.17.0, timm, kornia, einops): see [segment.md](segment.md), "Envs". `uv pip
  compile` locks for Python 3.11 on each platform, not yet freezes of a working env; the
  headers are the wheels summed from PyPI (3.08 GB cuda-linux, 0.19 GB mlx-darwin).
- **score** (`envs/score`, one worker env for SheetSage2: SheetSage2's own requirements.txt at
  its pinned revision - torch 2.8.0, torchaudio 2.8.0, transformers 4.45.2, numpy 1.24.3 - older
  than every other env's and so its own): see [../SCORE.md](../SCORE.md), "The env". `uv pip
  compile` locks for Python 3.11 on each platform, not yet freezes of a working env; the headers
  are the wheels summed from PyPI (4.00 GB cuda-linux, 0.15 GB mlx-darwin).
- **video**: see [video.md](video.md), "Env". cuda-linux is `ltx-cuda-linux.txt` (env key
  `video-ltx`): the image recipe's resolution plus `gguf`, `torchao` and `av`. mlx-darwin is
  `ltx-2-mlx-mlx-darwin.txt` (env key `video-ltx-2-mlx`): ltx-2-mlx's two workspace packages
  as `git+…@<commit>#subdirectory=packages/<name>` references, mlx 0.32.2 as in the image env,
  `av`, no torch. The recipe is named `<engine>-<backend>`, and the Mac's engine is the
  library's own name, hence the doubled `mlx`.
- **tts cuda-linux** (`higgs-v3-sgl` extra, Python 3.12): this is the working
  BookForge `sglomni` env (Owen: *"mirror it. it should be exact"*). `uv` is kept
  because it is part of that env. `flashinfer-jit-cache` comes from flashinfer's own
  per-CUDA index. Without it the server compiles kernels on every cold start.
  `serve_higgs_sgl.sh` ships with the worker
  (`crucible_higgs/engine/higgs/launch/`).
- **tts mlx-darwin**: `mlx-lm==0.31.3`, the version the batched fast path is pinned
  to. `mlx-audio==0.4.8`, because 0.5.1 raised TypeError on every generate under
  transformers 5.x. That was measured on a since-removed engine, so a re-measurement
  is owed. Narrator must be at or after bookforge `fbc235bf`
  (`item_sampling.py`), otherwise take rungs are silently ignored.
- **CUDA toolkit links** (`envpatches.ensure_cuda_toolkit_links`): flashinfer
  compiles with the nvcc inside `nvidia/cu13` only when that directory looks like a
  toolkit (`lib64 -> lib`, `libcudart.so -> libcudart.so.13`). The links are
  relative and created after pip and before the stamp. An existing link that points
  elsewhere is refused, not replaced. Without the links, installs succeed and the
  first render fails.

### ASR on the Mac

CTranslate2 has no Metal backend (`device="mps"` is a ValueError). Running it on the
CPU would silently change `compute_type` to int8 and produce a different
transcript, so the Mac runs mlx-whisper behind the same job type and wire. Each
whisper id has two conversions, and the transcript sidecar records which one ran.
`vad_filter: true` is refused on mlx (`vad_unsupported_by_engine`), because
mlx-whisper has no VAD. `language_probability` comes from `detect_language()` on
the first 30 s of the window. Measured on the M1 Ultra, 2026-09-14, over one 900 s
window with word timestamps: turbo peaked at 2,654,916,970 B (25.4x realtime) and
tiny at 549,418,642 B (75.3x). Accuracy between the two engines has not been
compared.

## Site-packages patches (`envpatches.py`, `envs/llm/patches/`, `envs/tts/patches/`)

A patch is defined by its distribution, target file, marker, an optional string
that must be absent, and a current-version marker; a patch with only an older
marker is reported `stale`. It is selected by the recipe's pins: a distribution
that is not pinned gives `not_applicable`, never a silent skip. `apply_patches`
runs after pip and before the stamp, and success is proven by `check_patches`, not
by the script's exit code. The markers in each script and in the envpatches table
must match exactly.

Script contract: `<env python> <script> <env prefix>` (or `CRUCIBLE_LLM_ENV`).
Scripts are idempotent by marker and patch the live file, never `.orig`. They are
version-pinned to mlx-lm 0.31.3 (`VERSION_MISMATCH`, exit 2) and all-or-nothing
(`ANCHOR_NOT_FOUND`, exit 2). `NOT_FOUND` and `AMBIGUOUS` are reported for a
missing file or two site-packages trees. `site-packages` is found by glob and
deduplicated by real path. Line endings are preserved.

`apply_patches` runs each distinct script once per call (one script may own several
rows). `install_env` applies the table after a recipe install, after a direct-
reference reinstall, and, when the plan is `nothing`, still repairs a row that is
`missing` or `stale` (`envpatches.repair`), so `crucible install <type>` is always
enough to bring a patch in.

**The sglang-omni stall guard** (`tts` env, cuda-linux only, selected by the
`sglang-omni` pin; `not_applicable` on the Mac). One script,
`patch_sglang_omni_stall_guard.py`, edits three files under
`sglang_omni/models/higgs_tts/` and reports three rows per edition. It has two
editions of one contract, picked by the installed version: v2 for 0.1.4
(`sglang-omni-stall-guard-sampler`, `-model`, `-model-runner`) and v3 for 0.2.0
(`sglang-omni-stall-guard-v3-*`). Each `EnvPatch` names its version
(`EnvPatch.versions`), so a recipe pinning the other one reads `not_applicable`, and
`ensure_applied` (narrator's start) reads the version off the env's dist-info and
refuses `VERSION_MISMATCH` for a version with no edition. v3 makes the same edits
at four moved anchors: the pool's buffers are made before 0.2.0's `reset_row(0)`
in `__init__`; `reset_row` empties the guard first, because 0.2.0's fused Triton
reset (`reset_kernels.py`) returns before the generic path; `sample_independent_batched`
lost its underscore; and so did the shadow buffers (`cg_active_*`). 0.2.0 has no
stall handling of its own. The contract it implements is in `internals/voices.md`
(Serving):

- `sampler.py`: `HIGGS_STALL_GUARD` parsed at import (`STALL_GUARD`,
  `STALL_RING_WIDTH`); the pool's `stall_run [max_bs]` and
  `stall_ring [max_bs, window]` (−1 = empty), cleared by `reset_row`; in
  `batched_step_direct` the penalty before sampling (cb0 only, in place: gather
  the ring's codes' logits, subtract, scatter back; an empty slot points at the
  ring's newest code and a repeated code is written with the same value, so the
  write is deterministic) and the count after it, both branchless with fixed
  shapes; the eager `batched_step` gathers, passes and scatters the state.
- `model.py`: the CUDA-graph shadow buffers `_cg_active_stall_run/_ring`, sliced
  into `batched_step_direct`.
- `model_runner.py`: gathered beside `step_count` before the captured decode and
  scattered back in `_decode_pack_gpu`.

Off (`"off"` or unset) allocates the buffers and touches nothing else: no
gather/scatter, no penalty. The tests run the patched sampler on CPU against the
stock files of both versions (`tests/fixtures/sglang_omni_0.1.4_higgs_tts/`,
`..._0.2.0_higgs_tts/`; every behaviour test runs on both editions, 0.2.0's with its
fused reset taken) and prove a render that never stalls draws exactly what stock
draws, guard on or off. v3 has not been measured on a GPU yet.

Versioning: every edited file carries `# PATCH (crucible stall-guard v<N>, ...)`.
The table's marker is the version-free prefix and its `stale_marker` the edition's
tag, so a file with an older version reports `stale`; the script then re-derives
it from its `.orig` snapshot. A new edition is a new `EDITIONS` entry in the script
and its rows in `envpatches.py`, together.

**The S2-Pro SM86 whitelist** (`patch_sglang_omni_s2pro_sm86.py`, sglang-omni 0.2.0
only, rows `sglang-omni-s2pro-sm86-engine-builder` and `-audio-decoder`). 0.2.0
refuses Fish Audio S2-Pro on an SM86 card because its Fast-AR decoder is gated on a
list of validated GPU generations; the patch adds SM86 to the flashinfer path SM89
takes, in both copies of that list. Proven by one word-perfect render on owens-pc
(CRU-52). The sgl020 recipe pins nvidia-cuda-nvcc, -crt and nvidia-nvvm to 13.0.88,
the runtime's minor version, because flashinfer JIT-builds its SM86 kernels with
them. `NarratorEngine.start` (served arm) applies it
itself before narrator starts, so a deploy that installs a new wheel and never
runs `crucible install` still gets it on the next load; `crucible env patch tts`
and doctor's `tts_patches` rows cover the rest.

**The Drama 3 host embedding** (`patch_sglang_omni_drama3_host_embed.py`, sglang-omni
0.2.0 only, row `sglang-omni-drama3-host-embed`, CRU-55). Drama 3 int4 holds 20.0 GiB
of weights on the card, and 0.96 GiB of that is the 252288-row input embedding. Decode
only ever embeds the previous main token, which is one of the 4097 lm_head candidates
(the semantic codes and EOS). The patch builds the backbone's `embed_tokens` as a
`HostEmbedding`: the full table in host memory, plus the candidate rows (16 MiB) and a
token-to-row map (1 MiB) on the card. A captured decode reads only the card table. An
eager prefill gathers its other rows on the host and copies them over. The rows are
the stock ones, so outputs don't change. On the 3090 Ti this is the margin between
serving and spilling. The other half of the fit is flags, not patches: Drama 3's
`--preprocessing.gpu none` / `--vocoder.gpu none` drop only the gpu pin, and the
factory's device stays None, which resolves to the current CUDA card. Running those
stages on the CPU takes `--preprocessing.factory.device cpu --vocoder.factory.device
cpu`.

**The Drama 3 decode-only vocoder** (`patch_sglang_omni_drama3_decode_only_vocoder.py`,
sglang-omni 0.2.0 only, row `sglang-omni-drama3-decode-only-vocoder`, CRU-55). The
vocoder stage loaded the whole 1.87 GB fp32 Fish codec, but it only decodes. The patch
loads it on the CPU, swaps the encoder, `quantizer.pre_module` and
`quantizer.downsample` for `nn.Identity` (1.06 GiB), and then moves it to the stage's
device. Decode is bit-identical (checked on the CPU), and the 704 MiB that's left is
all the vocoder needs. It doesn't make an fp32 vocoder fit on the 3090 Ti, though: a
non-streaming decode runs the whole clip at once at ~5 MB of fp32 activations per
frame, so a 10 s clip needs ~1 GiB and the 2048-frame cap needs ~10 GiB. On the PC
the vocoder stays on the CPU, which caps the aggregate at ~1.1x realtime.

**The Drama 3 windowed vocoder** (`patch_sglang_omni_drama3_windowed_vocoder.py`,
sglang-omni 0.2.0 only, row `sglang-omni-drama3-windowed-vocoder`, CRU-57). It lets
the vocoder run on the 3090 Ti with a small, fixed activation footprint. Windowing the
raw codes, which is what upstream's streaming windows do, isn't exact. The quantizer's
`post_module` is an 8-layer, window-128 causal transformer whose reach is far longer
than any practical overlap: 16, 32 and 64 frames of left context gave 11.7, 12.0 and
15.4 dB SNR against a whole-clip decode of the same codes. So the patch splits the
decode:
- The codebooks and `post_module` run over the whole clip, at a few KB per frame.
- The causal conv part (`quantizer.upsample` and the decoder) runs in windows of
  `--vocoder.factory.decode_window_frames` new frames, after
  `--vocoder.factory.decode_window_context_frames` (default 16) frames of left context
  whose output is dropped. This part holds nearly all of the ~5 MB/frame of
  activations, and its receptive field is ~10.6 frames.

The output matches a whole-clip CPU fp32 decode to float rounding (119.6 dB SNR,
worst seam 114 dB). With `window_cuda_graphs` on, the fixed-length conv window is one
CUDA graph. Right padding is harmless because every layer is causal. At startup the
stage decodes one 2048-frame request and refuses to start if that doesn't fit its
`--vocoder.gpu_memory_fraction` share. Non-streaming requests decode one at a time;
streaming windows go through the same decoder. Without `decode_window_frames`,
nothing changes. `--vocoder.factory.decode_window_latents_device cpu` keeps the
codebooks and `post_module` (456 MiB) on the host in fp32, and only the conv half
(286 MiB) goes to the card. The patch builds on the decode-only patch and refuses
without it.

On the PC, the int4 base serves with `--vocoder.process pipeline` (the vocoder shares
the engine's process and CUDA context, which saves ~0.45 GB), fp32, window 16, CUDA
graph, and `--tts_engine.gpu_memory_fraction 0.865`. The engine's fraction counts only
its own load, not the vocoder's, so making room for the vocoder means lowering it.
Measured (CRU-57):
- aggregate 3.7x, 5.7x and 9.2x realtime at widths 1, 2 and 4, up from ~0.8x, 0.9x
  and 1.0x;
- per-stream RTF 0.27 to 0.42;
- at least 783 MiB free, with WDDM shared flat;
- KV 14,040 tokens.

The launcher is `E:\claude-files\keep\crucible\cru57\serve_drama3_pc_gpuvocoder.sh`.
The bf16 fused overlay does not fit with any vocoder on the card. Its engine loads
21.44 GiB, which leaves ~0.33 GiB of KV at 0.92. Even with conv-only fp32 (~0.5 GiB),
mrr 2 and a 2.2k-token KV, the card dropped to ~510 MiB free. `cpu_offload_gb` fails
while loading the bf16 overlay (sglang's GemmaRMSNorm weight loader writes to an
on-card buffer from a host param). So bf16 stays on the CPU vocoder.

A fused fine-tune with its dense backbone at int8 does fit. The overlay replaces the
base's `qweight/scales/qzeros/g_idx` under their own names with GPTQ 8-bit (symmetric,
group 128, zero point 128). Its config keeps the dense targets with `dense.bits = 8`.
No patch is needed: the Drama 3 quantization config builds the dense GPTQ-Marlin config
from that block, and sglang maps (8, sym) to `uint8b128` (W8A16, SM80+). With ckpt 2100
the engine loads 20.36 GiB, 0.3 GiB over int4.

It serves at fraction 0.885 with the conv-only vocoder (`decode_window_frames 8`,
`decode_window_context_frames 8`, `decode_window_latents_device cpu`, fp32) and decode
graphs up to batch 4. Measured:
- 2.97x, 4.47x and 6.10x realtime at widths 1, 2 and 4;
- at least 1.07 GB free, no spill;
- KV 13,066 tokens.

The full GPU vocoder at 0.875 was no faster at width 4 (5.94x), with 0.70 GB free. So
the width-4 gap to int4 is the engine, not the host half of the vocoder. The launcher
is `E:\claude-files\keep\crucible\cru57\serve_drama3_pc_int8fused.sh`.

The four mlx-lm 0.31.3 patches (`llm` env, mlx-darwin only).
`MlxLmEngine.start` refuses `llm_env_unpatched` unless all four report `applied`:

1. **top_logprobs 11 → 40.** The server validator is the only limit
   (`_format_top_logprobs` accepts any `top_n`). The decide door asks for
   labels + 4, and Briefcase needs 11 and 26 labels.
2. **float32 logprobs.** Stock mlx-lm normalises in bf16, which introduces an error
   of up to 0.0625, so `label_mass` came back 0.94-1.06 (qwen3.5-2b, 95th
   percentile 1.055). The patch returns float32 logprobs from all three sites; the
   sampler still reads the stock values, so generation is unchanged.
3. **Fatal generation thread.** An exception in `ResponseGenerator._generate`
   ended only that thread, and requests waited forever. ContentStudio saw 17-20
   minute hangs on 2026-09-25 (upstream ml-explore/mlx-lm#1672). The patch wraps
   the thread target so an exception prints the traceback and calls
   `os._exit(70)`. `sys.exit` would end only the thread.
4. **Cache counters.** `left_padding`, `lengths`, `offset` and `_idx` updated lazily
   grow an unevaluated graph that the prompt cache stores. On Qwen3.5/3.8
   (ArraysCache) that exceeds Metal's buffer limit (499000). This was reproduced on
   the 27B with ContentStudio's real requests. The patch adds the counters to the
   decode step's existing `mx.async_eval`.

`MlxLmEngine` also applies its own patches at start (`SELF_APPLIED_LLM_PATCHES`,
`envpatches.ensure_applied`), so they reach a Mac on the next load with no
reinstall: the decide door's items route and its helper, the detokenizer table,
and structured output (`mlx-lm-structured-output` on `server.py`,
`mlx-lm-structured-output-batch` on `generate.py`, and the helper
`mlx_lm/_crucible_grammar.py`), which enforces `response_format` with llguidance
(engines-and-capability.md, "Structured output").

## Weights store (`weights.py`)

- The layout is `~/.crucible/<family>/<id>/<backend>/`. The families (`models`,
  `voices`, `rvc`) are separate namespaces, so a voice pull cannot overwrite a model
  with the same id. A directory counts as installed only when
  `crucible-pull.json` exists, the revision matches the manifest, and every file the
  spec names is present. For example, a `dots-ocr` GGUF without its `mmproj` is not
  installed.
- There are three pull shapes, and all write the same stamp:
  - `pull`: a whole-repo snapshot, or only the named files on `llama-windows`. A
    GGUF repo holds every quantisation.
  - `pull_archive`: one `.tar.gz`, digest-checked before unpacking, used for RVC
    models. The tar member check is written out because `filter="data"` requires
    Python 3.12 or later.
  - `pull_files`: named files placed exactly where an engine looks, used for
    rvc-base and the separators. All digests are verified before any file is
    placed. `stamp_name` gives one stamp per set, for flat directories such as
    `denoise-models`. `force` replaces only this set's files.
  - `pull_archive` and `pull_files` fetch through one `_hub_download` of a `HubFile`
    and map hub exceptions through one `download_error` table: gated first, then a
    missing repo, revision or entry, then anything else.
- **Pinned vs local.** A local voice path is never fetched, stamped or deleted. It
  is reported with `pulled = None` and may disappear between jobs.
- **Aliases** (`[model] weights_of`, Owen 2026-09-23: *"One
  copy on disk, two fit rows in the catalog."*). An alias's weights are its base's
  folder and stamp. The alias owns only its `extra_files` (the llama-windows
  projector) and a record beside the base's stamp. Removing a base is refused
  (`weights_shared`) while a pulled and installed alias holds it. Removing an alias
  takes only its own files. Pulling an alias pulls the base first.
- **Cancel.** The progress hook is the only point where a `snapshot_download` can
  be interrupted, and it runs for every chunk. `PullCancelled` is never wrapped in
  `WeightsError`, and the partial files are removed. `_Reporting` counts bytes
  itself, because a disabled tqdm bar (`HF_HUB_DISABLE_PROGRESS_BARS`) does not
  call `update`, which would remove the cancel point. Only byte bars are reported.
- `_QuietUnauthenticated` filters only the Hub's "unauthenticated requests"
  warning. All pulled repos are public unless gated.
- **Gated repos.** A `GatedRepoError`, from a snapshot or a single-file download, becomes
  `gated_message`: the repo's page to accept the licence on, the token page, where the token goes
  (`$HF_TOKEN` or `[hf] token`), and the pull command to run again. Nothing is downloaded around
  a gate. An audio or video arm that declares `gated = true` refuses before the first request
  when there is no token at all (audio.md, "Weights").
- **Companions** (`audioweights.py`, `videoweights.py`): a second repo an arm needs (YuE2's
  decoder, LTX-2.5's GGUF transformer) is a `pull_files` set in a subdirectory of the model's
  folder, with its own stamp and sha256s; the model counts as installed only with every
  companion.
- `resolve_revision` resolves a repo to its current head in the engine, which
  already holds the HF token, so apps do not need a copy.
- `stranded` reports directories that no manifest declares. It never deletes them.
- **The Hugging Face cache.** A snapshot pull first hard-links whatever the Hugging Face cache
  holds at exactly the pinned revision (`adopt_hub_cache`, `$HF_HUB_CACHE`, else
  `$HF_HOME/hub`, else `~/.cache/huggingface/hub`); the hub download then hashes each linked
  file against the hub's sha256 and fetches only what is missing or different. The stamp
  records `linked_bytes`. Measured on the Mac's Qwen-Image 2.1 (image.md, "Weights and the
  Hugging Face cache").
- Every weights subject (model, ASR, align, voice, RVC and denoise manifests)
  answers `pull_command` (the exact command that fetches it) and `aliases()` (the
  manifests that share its weights; empty for kinds that cannot be aliased).
  `require_installed` names `pull_command` and `aliases_holding` asks `aliases()`,
  so `weights.py` imports no manifest module.

## Model manifests (`manifests.py`)

- **One validator per table.** `_parse` runs `_check_document` (top-level tables),
  `_parse_model`, `_parse_backends` (each `[backends.<kind>]` by `_parse_backend`, its
  `memory` by `_parse_memory`), `_parse_defaults` and `_parse_local` (the builder per
  kind is `_LOCAL_BUILDERS`). Each starts with `tomltable.check_table`, so a new key
  goes in that table's validator and its allowed set together. `resolve_weights_of` is
  `_weights_base`, then `_check_shared_facts` and `_check_shared_pins`.
- Validation is strict: an unknown key is refused, because a typo such as
  `memory_bytes_estimat` must not load with no estimate. `bool` is not accepted
  where `int` is expected.
- **Engine per (backend, class family).** The family (`text` or `pages`) is derived
  from what the block **serves** (`serves`, defaulting to `[model] modalities`,
  and allowed only to narrow them), never declared. mlx-darwin needs two engines:
  mlx-lm cannot take images, and `mlx-vlm` is Crucible's own dots-specific page
  server. `llama-windows` uses `llama-server` for both families, with `--mmproj` as
  the difference. On `cuda-linux` the weights' form decides: a block that names a GGUF
  `file` runs on `llama-server`, a whole repo on vLLM (`manifests.block_engine`); the
  `engine` key must agree, and a mismatch is refused saying which form the block is.
- **Image rules.** `--skip-mm-profiling` is refused when `image` is served, because
  pages would then meet an engine with no memory reserved for them.
  `--language-model-only` is refused when `image` is served, because the engine
  would answer pages it cannot see. On every `llama-server` block, `file` is required, `mmproj`
  is required when images are served, and `mmproj` is refused otherwise.
- **Forms.** A `llama-server` block may list `[[backends.<kind>.forms]]` (`name`, `bits`,
  `file`, `memory_bytes_estimate`, `memory`), best first, instead of stating those keys
  itself; `_check_block_numbers`, `_parse_forms` and `_check_form_order` hold the rules.
  Read the block through `ModelManifest.spec(kind, form, host=)`, which flattens the form
  a host takes (`pick_form`) or the one named; `ModelManifest.block(kind)` is the shared
  part. Every form of a block is one folder and one stamp: `weights.pull` adds a second
  form's file beside the first (`same_pin_files`) and keeps the stamp, so the first stays
  installed. Design and the picks: docs/FITS-AND-THE-CARD.md section 8.
- **GGUF floor.** Owen 2026-09-26: *"we can quantize if we need to. no less than 4."*
  Q3, Q2 and IQ2 files are refused.
- `[defaults]` may contain only keys the engines honour. A field stated in the
  request wins over the manifest, and a field neither states is left to the engine.
  `crucible/sampling.py` applies this and reports the source of each value. An
  integer `temperature = 0` is accepted.
- `params_b` is load-bearing: it is the first key of a goal class's automatic
  pick and what its goal is compared against, so 0.8 is not rounded. Each backend
  block's `bits` (4 to 32) is the second key; it is stated on every qwen manifest,
  checked against what the block's file, repo or dtype implies
  (`precision.implied_bits`), and wins over that reading where both exist. `trained_context`
  (`max_position_embeddings` at the pin) is required. Without it the card-derived
  ceiling was unbounded: the 9B on the Mac was offered 1,389,135 tokens.
- `display` and `description` are required when `[local]` exists. `[local]` is
  base-only on aliases and feeds only `lineup.py`.
- `max_context` is the largest context a load may request. When it is absent, the
  ceiling is the served context. It must be ≤ `trained_context` and ≥ the served
  context. Owen 2026-09-23: requesting more than this *"throws an error back to the
  app"*.
- **Memory terms.** `engine_total = weights + overhead + KV(context, concurrency)`,
  KV stated as `kv_bytes_per_token` (llama-server, MLX) or, on every vLLM block, as
  vLLM's block layout `kv_blocks = { tokens, bytes, state_blocks }`; a vLLM block
  stating a rate is a `ManifestError`. The terms must add up to `memory_bytes_estimate` within
  `MEMORY_TERMS_TOLERANCE` (5%). That tolerance catches GB/GiB mix-ups (7.4%) and
  computed-vs-measured KV errors (24%). `overhead_bytes = 0` is allowed.
  `basis` is `measured`, `computed` (a floor) or `declared`.
- Local ids may not contain `/` (`manifest_model_id_slash`), because the slash marks
  an upstream model id.
- `load_all_manifests` sorts by id, not path. `-` sorts before `.`, so path order
  would put `qwen3.8-27b-4bit` before `qwen3.8-27b`. `/v1/models` lists in this
  order.
- `resolve_weights_of` codes: `weights_of_unknown`, `weights_of_chain`,
  `weights_of_backend_missing`, `weights_of_pin_mismatch` (hf_repo, revision or
  file) and `weights_of_fact_mismatch` (family, params_b, trained_context,
  defaults).

## Model catalog numbers (`models/*.toml`)

### Rules that hold across the catalog

- **vLLM `--gpu-memory-utilization` is a budget, not a demand.** vLLM fills whatever
  the budget leaves with KV: `KV = util × total − non-KV`. It does not subtract the
  Windows desktop. On blocks with `[memory]` terms the value is ignored at runtime,
  because `vram.py` appends `--kv-cache-memory-bytes` and its own utilisation after
  the manifest args, and argparse keeps the last value.
- **Computed KV slopes are too small.** vLLM pads the attention page up to the
  gated-delta recurrent state. Measured against computed: 9B 40,337 vs 32,768
  (23% under), 27B-4bit 86,251 vs 65,536 (24%), 0.8B 18,023 vs 12,288 (32%). Do
  not compute a vLLM slope. llama.cpp KV is exact f16 and unpadded.
- **Only full-attention layers grow with context.** Qwen3.5/3.8 use
  `full_attention_interval` 4. The other layers are gated-delta with state per
  sequence, not per token.
- **mlx-lm prefill residual.** Prefill runs in 2048-token steps with logits over
  the 248,320-token vocabulary, so one step's logits are 2.03 GB. The 9B's residual
  is 2,069,045,094 B, and smaller mlx blocks carry it because the vocabulary is the
  same size. Computed weights + KV came out 34% under the measured value on the 27B
  at 98k context, so no long-context mlx estimate is computed.
- **mlx-lm batch sizing** (2026-09-24, measurement owed): the limit is Metal's
  `max_recommended_working_set_size`, 55,662,788,608 B (51.84 GiB) on the M1 Ultra,
  above which the Mac pages. The per-sequence cost is KV + float32 gated-delta
  state + conv state, held by the decode batch and by each of
  `--prompt-cache-size` cached sequences, plus `--prompt-concurrency − 1` extra
  prefill residuals. All three flags are always stated (`MlxLmEngine.start` refuses
  an argv without them). The chat door admits `--decode-concurrency + 1`.
- **Budgets used for `max_context`** (computed 2026-09-23, load tests owed): the
  3090 Ti has 24,564 MiB less 3 GiB = 22,535,995,392 B, and the Studio has 64 GiB
  less 25% = 51,539,607,552 B. 131072 is a cap chosen because longer prefills are
  not worth the time, not a memory limit. On mlx-darwin it is an admission ceiling
  only, because mlx-lm takes no context flag.
- **llama-windows blocks are declared**: file sizes plus Foundry's 1.5 GB
  `OVERHEAD_GB`. No Windows card has served them yet.
- **Local form.** The Ollama tag uses the same weights as the served form (for
  example, bf16 rather than the default q8_0). `needs_bytes` is the download plus
  1.5 GB, declared.
- Qwen3.5 has `thinking = false` by default. With a bounded budget the model spends
  it all on reasoning and returns no content. Both apps used to send this
  themselves.

### Per model

- **qwen3.5-9b** (the cleanup model): `context_default = 16384`. Four client records
  support that value; the earlier 12288 was the wrong tier of BookForge's
  `numCtxMaxForModel`.
  - cuda-linux, measured 2026-09-12 on the 3090 Ti: engine peak 19.52 GiB. The
    usable utilisation window is about 0.80-0.88: at 0.79 there is no KV pool, and
    0.85 with the default `--max-num-seqs` thrashed while capturing 51 CUDA graphs.
    `--max-num-seqs 16` gives 9 graphs in 5 s.
  - `--skip-mm-profiling` is worth 1.90 GiB (measured A/B).
    `--language-model-only` skips loading the 912,020,960 B vision tower (vLLM
    `no_init_weights`), which roughly doubles the KV pool at the same utilisation.
  - Calibrated 2026-09-18: weights 18,038,862,643, overhead 1,476,395,008,
    slope 40,337. The estimate was deliberately not lowered.
  - mlx: peak 20.38 GB at 12,198 tokens. RSS reads lower because weights are
    memory-mapped. At batch 16 the total is 32.14 GiB of 51.84.
  - llama-windows: Q8_0, because cleanup is where a wrong word is silently wrong.
  - The 9B is the goal for `decide` (docs/VERB-SIZING.md); it was `clean`'s too until
    that class was retired to the apps (2026-10-25). It was the local floor for
    translate and simplify until 2026-10-09; that floor is gone.
- **qwen3.8-27b-4bit** (the PC's 27B):
  - cuda-linux uses `avyukth/...-AWQ-INT4`, one 18.57 GB file. cyankiwi's build
    (21.02 GB) does not fit with KV.
  - At 98304 context the guard refused it (23.3 GiB needed), so cuda-linux serves
    16384 and has `max_context` 32768. The measured peak is 20.15 GiB, the only
    fully measured row.
  - Terms: weights 18,061,981,175 (the card figure less the 921,460,192 B tower),
    overhead 1.44 GiB, slope 86,251.
  - `--gpu-memory-utilization 0.86` is the smallest that starts at 16384 (0.85
    fails).
  - fp8 KV might double the context but is unverified on Ampere.
  - mlx peak is 31.55 GiB at 98,220 tokens (two methods, 0.6% apart). The residual
    is 11,381,997,601 B. This block has no `[memory]` table: one point cannot
    separate intercept from slope.
  - llama-windows uses `UD-Q4_K_M` (there is no plain Q4_K_M) at 16384 context,
    because 98304 would exceed the declared allowance.
  - Its Ollama local form is the published parent `qwen3.8:27b`, since
    `qwen3.8:27b-24g` is a private Modelfile.
- **qwen3.8-27b-8bit** (Mac only; Owen 2026-09-17: *"put 8 bit on the Mac. 4 bit
  for pc"*; 2026-09-23: *"we shouldnt have an 8 bit 27b on here ... wont fit in the
  gpu"*): the weights (29,501,218,479 B) are the hub's blob sum. The residual is
  the 4-bit's (a double-counted KV term was removed 2026-09-23). At decode 8 and
  prompt 1 the total is 49.66 GiB of 51.84. A second concurrent prefill would page.
- **qwen3.5-4b / 2b / 0.8b** (every text verb's small end since 2026-10-09; decide
  only before): official Qwen repos.
  The 2B is full precision everywhere (Owen 2026-09-24: *"full quant when
  possible"*). Images are served on cuda-linux and llama-windows, text only on
  mlx-darwin.
  - The 0.8B's text half was measured (2026-09-23): 1.53 GiB weights,
    0.75 GiB overhead, slope 18,023. The 2B's slope equals the 0.8B's exactly, and
    the 4B's equals the 9B's, because those pairs have identical attention
    configurations.
  - The 1.90 GiB image reserve (the 9B's A/B) is carried as an upper bound.
  - vLLM holds a constant 138,033,759 B beyond the language model and does not
    load `mtp.*`.
  - `--limit-mm-per-prompt {"image": 8, "video": 0}` matches `decide.MAX_IMAGES`.
- **qwen3.5-9b-vl / qwen3.8-27b-4bit-vl**: aliases that serve the vision tower.
  Switching between an alias and its base is a full engine reload (about 20 s on
  the 9B). Neither fits the 3090 Ti: the 9B-vl leaves 1,700 tokens of KV, and the
  27B-vl has no KV room at all. No mlx block exists. On llama-windows they apply
  only on machines without WSL.
- **dots-mocr** (the page reader; it replaced dots.ocr in 3.11.103):
  - `dots-ocr` is an alias (`weights_of`), so an app that names the old id gets the
    new model. A book page at 200 dpi is about 3,450 image tokens and the largest page
    14,400; with a 16,384-token answer that is the 32768 context.
  - cuda-linux is declared at a 0.5 utilisation budget (12,878,610,432 B). Both
    apps reserve this; a larger reservation once OOM-killed the host under WSL,
    because reserved VRAM is also committed host RAM. A measurement is owed.
  - The GGUF pair is `prithivMLmods/dots.mocr-GGUF` Q8_0 plus its Q8_0 mmproj
    (ggml-org has published none). Its projector was checked on 2026-12-22 for the
    key the anthonym21 dots.ocr one lacks: `clip.vision.projector.scale_factor`, which
    llama.cpp requires. The F16 projector is the next pin if Q8 reads worse.
  - mlx: the env has no torch, so `mlx_vlm_serve.py` hands mlx-vlm the image
    processor that works without it (`let_dots_load_without_torch`).
  - mlx (measured 2026-09-21 on dots.ocr): `--width 12` equals `PAGE_CONCURRENCY`. Width 2 is
    reproducibly slower than serial. A peak of 13,963,861,086 B was measured on
    twelve 1300×2232 pages. The engine embeds one image at a time (the Metal
    watchdog kills twelve large pages in one call) and keeps prefill equal to the
    batch size.

## Catalog (`catalog.py`)

- `subjects()` is the single list behind both `GET /v1/catalog` and pull tasks.
  Kinds are listed in `KINDS` order. `engine` exists only on `llama-windows`, and
  `rvc-base` has the single id `base`.
- `license` is always null, because no manifest schema carries a license.
  `expected_bytes` is null for models and voices (a whole-repo snapshot has no
  declared size), and 0 or null for aliases, whose download is counted on the base.
- Local voices are not catalog subjects, because pull and remove would both refuse
  them.
- `backends_declaring` is on every row of a module file, because some subjects
  exist on one machine only (the Mac's 8-bit 27B).
- `stranded_weights` reports folders under an alias id as stranded, because an
  alias owns no folder.
- `Removals` is kept in memory only and records the last 20 deletions with who
  asked.
- `locate_installed` and `remove_subject` are the door's questions in the door's
  order (unknown kind, unknown id, not installed, held), each a `RemoveRefused` with
  the route's status and code. `remove_subject` takes a `holder` callback so the
  server can answer "resident or named by a task" and the CLI, with no
  server, can answer "nobody". The `subject_unknown` text points at
  `crucible api catalog` (there is no top-level `crucible catalog`).

## Tasks (`tasks.py`)

- A task is work done to the server (`pull`, `install`, `module`, `engine`,
  `engine-restart`), not with its card. Tasks run one at a time, are not persisted,
  have no queued state, and are kept in memory (`HISTORY` = 50). Every task runs
  beside whatever holds the card: a pull is disk and network, an env build is
  disk, network and CPU, and an install or module ends in the additive take-up
  (`take_up_installed`), which adds the types it turned on and replaces no
  plugin a job is running on. A second task while one runs is still refused
  `task_busy`.
- **Pull cancel** is cooperative: `DELETE` sets a flag, and the progress hook raises
  `PullCancelled` on its next call. The cancel check is not throttled; progress
  events are (0.5 s). **Install cancel** sends SIGTERM to the subprocess, with a
  10 s grace period.
- Installs run the `crucible` console script found next to the interpreter, then on
  `PATH`, never `python -m crucible`, which would import a `crucible/` folder in the
  current directory. `CRUCIBLE_HOME` is set explicitly. The last `crucible: ` line
  of output is the failure reason.
- A single pull that is already installed is refused. A module entry that is
  already installed is skipped.
- A module is validated as a whole before anything runs. Class needs are resolved
  per server from its capability record. A class this server cannot serve becomes
  an `unmet` row with the capability row's own reason; it does not fail the module.
- A module's job types and subjects are judged against THIS card before anything
  is installed (`tasks/modulefit.py`, reading `installplan.live_decisions`, the
  same decisions install-on-submit and `GET /v1/capability/plan` read). An env
  nothing of which runs here is not built; a subject that cannot run here is not
  downloaded. Each is a `skipped` event and `unmet` rows with the plan's own
  lines; the rest of the module goes on. A subject no class weighs (rvc's base
  assets, the llama.cpp engine, a model in a family of its own) is not judged.
- After its entries, a module turns on the job type each one is for (the named
  type for an install, the class's type for a need, the subject's own type for a
  subject: a `denoise` separator is for `denoise`), one `enable <type>` step each,
  through `jobflags.set_enabled`, the door `PUT /v1/settings/jobs/{type}` uses.
  A type already on is skipped; a type nothing of the module left here is
  skipped; a refusal (`job_type_cannot_hold`, `env_not_built`,
  `job_type_undecided`) is a `skipped` event and `unmet` rows, one per class the
  entry is for. Every `unmet` row carries `entry`, the step it came from.
- Engine move and restart are relayed from the host or orchestrator door (NDJSON)
  line by line, with no read deadline. Unreadable lines are forwarded as events.
  Endings:

  | condition | code |
  |---|---|
  | no `$CRUCIBLE_HOST_DOOR` | `engine_move_needs_host` or `engine_restart_needs_orchestrator` |
  | connection refused or timed out | `host_unreachable` |
  | stream ends with no terminal event | `host_install_failed` |
  | a `failed` event | that event's own code, verbatim |

  A restart's stream dies with the process, so clients should believe `/v1/info`
  rather than the stream.

## Module files (`modules.py`)

Module files are generated by `scripts/gen-modules.py` and never written by hand;
`--check` guards them. A declaration lists job types, capability classes and named
subjects. Classes are sent to the server unresolved, and each server resolves them
from its own record. At generation time the generator only checks that a class
exists and selects a model. A class with several candidates and no floor must be
named explicitly. Only model classes resolve (`capability.models_by_class`, the
same table `classes_for_model` reads); voices and other kinds must be named.
Every subject carries `backends`, which the app strips before posting. The version
is `<crucible version>+<first 12 hex of the sha256 of the content>`, excluding the
version field itself.

## `crucible api` (`apiclient.py`)

- The client verbs live under `api` because `crucible models` and `crucible voices`
  already describe this build, not a server. One binary provides both, as Ollama
  does.
- **Output is always JSON on stdout.** A single request prints one indented
  document. A followed stream prints one compact JSON line per event, then the final
  state. The only exception is `job artifact`, which writes raw bytes. There is no
  `--json` flag.
- **Refusals are printed verbatim** to stderr with exit code 1. For example,
  `server_busy` is kept as-is so it can be searched for. Transport failures and
  client refusals have their own codes. Two refusals are mapped to a sentence
  instead of the JSON (`_next_step`): `unauthorized` names the host and
  `crucible pair <address>`, and the `api_version_*` codes say which side is older
  from `details.server_api_version` / `client_api_version`. `error_in` is the one
  parser of the `{"error": ...}` body, shared with `_pair_call`.
- `server_unreachable` names the resolved connection (`unreachable`): the server's
  name, its URL and which flag or variable named it, then the next step on that host
  (`crucible doctor`, and `crucible lan enable` there for a remote refusal). It never
  says "the local engine" for a `--server`, `--pairing` or `$CRUCIBLE_PAIRING` target.
- **Connection.** Exactly one source: `--url` with `--token`; `--pairing`;
  `--pairing-file`, `$CRUCIBLE_PAIRING` or `--server NAME`; or nothing, meaning the
  local engine. `--url` without `--token` is refused and never falls back to the
  local token. The environment variable exists because `argv` is visible to `ps`.
- `follow` has no read timeout (the server sends a keepalive every 15 s) and no
  automatic reconnect. Resume by passing `--since <last id>`.
- `BrokenPipeError` is caught before `OSError`, so `| head` is not reported as the
  server being unreachable.
- `--params` is JSON validated by the server; job params are not duplicated as
  flags. `--artifacts-dir` does not imply `--follow`.
- `crucible pair <address>` fetches the pairing line through the connect door,
  verifies it on an authenticated route, and saves it to
  `<home>/servers/<slug>.pairing` without printing the token.
