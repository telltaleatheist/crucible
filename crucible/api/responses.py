from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from ..queuesessions import FIRST_WORK_S

Number = Union[int, float]


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class Ping(_Open):
    """`GET /v1/ping`: enough for a client to tell a Crucible from anything else."""

    crucible: Literal[True]
    name: str
    api_version: int
    pairing_version: int
    auth: Literal["token", "none"] = Field(
        description="Whether every other route needs `Authorization: Bearer <token>` "
        "(`token`) or nothing (`none`, like Ollama: a bearer sent anyway is ignored). "
        "Answered here, without a token, so a client or an agent can tell before it asks "
        "anyone for one ([auth] mode, docs/DESIGN.md section 9)."
    )
    pid: int | None = Field(
        default=None,
        description="The serving process's id on its machine.",
    )
    supervised: bool | None = Field(
        default=None,
        description="Whether this process is the one the machine's service runs: false when "
        "a service is installed but this server was started some other way (by hand), and "
        "so holds the port the service needs; null where there is no service to be under.",
    )


class ErrorBody(_Open):
    """What every refusal carries: branch on `code`, show a person `message`."""

    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorEnvelope(_Open):
    """Every error answer: one `error` object."""

    error: ErrorBody


class JobBusyDetails(_Open):
    """`server_busy` from the job door: the job that holds the lane."""

    door: Literal["job"]
    holder: str | None
    job_id: str
    type: str
    model: str | None
    status: str
    since: str
    progress: Number
    message: str | None


class SessionBusyDetails(_Open):
    """`server_busy` (or `session_open`) because a queue session holds the server: nothing
    but its own items runs until it closes."""

    door: Literal["session"]
    holder: str | None
    session_id: str
    type: Literal["session"]
    act: str
    model: str | None
    status: str
    since: str


ServerBusyDetails = Annotated[
    Union[JobBusyDetails, SessionBusyDetails], Field(discriminator="door")
]


class ServerBusyBody(_Open):
    """A `409 server_busy` refusal; `details.door` says which door refused."""

    code: Literal["server_busy"]
    message: str
    details: ServerBusyDetails


class ServerBusy(_Open):
    """The `409 server_busy` envelope."""

    error: ServerBusyBody


class JobFailure(_Open):
    """Why a job failed."""

    code: str
    message: str


class JobRemoval(_Open):
    """Why a job left the queue without running: `removed` is not `failed`."""

    reason: Literal["operator", "client", "expired", "server_restart", "session_closed"]
    message: str
    waited_s: Number | None
    at: str


class JobStatus(_Open):
    """`GET /v1/jobs/{id}`. A job type adds its own `done_extra` keys beside these."""

    job_id: str
    type: str
    model: str | None
    status: str
    progress: Number
    message: str | None = Field(
        description="What the job last said it is doing: its latest progress or "
        "warming message (a load's engine start, phase by phase)."
    )
    position: int | None
    error: JobFailure | None
    artifacts: list[str]
    created: str
    started: str | None
    finished: str | None
    client_ref: str | None
    interrupted_at: str | None
    held_by: str | None
    held_since: str | None
    chunks_done: list[int]
    chunks_total: int | None
    chunk_at: str | None
    resume_id: str | None
    resumed: bool
    sampling: dict[str, Any] | None = None
    removal: JobRemoval | None = None
    request: dict[str, Any] | None = Field(
        None,
        description="An audio job's request as it runs: its `params` with the seed it "
        "uses written in, the values the server settled, and a `reproduce` sentence. "
        "Kept from the moment it starts; dropped when it ends `done` (`audio` is the "
        "record then) and kept when it ends failed, cancelled or interrupted, until the "
        "job is reaped. Null for every other job type (docs/AUDIO.md).",
    )


class QueueWaitingFor(_Open):
    """Why an item waits beyond its turn. `accelerator_busy`: it is at the front and the
    lane is free, but memory on the accelerator is held by a process this Crucible does
    not own; `message` is the guard's sentence naming the holder (pid, name and bytes, or
    the unattributed bytes), and the item is checked again at `next_check_at`.
    `memory_busy`: the same, for host memory: the model's measured footprint does not fit
    in what this machine has available until other programs let go.
    `keeping_calls_together`: it would take a resident model that keeps its calls
    together off the card, so that model's queued calls run first; `details` names the
    `model`, how many go `ahead` (`ahead_ids`) and whether its `turn_taken` already fixed
    them, and `next_check_at` is null. `session_open` (a queued session only): another
    queue session holds the lane; `details` names it (`session_id`, `client`, `act`,
    `model`, `last_activity`, `idle_deadline`), `since` is when it opened, and
    `next_check_at` is null. A session whose client died holds the lane until it idles
    out; its owner closes it with DELETE /v1/queue/sessions/{id}, an operator with
    DELETE /v1/queue/{id}. Either way it leaves the line `expired` when its
    `max_wait_s` runs out."""

    code: Literal["accelerator_busy", "memory_busy", "keeping_calls_together",
                  "session_open"]
    message: str
    details: dict[str, Any] | None
    since: str
    next_check_at: str | None


class QueueItem(_Open):
    """One job waiting in the server's queue."""

    position: int
    job_id: str
    type: str
    model: str | None
    client: str | None
    client_ref: str | None
    submitted: str
    waited_s: Number
    max_wait_s: int
    expires_at: str
    session: str | None
    kind: Literal["job", "call", "session"]
    waiting_for: QueueWaitingFor | None = None


class QueueList(_Open):
    """`GET /v1/queue`: the waiting jobs in order, and the queue's limits."""

    items: list[QueueItem]
    depth: int
    limits: dict[str, Any]
    open_session: "SessionState | None" = Field(
        default=None,
        description="The queue session open now, which holds the lane (its items go "
        "first), as GET /v1/queue/sessions/{id} answers; null when none is open. It is "
        "not a row of `items` and not counted in `depth`.")


class QueueRemoved(_Open):
    """`DELETE /v1/queue/{job_id}`: the job left the queue."""

    job_id: str
    status: Literal["removed", "closed"]
    reason: Literal["operator"]


class VoiceInfo(_Open):
    """One row of `GET /v1/voices`: a voice and where it stands on this server."""

    id: str
    display: str
    kind: str | None
    language: str | None
    narrator_engine: str | None
    backend_supported: bool
    installed: bool
    resident: bool
    orphan: bool | None
    loadable: bool
    reason: str | None
    revision: str | None
    fingerprint: str | None
    source: str | None
    identity_basis: str | None
    memory_bytes_estimate: Number | None
    estimate_basis: str | None
    serving: dict[str, Any] | None = Field(
        description="The server narrator starts for this voice (`[voice.serving]`, Higgs v3 "
        "only): `max_num_seqs`, `mem_fraction`, `context_length` with their notes, and "
        "`stall_guard`, the EFFECTIVE runaway-silence guard: `{enabled, frames, rate, max, "
        "window, env, basis, note}`, where `env` is the exact `HIGGS_STALL_GUARD` value "
        "narrator is started with (`off` when disabled) and `basis` is `default` or "
        "`manifest`.",
    )
    max_chars: int | None
    max_chars_basis: str | None
    pace_basis: str | None
    inherited_from: str | None
    manifest: str | None
    sample_rate: int | None
    takes: int
    needs_reference: bool
    pace: dict[str, Any] | None
    ref: str | None = Field(
        default=None,
        description="The tag this voice follows on its repo (`crucible`); null for an exact-sha pin.",
    )
    latest_revision: str | None = Field(
        default=None,
        description="The commit the tag named at the last explicit check (`POST /v1/voices/updates`, "
        "`crucible voices check-updates`, or a pull); never looked up by this GET.",
    )
    update_available: bool = Field(
        default=False,
        description="A pull would move this voice from `revision` to `latest_revision`.",
    )
    update_checked_at: str | None = Field(
        default=None, description="When the tag was last looked up."
    )
    update_error: str | None = Field(
        default=None,
        description="Why the last look-up failed; the voice stays on the revision it has.",
    )
    sampling: dict[str, Number] | None = Field(
        default=None,
        description="`{temperature, top_p, top_k}` this backend's arm renders take 0 with: the "
        "sampling Crucible writes into narrator's voice document.",
    )
    edge_fade_ms: dict[str, Number] | None = Field(
        default=None,
        description="`{in, out}`: raised-cosine fades, in milliseconds, at each chunk edge on this arm.",
    )
    edges: dict[str, Any] | None = Field(
        default=None,
        description="How this voice's chunks join, what an assembler reads: `pads` (true: the "
        "engine bakes the silence into each chunk and the assembler concatenates; false: it "
        "emits bare speech, and the assembler fades each edge and inserts the gaps), and "
        "`fade_in_ms`, `fade_out_ms`: the engine's numbers, or the `edge_fade_ms` the voice "
        "states instead. Null where this backend has no arm of the voice.",
    )
    chunk_gap: dict[str, Any] | None = Field(
        default=None,
        description="The silence to add after each chunk: `inject_s` (net of the model's own tail), "
        "`target_join_s`, `model_self_tail_s`, optional `reader_sentence_gap_s` and "
        "`model_internal_gap_s`, and `rule`, `method`, `source`, `measured_on`. Null: not "
        "measured (keep the app's default join), never a zero gap.",
    )
    reference_seconds_cap: Number | None = Field(
        default=None,
        description="The most reference-clip audio this arm takes, in seconds. Null: the "
        "manifest states none and the engine's own cap applies (30 s on Higgs v3 and Drama 3).",
    )
    allowed_controls: list[str] | None = Field(
        default=None,
        description="The inline control tokens (`<|group:name|>`) this arm allows; `[]` allows "
        "none. Null: the manifest states none and the engine's own list applies.",
    )
    history_modes: list[str] = Field(
        default_factory=lambda: ["none"],
        description="The render histories a tts job may ask this voice for (`params.history`): "
        "`none` renders every chunk alone; `previous` generates each chunk with its chapter's "
        "previous accepted take (text and audio); `anchor+previous` adds the chapter's first; "
        "`anchor` generates every chunk with the voice's real recordings as its only earlier "
        "takes; `anchor+recent` with those recordings and then the most recent "
        "`history_chunks` accepted takes of its run. Drama 3 voices take all five; a job that "
        "states none renders with `[tts.drama3] history`, default none.",
    )
    anchor: dict[str, Any] | None = Field(
        default=None,
        description="The voice's first (most preferred) stored anchor clip (`crucible voices "
        "set-anchor`): `seconds`, `sha256`, `transcript_preview`. Null: none stored.",
    )
    anchors: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Every stored anchor clip, most preferred first (CRU-88; `set-anchor "
        "--add` appends one), each `{seconds, sha256, transcript_preview}`. `history: anchor` "
        "and `anchor+recent` feed the first `anchors` of them (default 3).",
    )
    anchor_layout: str | None = Field(
        default=None,
        description="Where a Drama 3 voice's anchors go in the prompt (`[voice] "
        "anchor_layout`, `crucible voices anchor-layout`): `history` (the default) as earlier "
        "user/assistant turns ahead of the recent takes; `references` as numbered references "
        "in the system block, the layout a voice finetuned that way trained on. Null: not a "
        "Drama 3 voice.",
    )
    target_chars: int | None = Field(
        default=None,
        description="The chunk length this voice packs toward, in characters "
        "(`[voice.pace] target_chars`); null states none.",
    )
    adapter: str | None = Field(
        default=None,
        description="The Drama 3 LoRA adapter this voice runs, as its sha256's first 12 hex "
        "digits (the `lora-` part of `fingerprint`); null for a voice with none. The same "
        "voice on two machines has the same id and adapter.",
    )
    base_revision: str | None = Field(
        default=None,
        description="The weights this voice runs over: the base's revision under an adapter "
        "(it differs per machine by design: the PC's GPTQ int4, the Mac's pin), else the "
        "voice's own `revision`.",
    )


class ActivityServer(_Open):
    """Who answered `GET /v1/activity`."""

    name: str
    version: str
    api_version: int
    backend: str
    uptime_s: Number


class ActivityHeld(_Open):
    """What keeps the resident subject on the card."""

    fact: str
    who: str
    details: dict[str, Any]


class ActivityResident(_Open):
    """What is on the card."""

    kind: str
    id: str
    since: str
    memory_bytes_estimate: Number | None
    engine_exit_code: int | None
    reference: Any = None
    held_by: ActivityHeld | None
    unclaimed_since: str | None


class SessionTicket(_Open):
    """`POST /v1/queue/sessions`: the session asked for, and where it stands."""

    session_id: str
    status: Literal["queued", "open", "closed"]
    position: int | None
    model: str | None = Field(
        description="The model the session opens with resident: the one it named, or the "
        "one its `max_params_b` chose; null when it named neither (it opens on whatever "
        "is resident)."
    )
    context: int | None = Field(
        description="The context, in tokens, its model was started at, when the session "
        "opened at once on a text model (status `open`); null while queued, where the "
        "`opened` event carries it, and for a session with no text model."
    )


class SessionState(_Open):
    """A queue session: one client's claim on the server for a run of requests. Not a
    TTS stream session."""

    session_id: str
    status: Literal["queued", "open", "closed"]
    act: str
    client: str | None
    model: str | None
    context: int | None = Field(
        description="The context, in tokens, its model was started at: set when it opens "
        "on a text model, and what a client sizes its work to. A session that stated "
        "`context_tokens` gets that figure (never under 2048), or a resident model "
        "already started longer; one that stated none gets the model's default or, when "
        "the card cannot hold that, the most it affords (never under 2048). Null while "
        "queued and for a session with no text model."
    )
    position: int | None
    idle_s: int
    max_wait_s: int
    created: str
    opened_at: str | None
    last_activity: str | None = Field(
        default=None,
        description="When it was last heard from: an item arrived or ran, something of "
        "its was in flight, or its client touched it; a queued one's, when its client last "
        "followed, read or touched it in the line.")
    idle_deadline: str | None
    first_work_deadline: str | None = Field(
        description="When an open session that has sent no work and no touch yet closes "
        f"`unused` ({FIRST_WORK_S} s after it opened, whatever its idle_s); null once it has "
        "sent any or been touched, and while it is queued or closed."
    )
    max_hold_deadline: str | None
    items_run: int
    in_flight: list[dict[str, Any]]
    stream_session: dict[str, Any] | None
    load_job: str | None
    closed_at: str | None
    reason: str | None
    message: str | None
    error: dict[str, Any] | None
    waiting_for: QueueWaitingFor | None = Field(
        default=None,
        description="A queued session's: what holds it back beyond its turn (a held "
        "card, or `session_open`: the open session holding the lane). Absent once open.")


class SessionList(_Open):
    """`GET /v1/queue/sessions`: every queue session open or queued, the open one first
    (it holds the lane), then the queued ones in line order. Closed ones are not listed."""

    sessions: list[SessionState]


class ActivityChatRow(_Open):
    """One chat completion in flight."""

    id: int
    act: str | None
    model: str
    client: str | None
    since: str


class ActivityChat(_Open):
    """Chat completions in flight and the engine's admission limit."""

    in_flight: int
    max_in_flight: int | None
    max_in_flight_basis: str | None
    rows: list[ActivityChatRow]


class ActivitySlot(_Open):
    """The one accelerated lane. `queue_depth` counts the job on the lane (admitted or
    running) plus every job waiting in the server's queue.
    """

    busy: int
    of: int
    queue_depth: int
    accepts_work: bool


class ActivitySlots(_Open):
    """Every lane this server admits work through."""

    accelerated: ActivitySlot


class ActivityJob(_Open):
    """A running or queued job, as `GET /v1/activity` shows it."""

    job_id: str
    type: str
    model: str | None
    status: str
    position: int | None
    progress: Number
    message: str | None
    created: str
    started: str | None
    client: str | None
    cancelling: bool | None = None
    waited_s: Number | None = None
    max_wait_s: int | None = None
    waiting_for: QueueWaitingFor | None = None


class ActivitySettings(_Open):
    """Recent writes through `PUT /v1/settings`."""

    writes: list[dict[str, Any]]


class ActivityCatalog(_Open):
    """Recent removals through `DELETE /v1/catalog/{kind}/{id}`."""

    removals: list[dict[str, Any]]


class Activity(_Open):
    """`GET /v1/activity`: what this server is doing, in one read."""

    server: ActivityServer
    resident: ActivityResident | None
    stopping: dict[str, Any] | None
    warming: str | None
    claim: dict[str, Any] | None
    streaming: dict[str, Any] | None
    chat: ActivityChat
    settings: ActivitySettings
    catalog: ActivityCatalog
    session: SessionState | None
    slots: ActivitySlots
    # CRU-48: what is on the card and what each part is counted at (the side lane's arithmetic):
    # total_bytes, desktop_bytes, room_bytes, counted_bytes, allowance_bytes, unknown, items.
    budget: dict[str, Any] | None = None
    # The deploy hold (POST /v1/server/updating): who took it, for which release, until when.
    updating: dict[str, Any] | None = None
    # Who has marked the GPU in use (GET /v1/gpu has the whole picture).
    gpu_marks: list[dict[str, Any]] | None = None
    running: list[ActivityJob]
    queued: list[ActivityJob]
    accelerator: dict[str, Any] | None = None
    # Processes this server started that no longer belong to it (CRU-42): an engine whose
    # leader died left them running, and they may hold the card. Present only when there are.
    orphans: list[dict[str, Any]] | None = None


class TerminalStates(_Open):
    """The states after which a job or a task never changes again."""

    jobs: list[str]
    tasks: list[str]


class VoiceSourceLabel(_Open):
    """How to name a voice row's `manifest` source to a person, and the tone to show it in."""

    label: str
    tone: Literal["ok", "warn", "floor"]


class ServiceCommand(_Open):
    """A command, typed on the server itself, that runs it as a machine service."""

    command: str
    does: str


class Info(_Open):
    """`GET /v1/info`: who this server is, what it runs on and what it serves."""

    server: dict[str, Any]
    role: str
    managed_by: dict[str, str] | None
    host: dict[str, Any]
    features: list[str] = Field(
        description="What this server's API offers, by name (crucible/features.py; the "
        "list is in docs/API.md under Features). Check for a name rather than comparing "
        "versions. It says the routes exist in this build, not that a job type is enabled "
        "here: `job_types` says that."
    )
    job_types: list[str]
    capabilities: list[dict[str, Any]]
    verbs: dict[str, Any] = Field(
        description="The embed and rerank verbs (crucible/verbfacts.py): per verb its "
        "route, whether this server serves it now (`available`) and with which model "
        "(`registered`, and `reason`), its optional `package` and whether it is "
        "installed here, the `models` a request may name on this backend, and the "
        "per-call `limits`. Each model's own facts (dimensions, templates, token "
        "limits) are its `GET /v1/models` row's `embed` and `rerank`."
    )
    pages_engine: dict[str, Any]
    terminal_states: TerminalStates
    voice_sources: dict[str, VoiceSourceLabel]
    service_commands: list[ServiceCommand]


NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorEnvelope, "description": "Refused by name: nothing has that id."},
}

BUSY_RESPONSES: dict[int | str, dict[str, Any]] = {
    409: {"model": ServerBusy, "description": "The lane or the card is held."},
}

TASK_BUSY_RESPONSES: dict[int | str, dict[str, Any]] = {
    409: {
        "model": ErrorEnvelope,
        "description": (
            "Refused by name: another task is running (`task_busy`), or the task asks "
            "for what is already true (`already_installed`). An install of an env "
            "that is already built is not refused: it turns the type on."
        ),
    },
}
