from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..jobs.line import DEFAULT_MAX_WAIT_S, MAX_MAX_WAIT_S, MIN_MAX_WAIT_S
from ..queuerequest import QueueChoice, queue_field
from ..queuesessions import DEFAULT_IDLE_S, MAX_IDLE_S, MIN_IDLE_S, STREAM_IDLE_S
from ..tasks import TASK_TYPES


class ArtifactRef(BaseModel):
    """An artifact of a previous job on this server, taken as an input."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    name: str


class JobInput(BaseModel):
    """One named input: an uploaded blob, inline base64 bytes, or a previous job's
    artifact.
    """

    model_config = ConfigDict(extra="forbid")

    blob_id: str | None = None
    inline_base64: str | None = None
    artifact: ArtifactRef | None = None

    @model_validator(mode="after")
    def exactly_one_source(self) -> "JobInput":
        given = [name for name, value in
                 (("blob_id", self.blob_id), ("inline_base64", self.inline_base64),
                  ("artifact", self.artifact))
                 if value is not None]
        if len(given) != 1:
            raise ValueError(
                "each input needs exactly one of blob_id, inline_base64 or "
                f"artifact, got {given if given else 'neither'}"
            )
        return self


class JobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    model: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, JobInput] = Field(default_factory=dict)
    client_ref: str | None = Field(
        default=None,
        max_length=200,
        pattern=r"^[^\x00-\x1f\x7f]+$",
        description="The client's own name for this work, echoed on the job record "
        "and never read by the server.",
    )
    hold: bool = Field(
        default=False,
        description="Hold the job from creation, as `POST /v1/jobs/{id}/hold` would, "
        "so its artifacts outlive being fetched.",
    )
    queue: QueueChoice = queue_field(
        "Left out, a busy lane queues the job: it waits (status `queued`) "
        "up to an hour, or up to a day as an item of the open queue session. "
        "`{\"max_wait_s\": N}` changes the wait; `false` refuses at once with "
        "`409 server_busy` instead of waiting.",
    )


class StreamOpen(BaseModel):
    """`POST /v1/tts/stream`: the voice and language of a streaming session; neither has
    a default.
    """

    model_config = ConfigDict(extra="forbid")

    voice: str = Field(min_length=1)
    language: str = Field(min_length=1)
    idle_s: int = Field(
        default=STREAM_IDLE_S,
        ge=MIN_IDLE_S,
        le=MAX_IDLE_S,
        description="When the client holds no queue session, the stream opens one for "
        "itself with this idle_s: no row being said, no op and no touch for this long "
        "closes the session and the stream with it. Ignored inside the client's own "
        "session.",
    )
    queue: QueueChoice = queue_field(
        "Left out, the stream's queue session waits in the line to open, up "
        "to an hour; `{\"max_wait_s\": N}` changes the wait. `false`: refuse "
        "(`session_open`, `server_busy`) rather than wait when the server is not free "
        "now.",
    )
    # CRU-90, Owen 2026-12-16 ("extension gets one anchor and no history. it needs speed,
    # not quality"): a Drama 3 stream's history and anchors, speed-first defaults.
    history: Literal["none", "previous", "anchor+previous", "anchor",
                     "anchor+recent"] | None = Field(
        default=None,
        description="Drama 3 (CRU-90): `anchor` generates every row with the voice's first "
        "`anchors` stored anchor recordings as its only earlier takes; `none` renders each "
        "row alone. Left out: `anchor` when the voice stores an anchor, else `none`. A "
        "stream keeps no accepted takes, so `previous`, `anchor+previous` and "
        "`anchor+recent` are refused `history_with_stream`; history `anchor` on a voice "
        "with no stored anchor is refused `anchor_missing`. The book render's "
        "`[tts.drama3]` settings don't apply to a stream. Another engine's voice takes "
        "only `none` (`option_unsupported`).",
    )
    anchors: int | Literal["all"] | None = Field(
        default=None,
        description="Drama 3 with history `anchor` (CRU-90): how many of the voice's stored "
        "anchors every row is fed, in manifest order (first = most preferred), 0 or more, "
        "or `all`; more than the voice has uses what it has. Left out: 1 (speed first). "
        "`anchor` needs 1 or more. Another engine's voice refuses it "
        "(`option_unsupported`). The open answer's `render_options` says what was used.",
    )

    @field_validator("anchors")
    @classmethod
    def anchors_in_range(cls, value: Any) -> Any:
        from ..drama3options import check_anchors
        return None if value is None else check_anchors(value)


class TaskCreate(BaseModel):
    """`POST /v1/tasks`: one operator task. `type` decides which fields are required and
    which are refused.
    """

    model_config = ConfigDict(extra="forbid")

    type: str
    kind: str | None = None
    id: str | None = None
    job_type: str | None = None
    narrator_engine: str | None = None
    module: dict[str, Any] | None = None
    target: str | None = None
    scope: dict[str, Any] | None = None
    model: str | None = None
    form: str | None = None
    context: int | None = Field(default=None, strict=True, ge=1)
    cap_bytes: int | None = Field(default=None, strict=True, ge=1)
    free_floor: float | None = Field(default=None, gt=0, lt=1)
    hard_cap_bytes: int | None = Field(default=None, strict=True, ge=1)
    single: bool | None = None
    confirm: bool | None = None
    speed: bool | None = None
    consent: bool | None = None
    download: bool | None = None
    # A climb over just these model ids (CRU-31: measuring one model it may download).
    only: list[str] | None = None
    margin: float | None = Field(default=None, ge=0, lt=1)

    FIELDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "pull": ("kind", "id"),
        "install": ("job_type", "narrator_engine"),
        "module": ("module",),
        "engine": ("target",),
        "engine-restart": (),
        "repair": ("scope",),
        "measure": (
            "model", "form", "context", "cap_bytes", "free_floor", "hard_cap_bytes", "single",
            "confirm",
            "speed", "kind",
        ),
        "measure-climb": (
            "consent", "margin", "speed", "cap_bytes", "free_floor", "kind", "download", "only",
        ),
    }
    REQUIRED: ClassVar[dict[str, tuple[str, ...]]] = {
        "pull": ("kind", "id"),
        "install": ("job_type",),
        "module": ("module",),
        "engine": ("target",),
        "engine-restart": (),
        "repair": (),
        "measure": ("model",),
        "measure-climb": ("consent",),
    }

    @model_validator(mode="after")
    def the_type_carries_what_it_needs(self) -> "TaskCreate":
        if self.type not in TASK_TYPES:
            raise ValueError(
                f"type must be one of {list(TASK_TYPES)}, got {self.type!r}"
            )
        mine = self.FIELDS[self.type]
        for name in self.REQUIRED[self.type]:
            if getattr(self, name) is None:
                raise ValueError(f"a {self.type} task needs {name!r}")
        theirs = [
            name
            for group in self.FIELDS.values()
            for name in group
            if name not in mine and getattr(self, name) is not None
        ]
        if theirs:
            raise ValueError(
                f"a {self.type} task takes {list(mine)}; it was also sent "
                f"{sorted(theirs)}, which belong to another task type"
            )
        return self

    def request(self) -> dict[str, Any]:
        return {
            "type": self.type,
            **{name: getattr(self, name) for name in self.FIELDS[self.type]},
        }


class SessionOpen(BaseModel):
    """`POST /v1/queue/sessions`: ask for the server for a run of requests. `act` has no
    default."""

    model_config = ConfigDict(extra="forbid")

    act: str = Field(
        min_length=1,
        description="Your label for the run, shown on the bench: one lowercase word "
        "(letters, digits, hyphens; at most 32). Anything else is `invalid_act`.",
    )
    verb: str | None = Field(
        default=None,
        description="Which verb's model the session opens with when it names no "
        "`model`, as a chat's `verb` is: this server's registered model for the verb, "
        "capped by `max_params_b`. Beside a `model`, that model is held to the verb's "
        "rules. Absent: the `act` when it names a sized verb (as before 2.0.32), else "
        "`generate` when `max_params_b` is sent, else no particular model.",
    )
    model: str | None = Field(
        default=None,
        description="A model, or a TTS voice (GET /v1/voices), to have resident when the "
        "session opens; it is loaded for the session (a load-model or load-voice job "
        "attributed to it) when it is not. A voice takes no `verb`, `max_params_b` or "
        "`context_tokens` (`not_a_text_model`).",
    )
    max_params_b: float | None = Field(
        default=None,
        gt=0,
        description="In place of `model`: open with the model this server registered "
        "for `verb`, capped at this many billions of parameters (docs/VERB-SIZING.md rule "
        "8). This server's own pick for the verb is kept when it is at or below the "
        "ceiling, and a pick above it is replaced by the biggest that fits this card at "
        "or below it; the ticket's `model` names the one chosen. Refused for an `act` "
        "with no size goal (`verb_not_sized`), beside a `model` (`model_with_ceiling`), "
        "and when nothing fits (`nothing_fits_ceiling`).",
    )
    context_tokens: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="The context, in tokens, the session's work measured: what its "
        "largest request needs, prompt and answer together. A model loaded for the "
        "session starts at this (at least 2048), not at its default, so a smaller "
        "context leaves the card room for more requests in flight; a resident model "
        "started at this or more is kept, and one started at less is loaded again. The "
        "session's `context` says what it got. A card that cannot give this much ends "
        "the session `insufficient_kv_cache`, naming it; above this host's ceiling, "
        "`context_over_limit`. Needs a `model`, `verb` or `max_params_b` "
        "(`context_without_model`).",
    )
    idle_s: int = Field(
        default=DEFAULT_IDLE_S,
        ge=MIN_IDLE_S,
        le=MAX_IDLE_S,
        description="Close the session after this long with nothing in flight, no item "
        "and no touch. A running job or an answer in flight always counts as activity.",
    )
    max_wait_s: int = Field(
        default=DEFAULT_MAX_WAIT_S,
        ge=MIN_MAX_WAIT_S,
        le=MAX_MAX_WAIT_S,
        description="How long it may wait in the line to open before it is removed "
        "`expired`.",
    )


class StreamOp(BaseModel):
    """`POST /v1/tts/stream/{id}`: one op. `say` needs `id`, `text` and `take` (no
    default); `cancel` needs `id`; `cancel_all` and `close` take nothing.
    """

    model_config = ConfigDict(extra="forbid")

    op: str
    id: str | None = None
    text: str | None = None
    take: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def the_op_carries_what_it_needs(self) -> "StreamOp":
        allowed = ("say", "cancel", "cancel_all", "close")
        if self.op not in allowed:
            raise ValueError(f"op must be one of {list(allowed)}, got {self.op!r}")
        if self.op == "say":
            if not (self.id or "").strip():
                raise ValueError("say needs an id; it is how every frame names its row")
            if not (self.text or "").strip():
                raise ValueError(
                    "say needs text that is not blank; narrator refuses an empty "
                    "generate with a whole-request error, which would end the batch"
                )
            if self.take is None:
                raise ValueError("say needs a take; there is no default on the wire")
        elif self.op == "cancel":
            if not (self.id or "").strip():
                raise ValueError("cancel needs the id of the row to cancel")
        else:
            if self.id is not None or self.text is not None or self.take is not None:
                raise ValueError(f"{self.op} takes no id, text or take")
        return self
