from __future__ import annotations

import asyncio
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from .. import (
    VERSION,
    catalog,
    manifests,
    measure,
    measurejobs,
    pagecache,
    procmemory,
    relays,
    upstreams,
    verbmodel,
)
from .. import peer as peer_module
from .. import settings as settings_module
from .. import voices as voice_manifests
from ..backend import Backend
from ..capabilitystore import decide_for, write_capability
from ..config import AUTH_NONE, Config, load_config, rewrite_retired
from ..connect import PairingRequests
from ..errors import ApiError, ConfigError
from ..events import SESSION, EventHub
from ..gpumarks import GpuMarks
from ..inflight import InFlight
from ..installonsubmit import InstallOnSubmit
from ..jobs import build_registry, disabled_error
from ..jobs.base import TERMINAL_STATES
from ..jobs.line import WaitingLine
from ..jobs.queue import JobStore
from ..loopwatch import LoopWatch
from ..queuepump import QueuePump
from ..queuesessions import QueueSession, QueueSessions
from ..residency import Residency
from ..sessionqueue import SessionCloser, settle_a_left_sessions_load
from ..settle import Settlement
from ..tasks import TaskStore
from ..tasks.states import TERMINAL_STATES as TASK_TERMINAL_STATES
from ..ttsstream import StreamManager
from ..updating import TaskSteps, UpdateHold
from ..voicecatalog import seed_unresolved
from .context import AppContext, Routers, Services
from .cors import AllowListedOrigins
from .deps import (
    BeforeEveryRequest,
    error_response,
    require_api_version,
    require_auth,
    require_peer_api_version,
    require_peer_auth,
)
from .proxy import PROXY_CONNECT_TIMEOUT, PROXY_KEEPALIVE_EXPIRY, PROXY_READ_TIMEOUT
from .routes import (
    activity,
    anthropic,
    capability,
    decide,
    embed,
    gpu,
    holds,
    info,
    jobs,
    measurements,
    ocr,
    openai,
    pairing,
    peer,
    rerank,
    resolve,
    resumable,
    settings,
    tasks,
    tts_stream,
    update,
    voices,
)
from .routes import catalog as catalog_routes
from .routes import docs as docs_routes
from .routes import (
    events as event_routes,
)
from .routes import playground as playground_routes
from .routes import queue as queue_routes
from .routes import sessions as session_routes
from .routes import updating as updating_routes

ROUTE_MODULES = (
    pairing,
    capability,
    settings,
    info,
    peer,
    catalog_routes,
    activity,
    event_routes,
    session_routes,
    queue_routes,
    holds,
    gpu,
    voices,
    tts_stream,
    jobs,
    playground_routes,
    resumable,
    tasks,
    measurements,
    update,
    updating_routes,
    docs_routes,
    openai,
    anthropic,
    decide,
    embed,
    rerank,
    ocr,
    resolve,
)

UI_DIR = Path(__file__).resolve().parent.parent / "ui"

HTTP_ERROR_CODES = {404: "not_found", 405: "method_not_allowed"}


def _say(line: str) -> None:
    print(f"crucible: {line}", file=sys.stderr)


def _validation_message(request: Request, problems: list[dict[str, Any]]) -> str:
    route = f"{request.method} {request.url.path}"
    if not problems:
        return f"the request to {route} is not valid"
    first = problems[0]
    where = ".".join(first["location"]) or "the request"
    more = len(problems) - 1
    also = "" if more == 0 else f" (and {more} more problem(s), listed in details)"
    return (
        f"the request to {route} is not valid: {where}: {first['message']}{also}"
    )


def _validation_refusal(request: Request, exc: RequestValidationError) -> ApiError:
    problems = [
        {
            "location": [str(part) for part in problem["loc"]],
            "type": problem["type"],
            "message": problem["msg"],
        }
        for problem in exc.errors()
    ]
    return ApiError(
        400,
        "invalid_request",
        _validation_message(request, problems),
        {"problems": problems},
    )


def _http_refusal(exc: StarletteHTTPException) -> ApiError:
    code = HTTP_ERROR_CODES.get(exc.status_code, "http_error")
    return ApiError(exc.status_code, code, str(exc.detail))


class RegistryKeeper:
    def __init__(self, config: Config, backend: Backend, residency: Residency) -> None:
        self._config = config
        self._backend = backend
        self._residency = residency
        self.registry = self._built(config)

    def _built(self, config: Config) -> dict[str, Any]:
        return build_registry(config, self._backend, self._residency)

    def take_up_enabled_types(self, live: Config) -> None:
        try:
            wanted = self._built(live)
        except Exception as exc:
            _say(
                "config.toml turned a job type on, but its plugin could not be "
                f"built: {type(exc).__name__}: {exc}"
            )
            return
        added = sorted(name for name in wanted if name not in self.registry)
        for name in added:
            self.registry[name] = wanted[name]
        if added:
            _say(f"took up newly enabled job type(s) {added}")

    def take_up_installed(self) -> list[str]:
        """After a task installs or turns a type on: the config as the task left it, and
        each type it turned on built and ADDED. Nothing is replaced, so a job running on
        a plugin keeps it, and a task never waits for the card (a flag turned off is
        honoured by the doors at once, `jobs.resolve`)."""
        self._config.adopt(load_config(self._config.home))
        self.take_up_enabled_types(self._config)
        return sorted(self.registry)


class ConfigFollower:
    def __init__(self, config: Config, keeper: RegistryKeeper) -> None:
        self._config = config
        self._keeper = keeper
        self._failed: str | None = None

    def __call__(self) -> None:
        try:
            if self._config.follow_file():
                _say("config.toml moved on disk; the server adopted it")
                self._keeper.take_up_enabled_types(self._config)
        except ConfigError as exc:
            if self._failed != str(exc):
                self._failed = str(exc)
                _say(
                    "config.toml could not be re-read; serving the last good "
                    f"document: {exc}"
                )


def _decider(config: Config, backend: Backend) -> Callable[[str], ApiError]:
    def decide_here(job_type: str) -> ApiError:
        try:
            recorded = write_capability(config, backend, decide_for(config, backend), {})
            config.adopt(load_config(config.home))
            _say("no capability record; decided this card and recorded it")
            if recorded.low_vram_change is not None:
                _say(recorded.low_vram_change)
        except Exception as exc:
            _say(f"could not decide this card: {type(exc).__name__}: {exc}")
        return disabled_error(job_type, config)

    return decide_here


def _model_for_act(act: str, config: Config) -> str | None:
    """The model a session that names only its `act` will run on: the one this server
    registered for that verb (verbmodel.registered), or None for an act that is no verb,
    or a verb this server has nothing registered for - a session waiting on nothing in
    particular holds no model."""
    if act not in verbmodel.ADDRESSED_VERBS:
        return None
    try:
        return verbmodel.registered(act, config)
    except ApiError:
        return None


def _services(
    config: Config,
    backend: Backend,
    residency: Residency,
    keeper: RegistryKeeper,
) -> Services:
    events = EventHub()
    store = JobStore(config, backend, keeper.registry)
    sessions = QueueSessions(lambda: config.max_session_hold_s)
    line = WaitingLine(store, sessions, lambda: residency.resident)
    sessions.when_said(
        lambda event, data: events.publish(SESSION, f"session.{event}", data)
    )
    streams = StreamManager(residency)
    inflight = InFlight()
    # A resident model's footprint is kept only from a residency that served work
    # (crucible/footprints.py): a job on the lane, a call in flight, or a stream open.
    residency.working = lambda: (
        not store.lane_free or len(inflight) > 0 or streams.session is not None
    )
    settings_history = settings_module.History()
    sessions.watch(
        _session_in_flight(store, line, inflight, streams),
        lambda session: _stream_session_of(streams, session),
    )
    settlement = Settlement(
        residency=residency, store=store, sessions=sessions, inflight=inflight,
        waiting_calls=lambda: line.calls_waiting(lambda act: _model_for_act(act, config)),
        kept_together=line.kept_on_card,
    )
    store.attach_settlement(settlement)
    line.when_session_leaves(
        lambda item: settle_a_left_sessions_load(
            item, store=store, residency=residency, settlement=settlement
        )
    )
    def at_rest() -> str | None:
        """Why this server is not at rest for a measuring run, or None: a resident model,
        a job or a call, a queue session, a stream or a call waiting (the baseline is the
        machine, and the peak the model's alone)."""
        if residency.resident is not None:
            return f"{residency.resident.id} is resident"
        if not store.lane_free or store.queue_depth > 0:
            return "a job is running or queued"
        if len(inflight) > 0 or len(line) > 0:
            return "a call is in flight or waiting"
        if sessions.current() is not None or streams.session is not None:
            return "a queue session or a stream is open"
        return None

    def abort_engine_relays() -> None:
        """A guard is ending the resident engine: end the requests Crucible has open to it
        first, so its shutdown does not wait on them (crucible/relays.py)."""
        base_url = getattr(residency.resident, "base_url", None)
        if base_url:
            relays.RELAYS.abort(base_url, "a measuring guard ended the engine")

    task_store = TaskStore(
        config,
        backend,
        take_up=keeper.take_up_installed,
        in_use=lambda subject: catalog_routes.held_on_card(residency, subject),
        env_in_use=lambda spec: catalog_routes.env_holder(residency, store, spec),
        measure_machine=lambda: measure.machine_here(
            name=config.name,
            backend=backend.kind,
            pids=lambda: procmemory.with_children(residency.owned_pids()),
            idle_reason=at_rest,
            on_trip=abort_engine_relays,
            engine_log=lambda: getattr(residency.resident, "log_path", None),
            chat_width=lambda: measure.resident_chat_width(residency.resident_model),
            resident_models=lambda: (
                [] if residency.resident is None else [residency.resident.id]
            ),
        ),
    )
    for owner in (store, residency, inflight, task_store, settings_history):
        owner.events = events
    # One deploy hold for every owner that creates work (crucible/updating.py): an owner
    # left with its own would keep admitting while the deploy believes the server held.
    updating = UpdateHold()
    for owner in (store, inflight, sessions, streams, task_store):
        owner.updating = updating
    return Services(
        events=events,
        sessions=sessions,
        session_closer=SessionCloser(sessions, line, settlement, streams),
        store=store,
        line=line,
        streams=streams,
        inflight=inflight,
        ollama_contexts=upstreams.OllamaContexts(),
        settings_history=settings_history,
        removals=catalog.Removals(),
        peer=peer_module.PeerState(),
        # With [auth] mode = "none" an approval would hand over nothing (the answer's
        # token is null), so there is nothing for an operator to approve.
        pairing_requests=PairingRequests(
            open_pairing=lambda: config.open_pairing or config.auth == AUTH_NONE
        ),
        settlement=settlement,
        tasks=task_store,
        installs=InstallOnSubmit(config, backend, task_store),
        updating=updating,
        gpu=GpuMarks(config.home),
    )


def _session_in_flight(
    store: JobStore, line: WaitingLine, inflight: InFlight, streams: StreamManager
) -> Callable[[QueueSession], list[dict[str, Any]]]:
    """What a queue session has in flight: anything here is presence, so a session
    running a day-long job never goes idle."""

    def in_flight(session: QueueSession) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        live: list[str] = []
        for job_id in session.jobs:
            try:
                job = store.get(job_id)
            except ApiError:
                continue
            if job.status in TERMINAL_STATES:
                continue
            live.append(job_id)
            rows.append({"kind": "job", "id": job.id, "type": job.type,
                         "model": job.model, "status": job.status})
        session.jobs[:] = live
        waiting_on: list[Any] = []
        for task in session.installs:
            if task.state in TASK_TERMINAL_STATES:
                # Its idle_s runs from the install's end, not from the last tick or
                # item before it (an install can take longer than idle_s).
                ended = datetime.fromisoformat(task.finished)
                if session.seen is None or ended > session.seen:
                    session.seen = ended
                continue
            waiting_on.append(task)
            rows.append({"kind": "install", "id": task.id, "type": task.type,
                         "status": task.state})
        session.installs[:] = waiting_on
        for entry in inflight.of_session(session.id):
            rows.append({"kind": "chat", "id": str(entry.id), "model": entry.model,
                         "act": entry.act, "since": entry.since})
        for item in line.items_of(session.id):
            if item.is_call:
                rows.append({"kind": "call", "id": item.job.id, "type": item.job.type,
                             "model": item.job.model, "status": "queued"})
        stream = _stream_session_of(streams, session)
        if stream is not None and stream["in_flight"]:
            rows.append({"kind": "stream_rows", "id": stream["session_id"],
                         "voice": stream["voice"], "rows": stream["in_flight"]})
        return rows

    return in_flight


def _stream_session_of(
    streams: StreamManager, session: QueueSession
) -> dict[str, Any] | None:
    """The TTS stream session open inside this queue session. An open stream with no
    row being said is not activity: its queue session's idle_s still runs out."""
    stream = streams.session
    if stream is None or stream.id not in session.stream_sessions:
        return None
    return {
        "session_id": stream.id,
        "voice": stream.voice,
        "since": stream.opened_at,
        "opened_the_queue_session": session.opened_for_stream == stream.id,
        **stream.progress_report(),
    }


def _attach_queue_pump(app: FastAPI, ctx: AppContext) -> None:
    pump = QueuePump(
        app.state.line, ctx.admission, app.state.inflight, app.state.session_closer
    )
    app.state.inflight.when_closed(pump.wake)
    app.state.store.when_idle(pump.wake)
    app.state.line.when_changed(pump.wake)
    app.state.queue_pump = pump
    # Whether a newer Crucible is out (CRU-37); checked in the background from start.
    from .. import selfupdate

    app.state.selfupdate = selfupdate.SelfUpdate(
        app.state.config.home, port=app.state.config.port
    )


def _proxy_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=PROXY_CONNECT_TIMEOUT,
            read=PROXY_READ_TIMEOUT,
            write=60.0,
            pool=10.0,
        ),
        limits=httpx.Limits(keepalive_expiry=PROXY_KEEPALIVE_EXPIRY),
    )


def _look_up_unresolved_voice_tags(home: Path) -> None:
    def look_up() -> None:
        try:
            for found in seed_unresolved(home):
                _say(
                    f"voice tag {found.hf_repo}@{found.ref}: "
                    + (found.revision or f"not resolved ({found.error})")
                )
        except Exception as exc:
            _say(
                f"could not look up the voices' tags ({type(exc).__name__}: {exc}); "
                "run `crucible voices check-updates`"
            )

    threading.Thread(target=look_up, name="crucible-voice-tags", daemon=True).start()


# The longest the server sleeps between looks for a lapsed lease (POST /v1/holds); it is woken
# when a lease opens, renews or ends, and otherwise sleeps until the next one is due.
LEASE_SWEEP_SECONDS = 30.0


async def _sweep_leases(settlement: Settlement, every: Callable[[], float]) -> None:
    """End leases not renewed in time and settle the card for them, from the event loop through
    asyncio.to_thread: the path every chat's settlement takes (proxy.settle_after_chat). A
    threading.Timer did this for 2.0.44's warm hold and on owens-pc never did."""
    loop = asyncio.get_running_loop()
    woken = asyncio.Event()
    settlement.on_lease = lambda: loop.call_soon_threadsafe(woken.set)
    while True:
        due = settlement.next_lease_due_in()
        wait = every() if due is None else min(every(), due + 0.05)
        try:
            await asyncio.wait_for(woken.wait(), timeout=wait)
        except asyncio.TimeoutError:
            pass
        woken.clear()
        lapsed = settlement.lapsed_leases()
        if not lapsed:
            continue
        who = ", ".join(sorted({lease.client or lease.id for lease in lapsed}))
        try:
            await asyncio.to_thread(
                settlement.settle_quietly, f"the lease of {who} was not renewed"
            )
        except Exception as exc:  # the sweep must outlive any one failure
            _say(f"could not settle after a lapsed lease: {type(exc).__name__}: {exc}")


async def _sweep_gpu(gpu: GpuMarks, every: Callable[[], float]) -> None:
    """The GPU tracker's look at its marks' processes (crucible/gpumarks.py), off the loop."""
    while True:
        await asyncio.sleep(every())
        try:
            await asyncio.to_thread(gpu.sweep)
        except Exception as exc:  # the sweep must outlive any one failure
            _say(f"GPU tracker sweep failed: {type(exc).__name__}: {exc}")


def _lifespan(residency: Residency) -> Callable[[FastAPI], Any]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store: JobStore = app.state.store
        events: EventHub = app.state.events
        events.bind(asyncio.get_running_loop())
        watch = LoopWatch(asyncio.get_running_loop())
        watch.start()
        app.state.started_at = time.monotonic()
        store.restore()
        residency.start_reclaiming()
        file_cache = pagecache.CacheWatcher(app.state.config.home)
        file_cache.start()
        store.start()
        app.state.queue_pump.start()
        app.state.selfupdate.start()
        if app.state.config.enable_tts:
            _look_up_unresolved_voice_tags(app.state.config.home)
        app.state.http = _proxy_client()
        lease_sweep = asyncio.create_task(
            _sweep_leases(
                app.state.settlement,
                lambda: getattr(app.state, "lease_sweep_seconds", LEASE_SWEEP_SECONDS),
            ),
            name="crucible-lease-sweep",
        )
        gpu_sweep = asyncio.create_task(
            _sweep_gpu(app.state.gpu, lambda: app.state.config.gpu_check_s),
            name="crucible-gpu-sweep",
        )
        try:
            yield
        finally:
            lease_sweep.cancel()
            gpu_sweep.cancel()
            app.state.selfupdate.stop()
            file_cache.stop()
            watch.stop()
            events.stop("the server is shutting down")
            await app.state.tasks.stop()
            await app.state.queue_pump.stop()
            await store.stop()
            await app.state.http.aclose()
            await asyncio.to_thread(app.state.streams.shutdown)
            await asyncio.to_thread(residency.shutdown)

    return lifespan


def _answer_refusals(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc, exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(_http_refusal(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_response(_validation_refusal(request, exc))


def _routers() -> Routers:
    behind_the_token = [Depends(require_auth), Depends(require_api_version)]
    return Routers(
        public=APIRouter(prefix="/v1"),
        private=APIRouter(prefix="/v1", dependencies=behind_the_token),
        openai=APIRouter(prefix="/openai/v1", dependencies=behind_the_token),
        anthropic=APIRouter(prefix="/anthropic/v1", dependencies=behind_the_token),
        peer=APIRouter(
            prefix="/v1/peer",
            dependencies=[Depends(require_peer_auth), Depends(require_peer_api_version)],
        ),
    )


def _mount_routes(app: FastAPI, ctx: AppContext) -> None:
    routers = _routers()
    for module in ROUTE_MODULES:
        module.register(routers, ctx)
    for router in (
        routers.public, routers.private, routers.openai, routers.anthropic, routers.peer
    ):
        app.include_router(router)


def _mount_operator_page(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    async def operator_page(request: Request) -> Response:
        index = UI_DIR / "index.html"
        if not index.is_file():
            raise ApiError(
                503,
                "ui_missing",
                f"this build has no operator page: {index} is not there. The "
                "page ships as package data (`crucible/ui/`); a wheel built "
                "without it serves the API and nothing else",
            )
        query = request.url.query
        return RedirectResponse("/ui/" + ("?" + query if query else ""), status_code=307)

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")


def create_app(config: Config, backend: Backend) -> FastAPI:
    # A config.toml from before 2026-10-25 may still name the retired capability classes
    # (classnames.RETIRED_CLASSES); load dropped them, and the starting server writes the
    # file back once without them.
    rewrite_retired(config)
    # Before anything reads a model's block: a block with forms is read as the form this
    # card takes (docs/FITS-AND-THE-CARD.md section 8).
    manifests.use_host(config, backend)
    manifests.use_measured_terms(
        lambda model, kind, form, terms: measure.terms_for(config.home, model, kind, form, terms)
    )
    # A voice engine measured on this machine at more than its voices state (CRU-34).
    voice_manifests.use_measured_engine(
        lambda engine: measurejobs.engine_bytes(
            config.home, engine, unified=backend.kind == "mlx-darwin"
        )
    )
    residency = Residency(config)
    keeper = RegistryKeeper(config, backend, residency)
    app = FastAPI(
        title="Crucible",
        version=VERSION,
        lifespan=_lifespan(residency),
        docs_url=None,
        redoc_url=None,
        # Served beside the reference at /docs (crucible/api/routes/docs.py).
        openapi_url="/v1/openapi.json",
    )
    app.state.config = config
    app.state.backend = backend
    app.state.residency = residency
    app.state.bind_host = config.host
    app.state.bind_port = config.port
    # Set by api/serving.py when `crucible serve` runs this app; a restart asked of the
    # server (crucible/selfrestart.py) stops it through this and sets restart_asked.
    app.state.uvicorn_server = None
    app.state.restart_asked = False
    # Added first, so it runs INSIDE the config follower: the allow-list it reads is
    # the file as just re-read.
    app.add_middleware(AllowListedOrigins, config=config)
    app.add_middleware(BeforeEveryRequest, step=ConfigFollower(config, keeper))
    # A running task's own steps pass an update's hold; nothing else does (CRU-45).
    app.add_middleware(
        TaskSteps,
        running_key=lambda: (
            None if getattr(app.state, "tasks", None) is None else app.state.tasks.running_key()
        ),
    )
    _services(config, backend, residency, keeper).publish(app)
    Path(config.jobs_dir).mkdir(parents=True, exist_ok=True)
    Path(config.uploads_dir).mkdir(parents=True, exist_ok=True)
    _answer_refusals(app)
    ctx = AppContext(
        app=app,
        config=config,
        backend=backend,
        residency=residency,
        decide_here=_decider(config, backend),
    )
    _attach_queue_pump(app, ctx)
    _mount_routes(app, ctx)
    _mount_operator_page(app)
    return app
