from __future__ import annotations

import asyncio
import secrets
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .. import (
    catalog,
    hosttools,
    jobenv,
    jobflags,
    manifests,
    measure,
    pagecache,
    removedmodels,
    repair,
    tasks,
    voicecatalog,
)
from ..backend import Backend
from ..clock import utcnow
from ..config import Config, load_config
from ..engines import llama_server
from ..engines.base import int_flag
from ..errors import ApiError
from ..events import TASK, EventHub
from ..updating import UpdateHold
from ..weights import PullCancelled, WeightsError
from . import hostdoor, runner
from .modulefit import ModuleFit, Unfit, enables, unmet_row
from .states import (
    CANCELLED,
    DONE,
    FAILED,
    HISTORY,
    TERMINAL_STATES,
    Task,
    TaskCancelled,
    TaskFailedByHost,
)
from .validate import (
    ModuleEntry,
    install_label,
    validate_module,
    validate_request,
)

# Task types whose work writes files (an env, weights) a WSL guest then holds in cache.
WRITES_FILES = frozenset({"pull", "install", "module", "repair"})

ALREADY_TRUE = (
    "A module or an install says what must be true, so what is already true is "
    "skipped rather than refused"
)


@dataclass(frozen=True)
class Outcome:
    """What one module entry left on this server: `present` when what it asks for is
    there now (installed by it or already), `built` when it built an env, and the `unmet`
    rows it adds when it is not."""

    present: bool
    built: bool = False
    unmet: tuple[dict[str, str], ...] = ()


class TaskStore:

    def __init__(
        self,
        config: Config,
        backend: Backend,
        *,
        take_up: Callable[[], list[str]],
        in_use: Callable[[catalog.Subject], dict[str, Any] | None] | None = None,
        env_in_use: Callable[[jobenv.EnvSpec], str | None] | None = None,
        measure_machine: Callable[[], measure.Machine] | None = None,
    ) -> None:
        self._config = config
        self._backend = backend
        self._take_up = take_up
        self._in_use = in_use
        self._env_in_use = env_in_use
        # This machine as a measuring run reads it (crucible/measure.py); None where the
        # server was built without one, and a measure task is then refused.
        self._measure_machine = measure_machine
        self._tasks: dict[str, Task] = {}
        self._order: list[str] = []
        self._running_id: str | None = None
        self._runner: asyncio.Task[None] | None = None
        self._subscribers: dict[str, list[asyncio.Event]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self.events = EventHub()
        # The deploy's hold (crucible/updating.py); the app hands every work owner the same one.
        self.updating = UpdateHold()

    async def stop(self) -> None:
        runner_task, self._runner = self._runner, None
        if runner_task is None:
            return
        running = self.running
        if running is not None:
            self._request_cancel(running)
        runner_task.cancel()
        try:
            await runner_task
        except asyncio.CancelledError:
            pass

    @property
    def running(self) -> Task | None:
        return None if self._running_id is None else self._tasks[self._running_id]

    def get(self, task_id: str) -> Task:
        task = self._tasks.get(task_id)
        if task is None:
            raise ApiError(
                404,
                "unknown_task",
                f"no task {task_id} on this server. Tasks are held in memory and "
                f"the last {HISTORY} are kept, so this one may have finished "
                "before a restart or been pushed out by newer ones",
            )
        return task

    def recent(self) -> list[Task]:
        return [self._tasks[task_id] for task_id in reversed(self._order)]

    def refuse_if_busy(self) -> None:
        running = self.running
        if running is None:
            return
        raise ApiError(
            409,
            "task_busy",
            f"this server is already running task {running.id} ({running.type}), "
            f"started {running.started}. One operator task at a time: they write "
            "to the same config and the same weights tree, and two at once would "
            "be two answers about what is installed. Watch "
            f"GET /v1/tasks/{running.id}/events for its end",
            {"task_id": running.id, "type": running.type, "since": running.started},
        )

    def submit(self, request: dict[str, Any]) -> Task:
        """Start a task. What holds the card does not stop one: an install builds an env
        (disk, network, CPU) and ends in the additive take-up (`_reload_step`), which
        adds the types it turned on and replaces no plugin a job is running on, so it
        runs beside whatever the card is doing (Victoria's laptop, 2026-10-11: B-Sides'
        module was refused `server_busy` for as long as her albums rendered)."""
        validate_request(self._config, self._backend, request)
        self.updating.refuse_if_holding(f"a {request['type']} task")
        self.refuse_if_busy()
        if request["type"] == "measure":
            self._gate_measure(request)
        if request["type"] == "measure-climb":
            self._gate_measure_climb()

        now = utcnow()
        task = Task(
            id=uuid.uuid4().hex,
            type=request["type"],
            request=request,
            created=now,
            started=now,
            door_key=secrets.token_hex(16),
        )
        self._tasks[task.id] = task
        self._order.append(task.id)
        self._prune()
        self._running_id = task.id
        self._loop = asyncio.get_running_loop()
        self._runner = self._loop.create_task(
            self._run(task), name=f"crucible-task-{task.id}"
        )
        return task

    def running_key(self) -> str | None:
        """The running task's door key (updating.TaskSteps); None when none runs."""
        running = self.running
        return None if running is None or running.finished is not None else running.door_key

    def _own_door(self, task: Task) -> Any:
        """The connection a task's own steps take to this server, carrying its key (CRU-45)."""
        from ..client.connection import Connection
        from ..updating import TASK_KEY_HEADER

        return Connection(
            url=f"http://127.0.0.1:{self._config.port}",
            token=self._config.token or None,
            name=None,
            source="loopback",
            headers=((TASK_KEY_HEADER, task.door_key),),
        )

    def _prune(self) -> None:
        while len(self._order) > HISTORY:
            oldest = self._order[0]
            if self._tasks[oldest].state not in TERMINAL_STATES:
                raise RuntimeError(
                    f"task {oldest} is {self._tasks[oldest].state} and would be "
                    "pruned; the history must never drop a live task"
                )
            self._order.pop(0)
            self._tasks.pop(oldest, None)
            self._subscribers.pop(oldest, None)

    def cancel(self, task: Task) -> str:
        if task.state in TERMINAL_STATES:
            raise ApiError(
                409,
                "not_running",
                f"task {task.id} is already {task.state}; there is nothing to "
                "cancel",
                {"task_id": task.id, "state": task.state},
            )
        self._request_cancel(task)
        return "cancelling"

    def _request_cancel(self, task: Task) -> None:
        task.cancel_requested = True
        process = task.process
        if process is not None and process.poll() is None:
            process.terminate()

    def append_event(self, task: Task, kind: str, data: dict[str, Any]) -> None:
        task.events.append(
            {"id": len(task.events) + 1, "event": kind, "data": data}
        )
        for waiter in self._subscribers.get(task.id, []):
            waiter.set()
        self._publish(task, kind, data)

    def _publish(self, task: Task, kind: str, data: dict[str, Any]) -> None:
        """Tell the server-wide stream: `task.running`, `task.step`, `task.progress`
        (throttled) and, from `_finish`, `task.<state>` (docs/EVENTS.md)."""
        if kind == "started":
            self.events.publish(TASK, f"task.{task.state}", task.to_dict())
        elif kind == "step":
            self.events.publish(TASK, "task.step", {"task_id": task.id, **data})
        elif kind == "progress":
            self.events.publish_throttled(
                TASK, "task.progress", f"task:{task.id}", {"task_id": task.id, **data}
            )

    def _publish_end(self, task: Task) -> None:
        self.events.forget(f"task:{task.id}")
        self.events.publish(TASK, f"task.{task.state}", task.to_dict())

    def subscribe(self, task: Task) -> asyncio.Event:
        waiter = asyncio.Event()
        self._subscribers.setdefault(task.id, []).append(waiter)
        return waiter

    def unsubscribe(self, task: Task, waiter: asyncio.Event) -> None:
        waiters = self._subscribers.get(task.id)
        if waiters is None:
            return
        if waiter in waiters:
            waiters.remove(waiter)
        if not waiters:
            self._subscribers.pop(task.id, None)

    def _from_thread(self, task: Task, kind: str, data: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(self.append_event, task, kind, data)

    def _emitter(self, task: Task) -> runner.Emit:
        return lambda kind, data: self._from_thread(task, kind, data)

    def _step(self, task: Task, name: str, index: int, total: int, **extra: Any) -> None:
        self.append_event(
            task, "step", {"name": name, "index": index, "total": total, **extra}
        )

    def _skip(self, task: Task, reason: str) -> None:
        self.append_event(task, "skipped", {"reason": reason})

    def _runs(self) -> dict[str, Callable[[Task], Awaitable[None]]]:
        return {
            "pull": self._run_pull,
            "install": self._run_install,
            "engine": self._run_engine,
            "engine-restart": self._run_engine_restart,
            "module": self._run_module,
            "repair": self._run_repair,
            "measure": self._run_measure,
            "measure-climb": self._run_measure_climb,
        }

    async def _run(self, task: Task) -> None:
        try:
            self.append_event(task, "started", {"type": task.type})
            await self._runs()[task.type](task)
        except (TaskCancelled, PullCancelled):
            self._finish(task, CANCELLED, None)
        except TaskFailedByHost:
            self._finish(task, FAILED, None)
        except ApiError as exc:
            self._finish(task, FAILED, {"code": exc.code, "message": exc.message})
        except asyncio.CancelledError:
            self._finish(task, CANCELLED, None)
            raise
        except Exception as exc:
            self._finish(
                task,
                FAILED,
                {"code": "task_failed", "message": f"{type(exc).__name__}: {exc}"},
            )
        else:
            self._finish(task, DONE, None)
        if task.type in WRITES_FILES:
            await self._give_back_cache(task)

    async def _give_back_cache(self, task: Task) -> None:
        """Under WSL, the file cache an install or a download left is handed back to
        Windows once the task has ended, whichever way (crucible/pagecache.py)."""
        said = await asyncio.to_thread(pagecache.release_after_install, self._config.home)
        if said is not None:
            print(f"crucible: task {task.id} ({task.type}): {said}", file=sys.stderr)

    def _finish(
        self, task: Task, state: str, error: dict[str, str] | None
    ) -> None:
        task.state = state
        task.finished = utcnow()
        task.error = error
        task.process = None
        self._running_id = None
        if state == DONE:
            self.append_event(task, "done", {"unmet": task.unmet})
        elif state == FAILED:
            if error is not None:
                self.append_event(task, "failed", error)
        else:
            self.append_event(task, "cancelled", {})
        self._publish_end(task)

    def _measure_plan(self, request: dict[str, Any]) -> tuple[measure.Plan, Any]:
        """The model, form and context a measure task loads, and the block it loads: the
        card's own arithmetic for what that needs (the manifest's terms at that context,
        else its estimate)."""
        kind = self._backend.kind
        manifest = manifests.load_manifest(request["model"])
        spec = manifest.spec(kind, request.get("form"), host=manifests.host_fit(kind))
        # A climb starts at its small context; one load (`single`) at the one asked for.
        context = request.get("context") or (
            manifest.context_for(kind) if request.get("single") else measure.SMALL_CONTEXT
        )
        need = (
            spec.memory_bytes_estimate
            if spec.memory is None
            else spec.memory.bytes_for(context=context, concurrency=1)
        )
        return measure.Plan(manifest.id, kind, spec.form, context, need), spec

    def _gate_measure(self, request: dict[str, Any]) -> None:
        if self._measure_machine is None:
            raise ApiError(
                503, "measure_unavailable", "this server was started without a way to read "
                "its machine, so it cannot measure a model"
            )
        machine = self._measure_machine()
        if request.get("kind") not in (None, "llm"):
            measure.refuse_unless_idle(machine)
            return
        plan, _ = self._measure_plan(request)
        measure.refuse_unless_idle(machine)
        measure.refuse_unless_it_fits(plan, machine)

    def _engine_build(self, spec: Any) -> str:
        from ..jobs.llm import llm_engine_status

        build = llm_engine_status(self._config, self._backend, spec.engine).detail
        if spec.engine == "llama-server":
            tool = hosttools.llama_server_build()
            if tool is not None:
                build = f"llama.cpp {tool.version}; {build}"
        return build

    def _gate_measure_climb(self) -> None:
        if self._measure_machine is None:
            raise ApiError(
                503, "measure_unavailable", "this server was started without a way to read "
                "its machine, so it cannot measure a model"
            )
        measure.refuse_unless_idle(self._measure_machine())

    def _climb_candidates(self) -> list[Any]:
        from .. import measureclimb, weights

        return measureclimb.candidates(
            self._backend.kind,
            lambda manifest, spec: weights.installed(self._config, manifest, spec) is not None,
        )

    async def _run_measure_climb(self, task: Task) -> None:
        """Measure this machine (CRU-27): the installed models, ranked by computed need,
        climbed from the largest the arithmetic says fits (crucible/measureclimb.py). Each step
        is one measuring run at the model's served context. A cancel ends the step in hand the
        way a measure's cancel does (unloaded, nothing SIGKILLed) and keeps every result."""
        from .. import VERSION, measureclimb

        assert self._measure_machine is not None
        if task.request.get("kind") not in (None, "llm"):
            await self._run_kind_climb(task)
            return
        kind = self._backend.kind
        machine = self._measure_machine()
        door = measure.HttpDoor(
            self._own_door(task)
        )
        # With "download what's needed" ticked (CRU-31), a model not here is climbed too: it
        # is pulled when the climb reaches it, never before.
        download = task.request.get("download") is True
        ordered = [c for c in self._climb_candidates() if c.climbable_with(download)]
        only = task.request.get("only")
        if only:
            ordered = [c for c in ordered if c.model in only]
        if not ordered:
            raise ApiError(409, "nothing_to_measure", "no model is installed for this backend")
        free = machine.free_bytes()
        margin = task.request.get("margin")
        margin = measureclimb.DEFAULT_MARGIN if margin is None else float(margin)
        start = measureclimb.start_index(ordered, free)
        plan_loads = measureclimb.estimate(ordered, start)["loads"]
        speed = task.request.get("speed") is not False
        limits = {name: task.request.get(name) for name in ("cap_bytes", "free_floor")}
        done = 0

        def measure_one(candidate: Any) -> Any:
            nonlocal done
            done += 1
            label = candidate.model + (f" ({candidate.form})" if candidate.form else "")
            self._from_thread(task, "step", {
                "name": f"measure {label} at {candidate.context:,} tokens",
                "index": min(done, plan_loads), "total": plan_loads,
            })
            if task.cancel_requested:
                raise measure.Cancelled("the climb was cancelled")
            manifest = manifests.load_manifest(candidate.model)
            spec = manifest.spec(kind, candidate.form)
            if not candidate.installed:
                self._pull_for_climb(task, manifest, spec, label, candidate.download_bytes,
                                     min(done, plan_loads), plan_loads)
            plan = measure.Plan(
                manifest.id, kind, spec.form, candidate.context, candidate.need_bytes
            )
            measure._wait_until_idle(machine, 60.0)
            try:
                found = measure.run(
                    plan, machine, door, home=self._config.home, engine=spec.engine,
                    engine_build=self._engine_build(spec), launch_flags=spec.engine_args,
                    crucible_version=VERSION, weights=measure.weights_identity(spec),
                    speed=speed, cancelled=lambda: task.cancel_requested,
                    step=lambda text: self._from_thread(task, "step", {
                        "name": f"{label}: {text}", "index": min(done, plan_loads),
                        "total": plan_loads,
                    }),
                    **limits,
                )
            except measure.Cancelled:
                raise
            except ApiError as exc:
                if exc.code in measure.DOES_NOT_FIT_CODES:
                    return measureclimb.Step(
                        candidate.model, candidate.form, candidate.context,
                        measureclimb.REFUSED, None, exc.message,
                    )
                return measureclimb.Step(
                    candidate.model, candidate.form, candidate.context, measureclimb.FAILED,
                    None, f"{exc.code}: {exc.message}",
                )
            except Exception as exc:  # a run that failed is a step, the climb stops on it
                return measureclimb.Step(
                    candidate.model, candidate.form, candidate.context, measureclimb.FAILED,
                    None, f"{type(exc).__name__}: {exc}",
                )
            if isinstance(found, measure.Limit):
                return measureclimb.Step(
                    candidate.model, candidate.form, candidate.context,
                    measureclimb.DOES_NOT_FIT, found.observed_bytes, found.message,
                )
            return measureclimb.Step(
                candidate.model, candidate.form, candidate.context, measureclimb.FITS,
                found.total_bytes, None,
            )

        steps: list[Any] = []

        def taking(candidate: Any) -> Any:
            step = measure_one(candidate)
            steps.append(step)
            return step

        stopped: str | None = None
        try:
            await asyncio.to_thread(
                measureclimb.climb, ordered, start, taking, free_bytes=free, margin=margin,
                said=lambda text: self._from_thread(task, "step", {
                    "name": text, "index": min(done, plan_loads), "total": plan_loads,
                }),
            )
        except measure.Cancelled:
            stopped = "stopped by the person; every result before it is kept"
        record = measureclimb.keep_climb(
            self._config.home, kind, steps, margin=margin, free_bytes=free, stopped=stopped,
        )
        task.result = record
        if stopped is not None:
            raise TaskCancelled(f"task {task.id} was cancelled")

    async def _run_measure_kind(self, task: Task) -> None:
        """A voice, music or image model (CRU-28, crucible/measurejobs.py): its load job and
        one representative job at each of two sizes, the guards on throughout."""
        from .. import VERSION, measurejobs

        assert self._measure_machine is not None
        machine = self._measure_machine()
        door = measurejobs.JobDoor(
            self._own_door(task)
        )
        stages = 0

        def step(text: str) -> None:
            nonlocal stages
            stages += 1
            self._from_thread(task, "step", {"name": text, "index": min(stages, 6), "total": 6})

        if task.request["kind"] == measurejobs.ALLOWANCE_KIND:
            # The per-process allowance (CRU-48): an empty GPU worker, nothing loaded.
            task.result = await asyncio.to_thread(
                measurejobs.measure_allowance, machine, home=self._config.home,
                backend=self._backend.kind, crucible_version=VERSION, step=step,
            )
            return
        try:
            task.result = await asyncio.to_thread(
                measurejobs.run, task.request["kind"], task.request["model"], machine, door,
                home=self._config.home, backend=self._backend.kind, crucible_version=VERSION,
                step=step, cancelled=lambda: task.cancel_requested,
                cap_bytes=task.request.get("cap_bytes"),
                free_floor=task.request.get("free_floor"),
            )
        except measure.Cancelled:
            raise TaskCancelled(f"task {task.id} was cancelled") from None

    def _pull_for_climb(self, task: Task, manifest: Any, spec: Any, label: str,
                        size: int | None, index: int, total: int) -> None:
        """Pull a model the climb reached that is not here (CRU-31): its weights only, into
        Crucible's own model store, with progress; a cancel ends it as a cancelled climb."""
        from .. import weights

        about = "" if not size else f", about {size / 1e9:.1f} GB"
        self._from_thread(task, "step", {"name": f"download {label}{about}",
                                         "index": index, "total": total})
        throttle = runner.Throttle(runner.PROGRESS_INTERVAL_SECONDS)

        def on_progress(done: int, whole: int | None, name: str) -> None:
            if task.cancel_requested:
                raise PullCancelled(f"task {task.id} was cancelled")
            if throttle.due():
                self._from_thread(task, "progress",
                                  {"bytes_done": done, "bytes_total": whole, "file": name})

        try:
            weights.pull(self._config, manifest, spec, force=False,
                         on_line=lambda line: print(f"crucible: task {task.id}: {line}",
                                                    file=sys.stderr),
                         on_progress=on_progress)
        except PullCancelled:
            raise measure.Cancelled("the climb was cancelled while downloading") from None

    async def _run_kind_climb(self, task: Task) -> None:
        """Climb one kind of model (CRU-32): its installed voices, image or audio models,
        ranked by what their manifests say they need, each measured at its two sizes."""
        from .. import VERSION, measureclimb, measurejobs
        from ..api.routes.measurements import other_subjects

        assert self._measure_machine is not None
        kind = task.request["kind"]
        backend = self._backend.kind
        machine = self._measure_machine()
        door = measurejobs.JobDoor(
            self._own_door(task)
        )
        ordered = measurejobs.candidates(
            kind, other_subjects(self._config, self._backend), backend
        )
        if not ordered:
            raise ApiError(409, "nothing_to_measure", f"no {kind} model is installed here")
        free = machine.free_bytes()
        margin = task.request.get("margin")
        margin = measureclimb.DEFAULT_MARGIN if margin is None else float(margin)
        stages = 0

        def step(text: str) -> None:
            nonlocal stages
            stages += 1
            self._from_thread(task, "step", {"name": text, "index": stages, "total": 0})

        stopped: str | None = None
        try:
            steps = await asyncio.to_thread(
                measurejobs.climb_kind, kind, ordered, machine, door,
                home=self._config.home, backend=backend, crucible_version=VERSION,
                margin=margin, free_bytes=free, step=step,
                cancelled=lambda: task.cancel_requested,
                cap_bytes=task.request.get("cap_bytes"),
                free_floor=task.request.get("free_floor"),
            )
        except measurejobs.ClimbStopped as exc:
            steps = exc.steps
            stopped = "stopped by the person; every result before it is kept"
        task.result = measureclimb.keep_climb(
            self._config.home, backend, steps, margin=margin, free_bytes=free,
            stopped=stopped, kind=kind,
        )
        if stopped is not None:
            raise TaskCancelled(f"task {task.id} was cancelled")

    async def _run_measure(self, task: Task) -> None:

        if task.request.get("kind") not in (None, "llm"):
            await self._run_measure_kind(task)
            return
        assert self._measure_machine is not None
        task.raise_if_cancelled()
        machine = self._measure_machine()
        plan, spec = self._measure_plan(task.request)
        door = measure.HttpDoor(
            self._own_door(task)
        )
        stages = 0
        limits = {
            name: task.request.get(name)
            for name in ("cap_bytes", "free_floor", "hard_cap_bytes")
        }
        single = bool(task.request.get("single"))
        loads = 1 if single else (3 if task.request.get("confirm") else 2)
        # Five steps a load, and three more for the speed steps.
        total = 5 * loads + (0 if task.request.get("speed") is False else 3)

        def step(text: str) -> None:
            nonlocal stages
            stages += 1
            self._from_thread(
                task, "step", {"name": text, "index": min(stages, total), "total": total}
            )

        from .. import VERSION

        options = dict(
            home=self._config.home, engine=spec.engine,
            engine_build=self._engine_build(spec), launch_flags=spec.engine_args,
            crucible_version=VERSION, weights=measure.weights_identity(spec),
            # The speed steps run unless the request says `speed: false` (--no-speed).
            speed=task.request.get("speed") is not False,
            step=step, cancelled=lambda: task.cancel_requested,
            **limits,
        )
        try:
            if single:
                found = await asyncio.to_thread(measure.run, plan, machine, door, **options)
                if isinstance(found, measure.Limit):
                    task.result = {"limit": found.to_dict(), "message": found.message}
                    return
                task.result = {
                    "measurement": found.to_dict(), "snippet": measure.snippet(found),
                }
                return
            manifest = manifests.load_manifest(plan.model)
            kind = self._backend.kind

            def pool_for(context: int) -> int:
                """The tokens of KV pool a load at `context` holds: llama-server holds every
                slot's request, capped at the model's maximum."""
                if spec.engine == "llama-server":
                    return llama_server.slots_context(spec, context)
                return context

            slots = (
                (int_flag(spec.engine_args, "--parallel") or 1)
                if spec.engine == "llama-server" else 1
            )
            unified = "--kv-unified" in spec.engine_args
            # One request uses the whole pool when the slots share it; else its slot's part.
            slot_share = 1 if unified else slots

            def load_context_for(max_context: int) -> int:
                """The context to start at so that the pool is `max_context` tokens: with a
                unified pool the slots' requests add up to it."""
                if unified and slots > 1:
                    return -(-max_context // slots // 1024) * 1024
                return max_context

            def need_for(context: int) -> int | None:
                terms = spec.memory
                return (
                    spec.memory_bytes_estimate if terms is None
                    else terms.bytes_for(context=context, concurrency=1)
                )

            ceiling = manifest.max_context_for(kind)
            small, big = measure.climb_contexts(
                spec.engine, ceiling, task.request.get("context"),
                speed=options["speed"],
            )
            found = await asyncio.to_thread(
                lambda: measure.climb(
                    plan, machine, door, need_for=need_for,
                    ceiling_context=ceiling,
                    pool_for=pool_for, slot_share=slot_share,
                    load_context_for=load_context_for,
                    small_context=small, big_context=big,
                    confirm=bool(task.request.get("confirm")), **options,
                )
            )
        except measure.Cancelled:
            raise TaskCancelled(f"task {task.id} was cancelled") from None
        points = [point.to_dict() for point in found.points]
        result: dict[str, Any] = {
            "points": points, "terms": None if found.terms is None else found.terms.to_dict(),
        }
        if found.limit is not None:
            result["limit"] = found.limit.to_dict()
            result["message"] = found.limit.message
        if found.points:
            result["measurement"] = points[-1]
            if found.terms is not None:
                weights = None if spec.memory is None else spec.memory.weights_bytes
                result["snippet"] = measure.terms_snippet(found.points[-1], found.terms, weights)
            else:
                result["snippet"] = measure.snippet(found.points[-1])
        task.result = result

    async def _run_pull(self, task: Task) -> None:
        task.raise_if_cancelled()
        kind, subject_id = task.request["kind"], task.request["id"]
        if kind == "voice":
            await asyncio.to_thread(voicecatalog.refresh_ref, self._config.home, subject_id)
        subject = catalog.find(self._config, self._backend, kind, subject_id)
        if subject is None:
            raise ApiError(
                404, "unknown_subject", f"no {kind} called {subject_id!r}"
            )
        self._refuse_moving_in_use(subject)
        self._step(task, f"pull {kind} {subject_id}", 1, 1)
        await self._pull(task, subject)
        if kind == removedmodels.KIND:
            # An explicit pull installs a model removed here on purpose: it is a pick and
            # an install-on-submit model again. install-on-submit never plans a pull of
            # one (crucible/removedmodels.py), so every pull that reaches here is a
            # person's.
            await asyncio.to_thread(
                removedmodels.clear, self._config, self._backend, (subject_id,)
            )

    def _refuse_moving_in_use(self, subject: catalog.Subject) -> None:
        revision = subject.would_move()
        if revision is None or subject.installed() is None or self._in_use is None:
            return
        held = self._in_use(subject)
        if held is None:
            return
        raise ApiError(
            409,
            "subject_in_use",
            f"{subject.kind} {subject.id!r} would move to {revision[:12]}, and "
            f"{held['who']}. Its weights are not swapped underneath it: this "
            "machine stays on the revision it has. Once it is free, submit the "
            f"pull again (or run `{subject.pull_command}`)",
            {**held, "revision": revision},
        )

    async def _pull(self, task: Task, subject: catalog.Subject) -> None:
        try:
            await asyncio.to_thread(self._pull_blocking, task, subject)
        except WeightsError as exc:
            raise ApiError(
                500,
                "pull_failed",
                f"pulling {subject.kind} {subject.id!r} failed: {exc}",
                {"kind": subject.kind, "id": subject.id},
            ) from None

    def _pull_blocking(self, task: Task, subject: catalog.Subject) -> None:
        throttle = runner.Throttle(runner.PROGRESS_INTERVAL_SECONDS)

        def on_progress(done: int, total: int | None, name: str) -> None:
            if task.cancel_requested:
                raise PullCancelled(f"task {task.id} was cancelled")
            if throttle.due():
                self._from_thread(
                    task,
                    "progress",
                    {"bytes_done": done, "bytes_total": total, "file": name},
                )

        def on_line(line: str) -> None:
            print(f"crucible: task {task.id}: {line}", file=sys.stderr)

        subject.pull(force=False, on_line=on_line, on_progress=on_progress)

    async def _relay(self, task: Task, door: str, path: str, body: dict[str, Any]) -> str | None:
        return await asyncio.to_thread(
            hostdoor.relay,
            task,
            door,
            path,
            body,
            token=self._config.token,
            emit=self._emitter(task),
        )

    async def _run_engine(self, task: Task) -> None:
        target = task.request["target"]
        door = hostdoor.door_for_move(self._backend, target)
        self._step(task, "hand the move to the host", 1, 1)
        terminal = await self._relay(task, door, hostdoor.HOST_DOOR_PATH, {"target": target})
        if terminal is None:
            raise hostdoor.silent_move(door)
        if terminal == "failed":
            raise TaskFailedByHost(task)

    async def _run_engine_restart(self, task: Task) -> None:
        door = hostdoor.door_for_restart()
        self._step(task, "hand the restart to the orchestrator", 1, 1)
        terminal = await self._relay(task, door, hostdoor.HOST_DOOR_RESTART_PATH, {})
        if terminal is None:
            raise hostdoor.silent_restart(door)
        if terminal == "failed":
            raise TaskFailedByHost(task)

    async def _install_process(self, task: Task, argv: list[str]) -> int:
        code = await asyncio.to_thread(
            runner.run_install_process, task, argv, self._config.home, self._emitter(task)
        )
        task.raise_if_cancelled()
        return code

    async def _run_install(self, task: Task) -> None:
        job_type = task.request["job_type"]
        narrator_engine = task.request.get("narrator_engine")
        task.raise_if_cancelled()
        if tasks.env_installed(self._config, self._backend, job_type, narrator_engine):
            await self._turn_on_built(task, job_type, narrator_engine)
            return
        argv = runner.install_argv(job_type, narrator_engine)
        self._step(task, install_label(job_type, narrator_engine), 1, 2)
        code = await self._install_process(task, argv)
        if code != 0:
            raise ApiError(
                500,
                "install_failed",
                task.reason_first()
                + f"`{' '.join(argv)}` exited {code}. Its output is on this task's "
                "event stream, line by line, and in the server's log; the env "
                "that was built is left on disk (R6) so a re-run does not start "
                "again from nothing",
            )
        self._reload_step(task, index=2, total=2)

    async def _turn_on_built(
        self, task: Task, job_type: str, narrator_engine: str | None
    ) -> None:
        """An install of an env that is already built: no build, the module path's
        `enable <type>` steps for every type the env serves, then the take-up. It is the
        door `job_type_disabled` names for a type that is off, and its env being built
        does not make the type on (owens-pc, 2.0.8: `enable_video` false with the video
        env on disk, and the install the refusal pointed at was refused
        `job_type_installed`). A rebuild stays deliberate: `crucible install --force`
        on the server."""
        entry = ModuleEntry(
            name=install_label(job_type, narrator_engine),
            job_type=job_type,
            narrator_engine=narrator_engine,
        )
        fit = await asyncio.to_thread(ModuleFit, self._config, self._backend)
        wanted = enables(self._config, self._backend, [entry])
        total = 1 + len(wanted) + 1
        self._step(task, entry.name, 1, total)
        engine = "" if narrator_engine is None else f" --narrator-engine {narrator_engine}"
        self._skip(
            task,
            f"{entry.name}: this server already has that env, so nothing is built "
            f"(`crucible install {job_type}{engine} --force` on the server rebuilds "
            f"it). {ALREADY_TRUE}",
        )
        await self._enable_and_reload(
            task, [entry], [Outcome(present=True)], fit, wanted, total=total
        )

    def _reload_step(self, task: Task, *, index: int, total: int) -> None:
        self._step(task, "reload", index, total, job_types=self._take_up())

    async def _run_repair(self, task: Task) -> None:
        """Verify what is installed and put back what is broken (crucible/repair.py). It reads
        anything and replaces only what nothing is using: a broken env or subject in use waits
        its turn and never evicts, so a repair changes nothing on the card."""

        def subject_holder(subject: catalog.Subject) -> str | None:
            held = None if self._in_use is None else self._in_use(subject)
            return None if held is None else held["who"]

        doors = repair.Doors(
            env_in_use=self._env_in_use or repair.in_use_by_nothing,
            subject_in_use=subject_holder,
        )
        scope = repair.Scope.from_request(task.request.get("scope"))
        try:
            report = await asyncio.to_thread(
                repair.run,
                self._config,
                self._backend,
                scope,
                doors,
                emit=self._emitter(task),
                cancelled=lambda: task.cancel_requested,
                on_line=lambda line: print(f"crucible: task {task.id}: {line}", file=sys.stderr),
            )
        except repair.RepairCancelled:
            raise TaskCancelled(f"task {task.id} was cancelled") from None
        task.result = report.to_dict()

    async def _run_module(self, task: Task) -> None:
        entries = validate_module(self._config, self._backend, task.request["module"])
        fit = await asyncio.to_thread(ModuleFit, self._config, self._backend)
        wanted = enables(self._config, self._backend, entries)
        total = len(entries) + len(wanted) + 1
        outcomes: list[Outcome] = []
        for index, entry in enumerate(entries, start=1):
            task.raise_if_cancelled()
            if entry.capability_class is not None:
                outcome = await self._need_step(task, entry, index, total)
            elif entry.job_type is not None:
                outcome = await self._install_entry_step(task, entry, fit, index, total)
            else:
                outcome = await self._subject_step(task, entry, fit, index, total)
            outcomes.append(outcome)
        await self._enable_and_reload(task, entries, outcomes, fit, wanted, total=total)

    async def _enable_and_reload(
        self,
        task: Task,
        entries: list[ModuleEntry],
        outcomes: list[Outcome],
        fit: ModuleFit,
        wanted: dict[str, list[int]],
        *,
        total: int,
    ) -> None:
        """The tail a module and an install of a built env share: an `enable <type>` step
        for each type the entries are for, then the take-up, and the task's `unmet`."""
        unmet = [row for outcome in outcomes for row in outcome.unmet]
        turned_on = False
        for index, (job_type, asking) in enumerate(wanted.items(), start=len(entries) + 1):
            task.raise_if_cancelled()
            present = [entries[at] for at in asking if outcomes[at].present]
            on, rows = await self._enable_step(
                task, job_type, present, fit, index=index, total=total
            )
            turned_on |= on
            unmet.extend(rows)
        built = any(outcome.built for outcome in outcomes)
        self._module_reload(task, built or turned_on, index=total, total=total)
        task.unmet = unmet

    async def _need_step(
        self, task: Task, entry: ModuleEntry, index: int, total: int
    ) -> Outcome:
        assert entry.capability_class is not None
        resolved = self._resolve_need(task, entry, index, total)
        if resolved is None:
            return Outcome(present=False, unmet=(self._unmet_row(entry),))
        if resolved.installed() is not None:
            self._skip(
                task,
                f"{entry.name}: this card selected {resolved.id!r} and it is "
                "already installed",
            )
            return Outcome(present=True)
        await self._pull(task, resolved)
        return Outcome(present=True)

    async def _install_entry_step(
        self, task: Task, entry: ModuleEntry, fit: ModuleFit, index: int, total: int
    ) -> Outcome:
        assert entry.job_type is not None
        self._step(task, entry.name, index, total)
        if tasks.env_installed(
            self._config, self._backend, entry.job_type, entry.narrator_engine
        ):
            self._skip(task, f"{entry.name}: this server already has that env. {ALREADY_TRUE}")
            return Outcome(present=True)
        unfit = fit.install(entry)
        if unfit is not None:
            return self._unfit(task, entry, unfit)
        argv = runner.install_argv(entry.job_type, entry.narrator_engine)
        code = await self._install_process(task, argv)
        if code != 0:
            raise ApiError(
                500,
                "install_failed",
                task.reason_first()
                + f"step {index} of {total} ({entry.name}) exited {code}. The "
                "module stops here and every step before it STAYS — the envs "
                "and weights are on disk (R6). Re-posting the module skips what "
                "is already installed and resumes at this step",
            )
        return Outcome(present=True, built=True)

    async def _subject_step(
        self, task: Task, entry: ModuleEntry, fit: ModuleFit, index: int, total: int
    ) -> Outcome:
        assert entry.kind is not None and entry.subject_id is not None
        subject = catalog.find(self._config, self._backend, entry.kind, entry.subject_id)
        assert subject is not None
        self._step(task, entry.name, index, total)
        if subject.installed() is not None:
            self._skip(task, f"{entry.name}: already installed. {ALREADY_TRUE}")
            return Outcome(present=True)
        unfit = fit.subject(entry, subject)
        if unfit is not None:
            return self._unfit(task, entry, unfit)
        await self._pull(task, subject)
        return Outcome(present=True)

    def _unfit(self, task: Task, entry: ModuleEntry, unfit: Unfit) -> Outcome:
        """An entry this card cannot run: skipped by name, the rest of the module goes on
        (Owen, 2026-10-11: "crucible should intelligently know which things will fit on
        the gpu and which wont")."""
        self._skip(task, f"{entry.name}: {unfit.words}")
        return Outcome(present=False, unmet=unfit.rows)

    async def _enable_step(
        self,
        task: Task,
        job_type: str,
        present: list[ModuleEntry],
        fit: ModuleFit,
        *,
        index: int,
        total: int,
    ) -> tuple[bool, list[dict[str, str]]]:
        """Turn on the job type that serves what the module put here, through the door
        `PUT /v1/settings/jobs/{type}` and `crucible jobs enable` share, so a module POST
        leaves the server ready to serve: a `denoise` separator pulled into an `rvc` env
        that was already built is served by `denoise`, which no install was asked to turn
        on (Victoria's laptop, 2026-10-11: B-Sides had to turn it on itself)."""
        name = f"enable {job_type}"
        flag = jobflags.flag(job_type)
        self._step(task, name, index, total)
        if not present:
            self._skip(
                task,
                f"{name}: nothing this module asks of it is on this server (see "
                "the steps before), so there is nothing for it to serve",
            )
            return False, []
        self._config.adopt(await asyncio.to_thread(load_config, self._config.home))
        if getattr(self._config, flag):
            self._skip(task, f"{name}: [jobs] {flag} is already on. {ALREADY_TRUE}")
            return False, []
        try:
            await asyncio.to_thread(
                jobflags.set_enabled, self._config, self._backend, job_type, True
            )
        except jobflags.EnableRefused as exc:
            self._skip(task, f"{name}: {exc.code}: {exc.sentence}")
            rows = {
                capability_class: unmet_row(capability_class, exc.sentence, name)
                for entry in present
                for capability_class in fit.classes_for(entry, job_type)
            }
            return False, list(rows.values())
        self.append_event(task, "progress", {"line": f"[jobs] {flag} = true"})
        return True, []

    def _module_reload(
        self, task: Task, changed: bool, *, index: int, total: int
    ) -> None:
        if changed:
            self._reload_step(task, index=index, total=total)
            return
        self._step(task, "reload", index, total)
        self._skip(
            task,
            "reload: nothing this task asks for changed what this server offers "
            "(every env was already built and every job type already on), so its "
            "registry is already what it asks for",
        )

    def _resolve_need(
        self, task: Task, entry: ModuleEntry, index: int, total: int
    ) -> "catalog.Subject | None":
        assert entry.capability_class is not None
        self._step(task, entry.name, index, total)
        row = self._capability_row(entry.capability_class)
        if row is None or not row.enabled or row.selected == "":
            return None
        subject = catalog.find(self._config, self._backend, "model", row.selected)
        if subject is None:
            return None
        self.append_event(
            task,
            "progress",
            {"line": f"{entry.capability_class}: this card selected {row.selected}"},
        )
        return subject

    def _capability_row(self, capability_class: str) -> Any:
        record = self._config.capability
        return None if record is None else record.row(capability_class)

    def _unmet_row(self, entry: ModuleEntry) -> dict[str, str]:
        capability_class = entry.capability_class
        assert capability_class is not None
        row = self._capability_row(capability_class)
        if row is None:
            return unmet_row(
                capability_class,
                "this server has no capability record, so it cannot say which "
                "model serves this class. Run `crucible capability --write` on it",
                entry.name,
            )
        if row.selected != "" and row.enabled:
            return unmet_row(
                capability_class,
                f"this card selected {row.selected!r} and this backend has no block "
                "for it; the capability record is stale. Run `crucible capability "
                "--write`",
                entry.name,
            )
        return unmet_row(capability_class, row.reason, entry.name)
