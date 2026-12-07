from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import StreamingResponse

from .. import sse
from ..context import AppContext, Routers
from ..responses import TASK_BUSY_RESPONSES
from ..schemas import TaskCreate


def register(routers: Routers, ctx: AppContext) -> None:
    private = routers.private

    @private.post("/tasks", status_code=202, responses=TASK_BUSY_RESPONSES)
    async def create_task(body: TaskCreate) -> dict[str, str]:
        """Admit one operator task (pull, install, module, engine, engine-restart, repair,
        measure or measure-climb), or refuse by name. A `measure-climb` task (`consent`
        true, optional `margin`) measures this machine: the installed models in order of
        what each is computed to need, from the largest the card's arithmetic says fits,
        up while each fits with `margin` to spare and down while each does not, one
        measuring run each at the model's served context (GET /v1/measurements shows the
        table, the inferred fits and the sentence to ask first); it is refused
        `400 consent_required` without `consent`, and a cancel keeps every result. With
        `download` true it also climbs models this machine does not have, pulling each into
        the model store when it reaches it; `only` (model ids) narrows the climb to those. One task at a time (`409 task_busy` names the one
        running). A `measure` task (`model`, optional `form` and `context`) loads the model
        through Crucible's own doors, serves one chat while it samples the card and the
        model's host memory twice a second, unloads it, and keeps what it took in the task's
        `result` and in this machine's `measurements.json`. With `kind` `tts`, `image` or
        `audio` it measures a voice, an image or an audio model instead: its load job and
        one representative job at two sizes (seconds of speech, megapixels, seconds of
        audio, a song's sections), with the memory each took, what one more unit of that
        size costs, and its speed (real-time factor, or seconds per image), kept
        in `measurements.json`. `asr` transcribes a shipped clip of 20 s, then a minute
        (real-time factor); `embed` and `rerank` load the model and send a batch of 16,
        then 64 passages through `/v1/embed` or `/v1/rerank` (items per second). Each such
        run records its engine build, and its row in `GET /v1/measurements` is `stale`
        once Crucible places another. A chat model's run is kept
        in (`GET /v1/models` rows carry it as
        `card.measured_memory`, with `stale` true and a `stale_reason` once Crucible places a
        newer engine build than the run was measured under; each run also records the
        weights it loaded, as `weights`; host memory is what the model must hold, and
        `cache_bytes` and `mapped_bytes` are the file pages it can give back and how much of
        its weights it keeps mapped from disk). Unless `speed` is false, the last load then
        measures writing speed alone and 4 at once (as many as the engine admits), prompt
        reading speed and a three-fact recall check; they are kept under the run's `speed`
        and laid over the card's `write_alone`, `write_at_4`, `read` and `recall`, each with
        its machine, date, engine build and weights. It is refused `409 machine_not_idle` while anything is
        resident or queued, and `409 measure_will_not_fit` when the card's own arithmetic
        says the load needs more than is free. A watchdog reads the engine's host memory and
        the machine's every 250 ms and ends the engine when it passes `cap_bytes` (default:
        what was free less a margin), when free memory falls under `free_floor` of the total
        (default 15 % on a Mac, 8 % elsewhere) or swap grows by 512 MB (a Mac also at
        critical pressure); the task then ends `done` with a `limit` result ("did not fit at
        context N: stopped by ...") kept as `card.measured_limit`, and nothing left resident.
        Nothing on the card stops a task: an install ends by adding the job types it
        turned on, never by replacing one a job is running on. A module judges each of
        its job types and subjects against this card first and skips what cannot run
        here (a `skipped` event, and rows in the task's `unmet`), then turns on the job
        type that serves each entry (`enable <type>` steps), so one module leaves the
        server ready to serve what it asked for. An install whose env is already built
        builds nothing and takes the same `enable <type>` steps, so it is the request a
        `job_type_disabled` refusal names whether or not the env is on disk.
        """
        return {"task_id": ctx.tasks.submit(body.request()).id}

    @private.get("/tasks")
    async def list_tasks() -> dict[str, Any]:
        """The last few tasks, newest first. In memory; a restart forgets them."""
        return {"tasks": [task.to_dict() for task in ctx.tasks.recent()]}

    @private.get("/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        """One task's state: type, status, progress, and its error when it failed."""
        return ctx.tasks.get(task_id).to_dict()

    @private.delete("/tasks/{task_id}")
    async def cancel_task(task_id: str) -> dict[str, str]:
        """Cancel a task. Answers `cancelling`; the stream's `cancelled` event says when
        it has stopped.
        """
        tasks = ctx.tasks
        task = tasks.get(task_id)
        return {"task_id": task.id, "status": tasks.cancel(task)}

    @private.get("/tasks/{task_id}/events")
    async def task_events(request: Request, task_id: str) -> StreamingResponse:
        """The task's events as SSE, ending with `done`, `failed` or `cancelled`; the same
        shape and resume rules as a job's."""
        tasks = ctx.tasks
        task = tasks.get(task_id)
        return sse.job_events(request, tasks, task, sse.last_event_id(request))
