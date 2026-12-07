from __future__ import annotations

import re
import sys
import threading
import time
from datetime import datetime
from typing import Any, Callable, Mapping

from .. import clock as wall_clock
from ..errors import CrucibleError
from . import screens, updatenotes
from .api import ApiError, quoted
from .host import Ask
from .progress import TaskWatch

Run = Callable[[Callable[[], None]], None]

PATHS = {
    "info": "/v1/info",
    "activity": "/v1/activity",
    "capability": "/v1/capability",
    "catalog": "/v1/catalog",
    "voices": "/v1/voices",
    "tasks": "/v1/tasks",
    "settings": "/v1/settings",
    "setup": "/v1/setup",
    "queue": "/v1/queue",
    "update": "/v1/update",
}

SLOW_SECONDS = 15.0

# A server that was answering and now misses a status read is weather until it has missed
# them for this long: the status ping waits 3 s, and a server busy with a long render has
# been measured taking 2-3.5 s to answer it (the PC, 2026-10-02), so a single miss flipped
# the window to "Crucible is not running" and back every few seconds. Inside the budget
# the window keeps what it last knew and says the server is slow to answer.
SLOW_ANSWER_BUDGET_SECONDS = 30.0

NEEDS = {
    "home": ("info", "activity", "queue", "capability", "tasks", "setup"),
    "models": ("catalog", "tasks", "capability"),
    "voices": ("voices", "catalog", "tasks", "info"),
    "packages": ("info", "capability", "tasks"),
    "activity": ("activity", "queue", "tasks"),
    "settings": ("settings", "setup"),
}

# GET /v1/events (docs/EVENTS.md) says when what these documents show has changed, so they
# are read again when an event says so, never on a timer. `activity`, `queue` and `tasks`
# arrive whole in the stream's snapshot. The rest (info, capability, catalog, voices,
# setup) have no event, so they are read every SLOW_SECONDS, and again when a task ends.
EVENTS_PATH = "/v1/events"
STREAMED = ("activity", "queue", "tasks")
EVENT_COVERED = frozenset(STREAMED + ("settings",))
STALE_ON = {
    "job": ("activity",),
    "card": ("activity",),
    "chat": ("activity",),
    "session": ("activity", "queue"),
    "queue": ("activity", "queue"),
    "settings": ("settings",),
}
TASK_CHANGES = frozenset({"task.running", "task.done", "task.failed", "task.cancelled"})
RECONNECT_SECONDS = (1.0, 2.0, 4.0, 8.0, 15.0)

HOST_ERRORS = (CrucibleError, OSError, ValueError, RuntimeError)


# What a busy server is doing, in plain words (CRU-45), by the job or task type its
# server_working refusal names.
WORK_WORDS = {
    "tts": "reading text aloud", "asr": "transcribing audio", "align": "aligning audio",
    "image": "making an image", "audio": "making music", "video": "making a video",
    "measure": "measuring a model", "measure-climb": "measuring this machine",
    "pull": "downloading a model", "install": "installing", "load-model": "loading a model",
    "load-voice": "loading a voice", "rvc": "converting a voice", "denoise": "cleaning audio",
    "segment": "cutting out an image", "score": "writing a score",
}
_WORK_TYPE = re.compile(r"\b(?:job|task) \w+ \(([\w-]+)\)")


def busy_words(message: str) -> str:
    """The work a server_working refusal names, in plain words: "measuring a model"."""
    kinds = _WORK_TYPE.findall(message)
    if kinds:
        return " and ".join(dict.fromkeys(WORK_WORDS.get(kind, f"a {kind} job") for kind in kinds))
    if "chat completion" in message:
        return "a chat"
    if "waiting in the queue" in message:
        return "work waiting in its queue"
    return "a job"


def update_refusal_words(error: ApiError) -> str:
    """Why an update was refused, for a person: a running job in plain words, else the
    server's own sentence."""
    if error.code == "server_working":
        return ("Crucible is busy with a job. It finishes the job first; press Update now "
                "again when it is done.")
    return error.message


def _slow_not_gone(status: Mapping[str, Any] | Exception) -> bool:
    """A status read that says only that the server did not answer in time. A refused
    connection, a server stopped on purpose, a refused token or something else answering
    is a real state, shown at once."""
    return (isinstance(status, Mapping)
            and status.get("state") in ("unreachable", "unhealthy")
            and status.get("timed_out") is True)


def in_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, daemon=True).start()


Choose = Callable[[str, list[screens.InstallOption]], "list[str] | None"]


class Controller:
    def __init__(self, api: Any, host: Any, ask: Ask, run: Run = in_thread,
                 clock: Callable[[], float] = time.monotonic,
                 stream: Run = in_thread,
                 wall: Callable[[], datetime] = wall_clock.now,
                 sleep: Callable[[float], None] = time.sleep,
                 *, choose: Choose) -> None:
        self.api = api
        self.host = host
        self.ask = ask
        self.choose = choose
        self.run = run
        self.clock = clock
        self.stream = stream
        self.wall = wall
        self.sleep = sleep
        self.stale: set[str] = set()
        self.last_event_id = 0
        self.events_open = False
        self.events_started = False
        self.screen = "home"
        self.lock = threading.RLock()
        self.docs: dict[str, Any] = {}
        self.fetched: dict[str, float] = {}
        self.status: Mapping[str, Any] | Exception | None = None
        self.missed_since: float | None = None
        self.lan: Mapping[str, Any] | None = None
        self.notices: dict[str, str] = {}
        self.busy: set[str] = set()
        self.watch: TaskWatch | None = None
        self.version = 0
        self.refreshing = False
        self.update_checked = False
        # The window's home (CRU-46): where a pressed update is noted for the window after it.
        self.app_home: Any = None
        self.updated_checked: Any = None

    def changed(self) -> None:
        with self.lock:
            self.version += 1

    def running(self) -> bool:
        return isinstance(self.status, Mapping) and self.status.get("state") == "running"

    def doc(self, name: str) -> Any:
        value = self.docs.get(name)
        return None if isinstance(value, ApiError) else value

    def error(self, name: str) -> ApiError | None:
        value = self.docs.get(name)
        return value if isinstance(value, ApiError) else None

    def invalidate(self) -> None:
        with self.lock:
            self.fetched.clear()

    def _due(self, name: str) -> bool:
        seen = self.fetched.get(name)
        if seen is None or name in self.stale:
            return True
        if name in EVENT_COVERED:
            return False
        return self.clock() - seen >= SLOW_SECONDS

    def _read_status(self) -> None:
        try:
            status: Mapping[str, Any] | Exception = self.host.status()
        except HOST_ERRORS as exc:
            status = exc
        answered = isinstance(status, Mapping) and status.get("state") == "running"
        if not answered and self.running() and _slow_not_gone(status):
            now = self.clock()
            if self.missed_since is None:
                self.missed_since = now
            waited = now - self.missed_since
            if waited < SLOW_ANSWER_BUDGET_SECONDS:
                self.notices["status"] = (
                    f"Crucible is slow to answer (no reply for {waited:.0f} s); it is "
                    "probably busy with a long job. Showing what it last said."
                )
                return
        self.missed_since = None
        self.notices.pop("status", None)
        self.status = status

    def _read(self, names: tuple[str, ...]) -> None:
        for name in names:
            if not self._due(name):
                continue
            try:
                value = self.api.get(PATHS[name])
            except ApiError as exc:
                value = exc
            with self.lock:
                self.docs[name] = value
                self.fetched[name] = self.clock()
                self.stale.discard(name)

    def _read_lan(self) -> None:
        try:
            self.lan = self.host.lan_record()
        except HOST_ERRORS as exc:
            self.notices["lan"] = str(exc)

    def refresh_now(self, screen: str) -> None:
        self.screen = screen
        self._read_status()
        if self.running():
            self.start_events()
            self._idle_passed()
            self._read(NEEDS.get(screen, ()))
            # The sidebar's Update now button reads this on every screen; a server too old
            # to answer it simply shows no button (no screen error).
            self._check_update_once()
            self._read(("update",))
            if screen in ("home", "settings"):
                self._read_lan()
            self._follow_running_task()
        self.changed()

    def check_for_update(self) -> None:
        """Ask the server to look for a newer release at the next refresh: the window does
        this when it opens and when it is shown again, never on a timer (Owen: "check every
        time the app starts ... i dont want to hit the server constantly")."""
        with self.lock:
            self.update_checked = False

    def _check_update_once(self) -> None:
        with self.lock:
            if self.update_checked:
                return
            self.update_checked = True
        try:
            found = self.api.send("POST", "/v1/update/check")
        except ApiError:
            return  # an older server, or no network: GET /v1/update still says what it knows
        if isinstance(found, Mapping):
            with self.lock:
                self.docs["update"] = found
                self.fetched["update"] = self.clock()
                self.stale.discard("update")

    def refresh(self, screen: str) -> None:
        with self.lock:
            if self.refreshing:
                return
            self.refreshing = True

        def work() -> None:
            try:
                self.refresh_now(screen)
            finally:
                self.refreshing = False
        self.run(work)

    def start_events(self) -> None:
        """Follow GET /v1/events for as long as this window lives: one stream, resumed
        with Last-Event-ID after a drop, a fresh snapshot after a gap."""
        with self.lock:
            if self.events_started:
                return
            self.events_started = True
        self.stream(self._events_forever)

    def _events_forever(self) -> None:
        failures = 0
        while True:
            if self.follow_events():
                failures = 0
            self.sleep(RECONNECT_SECONDS[min(failures, len(RECONNECT_SECONDS) - 1)])
            failures += 1

    def follow_events(self) -> bool:
        """Read the stream until it ends, and say whether it opened. It ends when the
        connection drops, on `overflow` and on `server.stopping`; the caller reconnects,
        and the server resumes from `last_event_id` or sends a snapshot with `gap`."""
        opened = False
        try:
            for frame in self.api.follow(EVENTS_PATH, last_event_id=self.last_event_id):
                opened = True
                self._on_event(frame)
        except ApiError:
            pass
        finally:
            self.events_open = False
            self.changed()
        return opened

    def _on_event(self, frame: Mapping[str, Any]) -> None:
        name = str(frame.get("event") or "")
        data = frame.get("data") or {}
        ident = frame.get("id")
        if isinstance(ident, int):
            self.last_event_id = ident
        if name == "snapshot":
            self._take_snapshot(data)
            return
        if name == "job.progress":
            self._job_progress(data)
            return
        with self.lock:
            self.stale.update(STALE_ON.get(name.partition(".")[0], ()))
            if name in TASK_CHANGES:
                self.stale.add("tasks")
            if name in TASK_CHANGES - {"task.running"}:
                self.fetched.clear()
            any_stale = bool(self.stale)
        if any_stale:
            self.refresh(self.screen)
        self.changed()

    def _take_snapshot(self, data: Mapping[str, Any]) -> None:
        with self.lock:
            if data.get("gap"):
                self.fetched.clear()
            now = self.clock()
            self.docs["activity"] = data.get("activity")
            self.docs["queue"] = data.get("queue")
            self.docs["tasks"] = {"tasks": data.get("tasks") or []}
            for name in STREAMED:
                self.fetched[name] = now
                self.stale.discard(name)
            self.events_open = True
        self._follow_running_task()
        self.changed()

    def _job_progress(self, data: Mapping[str, Any]) -> None:
        activity = self.doc("activity")
        if not isinstance(activity, Mapping):
            return
        rows = []
        for row in activity.get("running") or []:
            if row.get("job_id") == data.get("job_id") and not row.get("cancelling"):
                row = {**row, "progress": data.get("fraction"), "message": data.get("message")}
            rows.append(row)
        with self.lock:
            self.docs["activity"] = {**activity, "running": rows}
        self.changed()

    def _idle_passed(self) -> None:
        """A session's idle deadline also moves when its client touches it, and its
        first-work deadline goes when its first item arrives, which no session event
        says, so a countdown that ran out with the session still open is read again."""
        activity = self.doc("activity")
        session = activity.get("session") if isinstance(activity, Mapping) else None
        if not isinstance(session, Mapping):
            return
        deadlines = [session.get(name) for name in ("idle_deadline", "first_work_deadline")]
        if any(isinstance(deadline, str) and datetime.fromisoformat(deadline) <= self.wall()
               for deadline in deadlines):
            with self.lock:
                self.stale.add("activity")

    def _follow_running_task(self) -> None:
        task = screens.running_task(self.doc("tasks"))
        with self.lock:
            if task is None or (self.watch is not None and self.watch.task_id == task.get("task_id")):
                return
            self.watch = TaskWatch.of(task)
            watch = self.watch
        self.run(lambda: self.follow(watch))

    def follow(self, watch: TaskWatch) -> None:
        path = "/v1/tasks/" + quoted(watch.task_id)
        try:
            for frame in self.api.follow(path + "/events"):
                watch.apply(str(frame.get("event")), frame.get("data") or {})
                self.changed()
                if watch.ended:
                    break
            watch.settle(self.api.get(path))
        except ApiError as exc:
            watch.finish("failed", {"code": exc.code, "message": exc.message})
        self.invalidate()
        self.changed()

    def act(self, place: str, work: Callable[[], None]) -> None:
        with self.lock:
            if place in self.busy:
                return
            self.busy.add(place)
            self.notices.pop(place, None)
        self.changed()

        def guarded() -> None:
            try:
                work()
            except ApiError as exc:
                self.notices[place] = screens.refusal_text(exc)
            except HOST_ERRORS as exc:
                self.notices[place] = str(exc)
            finally:
                self.busy.discard(place)
                self.invalidate()
                self.changed()
        self.run(guarded)

    def update_available(self) -> str | None:
        """The newer release's version when one can be installed here (CRU-38), else None."""
        found = self.doc("update")
        if not isinstance(found, Mapping) or not found.get("available") or found.get("checkout"):
            return None
        return str(found.get("latest"))

    def update_pending(self) -> bool:
        """An update waits for the current work to finish (CRU-45)."""
        found = self.doc("update")
        return isinstance(found, Mapping) and bool(found.get("pending"))

    def update_now(self) -> None:
        """"Update now" (CRU-38): asks first in the window's own dialog, with what the newer
        releases change in plain words; the server takes its updating hold, starts the
        installer detached and restarts. A busy server (CRU-45) offers to update when the
        work finishes, never stopping it; pressed while one waits, it offers to cancel."""
        latest = self.update_available()
        if latest is None:
            return
        if self.update_pending():
            self.cancel_pending_update(latest)
            return
        # Asked from the worker, never from the click: self.ask waits for the window's own
        # thread to answer, so asking on that thread hung the window ("not responding").
        self.act("update", self._offer_update)

    def check_now(self) -> None:
        """"Check for updates": Crucible runs all the time, so the person asks rather than
        waiting for a restart. A newer release goes straight to the Update now question;
        otherwise the window says this is the newest."""
        def work() -> None:
            found = self.api.send("POST", "/v1/update/check")
            if isinstance(found, Mapping):
                with self.lock:
                    self.docs["update"] = found
                    self.fetched["update"] = self.clock()
                    self.stale.discard("update")
            if self.update_available() is not None:
                self._offer_update()
                return
            current = found.get("current") if isinstance(found, Mapping) else None
            problem = found.get("error") if isinstance(found, Mapping) else None
            self.ask(screens.Question(
                title="Couldn't check for updates" if problem else "Crucible is up to date",
                lines=(str(problem),) if problem else (
                    (f"{current} is the newest release.",) if current else ()),
                yes="OK", no=""))
        self.act("update", work)

    def _offer_update(self) -> None:
        """The Update now question and what follows; runs on a worker thread."""
        found = self.doc("update") or {}
        latest = self.update_available()
        if latest is None:
            return
        changes: list[str] = []
        for note in found.get("notes") or []:
            changes += screens.changes_for_people(str(note.get("notes") or ""))
        where = ("Both parts of Crucible on this PC, Windows and WSL, are updated together."
                 if sys.platform == "win32" else "")
        question = screens.Question(
            title=f"Update Crucible to {latest}?",
            lines=("What's new:",) if changes else (),
            bullets=tuple(changes[:6]),
            yes="Update now", no="Not now",
            after=tuple(x for x in (
                "Crucible restarts by itself in about a minute. Apps using it wait meanwhile.",
                where) if x),
        )

        if not self.ask(question):
            return
        if self.app_home is not None:
            updatenotes.note_asked(self.app_home, latest, changes)
        try:
            self.api.send("POST", "/v1/update/install")
        except ApiError as exc:
            if exc.code != "server_working":
                self.ask(screens.Question(
                    title=f"Crucible can't update to {latest} right now",
                    lines=(update_refusal_words(exc),), yes="OK", no=""))
                raise
            if not self.ask(screens.Question(
                title=f"Crucible is busy with {busy_words(exc.message)}",
                lines=("Update when it finishes?",),
                yes="Update when done", no="Not now",
                after=("The work goes on to the end; nothing is stopped. Crucible takes no "
                       "new work meanwhile, so apps wait, then it updates and restarts.",),
            )):
                return
            self.api.send("POST", "/v1/update/install", {"when": "idle"})
            self.notices["update"] = (
                f"Updating to {latest} after the current work finishes."
            )
            return
        self.notices["update"] = (
            f"Updating to {latest}. Crucible restarts when the install is done."
        )

    def check_updated(self) -> bool:
        """When the server's version is first read, and whenever it changes (CRU-46): if the
        person pressed Update now and the server now runs that release, say so, with what's
        new. True when it is said (the window then comes to the front); nothing is said when
        nobody pressed anything."""
        if self.app_home is None:
            return False
        found = self.doc("update")
        if not isinstance(found, Mapping) or not found.get("current"):
            return False
        # Read again whenever the version the server runs changes: a window that stayed open
        # through the update hears the new version on a later read.
        if found["current"] == self.updated_checked:
            return False
        self.updated_checked = found["current"]
        took = updatenotes.take_updated(self.app_home, str(found["current"]))
        if took is None:
            return False
        release, changes = took
        question = screens.Question(
            title=f"Crucible is updated to {release}",
            lines=("What's new:",) if changes else (),
            bullets=tuple(changes),
            yes="OK", no="",
        )
        self.run(lambda: self.ask(question))
        return True

    def cancel_pending_update(self, latest: str) -> None:
        """The update waiting for the work (CRU-45): asked first, then let go."""
        def work() -> None:
            if not self.ask(screens.Question(
                title=f"Crucible updates to {latest} after the current work",
                lines=("Cancel that update? Crucible goes on as it is and takes new work "
                       "again.",),
                yes="Cancel the update", no="Keep waiting",
            )):
                return
            self.api.send("DELETE", "/v1/update/install")
            self.notices["update"] = f"The update to {latest} was cancelled."
        self.act("update", work)

    def server(self, action: str) -> None:
        def work() -> None:
            self.status = self.host.act(action)
            self.api.forget()
        self.act("home", work)

    def _plan_says_yes(self, query: str, fallback: str) -> bool:
        try:
            plan = self.api.get("/v1/capability/plan?" + query)
        except ApiError as exc:
            if exc.status != 404:
                raise
            plan = {}
        return self.ask(str(plan.get("confirm") or fallback))

    def _submit(self, request: dict[str, Any]) -> None:
        admitted = self.api.send("POST", "/v1/tasks", request)
        if isinstance(admitted, Mapping) and admitted.get("task_id"):
            task = {"task_id": admitted["task_id"], "type": request["type"], "request": request}
            with self.lock:
                self.watch = TaskWatch.of(task)
                watch = self.watch
            self.run(lambda: self.follow(watch))

    def pull(self, kind: str, subject_id: str) -> None:
        def work() -> None:
            if self._plan_says_yes("subject=" + quoted(subject_id), f"Download {subject_id}?"):
                self._submit({"type": "pull", "kind": kind, "id": subject_id})
        self.act(f"{kind}:{subject_id}", work)

    def remove(self, kind: str, subject_id: str, size: str) -> None:
        def work() -> None:
            frees = f" This frees {size}." if size else ""
            if self.ask(f"Remove {subject_id} from this computer?{frees}\n\n"
                        "The files are deleted. Getting it back is another download."):
                self.api.send("DELETE", "/v1/catalog/" + quoted(kind, subject_id))
        self.act(f"{kind}:{subject_id}", work)

    def install(self, job_type: str, engine: str | None) -> None:
        """One press: the package's env built and turned on, and the models ticked in the
        dialog downloaded, as ONE module task with one progress (Owen, 2026-10-24: "click
        install package, and itll activate it in wsl and download the models. the user can
        pick which models they want to download")."""
        def work() -> None:
            plan = self.api.get("/v1/capability/plan?job_type=" + quoted(job_type))
            options = screens.install_options(plan, self.api.get(PATHS["catalog"]))
            picked = self.choose(screens.install_question(job_type, plan), options)
            if picked is None:
                return
            entry: dict[str, Any] = {"type": job_type}
            if engine:
                entry["narrator_engine"] = engine
            by_id = {option.id: option for option in options}
            self._submit({"type": "module", "module": {
                "name": job_type, "version": "1", "job_types": [entry],
                "subjects": [{"kind": by_id[chosen].kind, "id": chosen} for chosen in picked],
            }})
        self.act(f"package:{job_type}", work)

    def cancel(self, target: str, ident: str) -> None:
        def work() -> None:
            if target == "task":
                self.api.send("DELETE", "/v1/tasks/" + quoted(ident))
            elif self.ask("Cancel this job? The app that sent it will be told it was cancelled."):
                self.api.send("DELETE", "/v1/jobs/" + quoted(ident))
        self.act(f"cancel:{ident}", work)

    def remove_queued(self, job_id: str) -> None:
        def work() -> None:
            if self.ask("Remove this job from the queue? It will not run, and the app that "
                        "sent it will be told it was removed."):
                self.api.send("DELETE", "/v1/queue/" + quoted(job_id))
        self.act(f"queue:{job_id}", work)

    def end_session(self, session_id: str) -> None:
        def work() -> None:
            if self.ask("End this app's session? What it is running finishes, nothing more "
                        "of its runs, and the app is told an operator ended it."):
                self.api.send("DELETE", "/v1/queue/" + quoted(session_id))
        self.act(f"session:{session_id}", work)

    def reset_voice(self, voice_id: str) -> None:
        def work() -> None:
            if self.ask(f"Go back to the version of {voice_id} that came with Crucible?"):
                self.api.send("DELETE", "/v1/voices/" + quoted(voice_id))
        self.act(f"voice:{voice_id}", work)

    def save_upstream(self, name: str, field: str, value: str) -> None:
        patch = {"upstreams": {name: {field: value.strip()} if value.strip() else None}}

        def work() -> None:
            self.docs["settings"] = self.api.send("PUT", "/v1/settings", patch)
        self.act(f"upstream:{name}", work)

    def save_allowance(self, gib_text: str) -> None:
        def work() -> None:
            try:
                value = round(float(gib_text) * screens.GIB)
            except ValueError:
                raise ApiError("allowance_not_a_number",
                               f"{gib_text!r} is not a number of GB; type one, like 3") from None
            self.docs["settings"] = self.api.send("PUT", "/v1/settings", {"desktop_allowance_bytes": value})
        self.act("allowance", work)

    def set_lan(self, on: bool) -> None:
        def work() -> None:
            report = self.host.set_lan(on, self.ask)
            if report.get("next"):
                self.notices["lan"] = str(report["next"])
            self.lan = self.host.lan_record()
        self.act("lan", work)

    def open_logs(self) -> None:
        self.act("logs", lambda: self.host.open_logs())

    def watch_view(self) -> screens.Progress | None:
        watch = self.watch
        return None if watch is None else watch.view()

    def home(self) -> screens.HomeView:
        if self.status is None:
            return screens.HomeView(headline="Looking for Crucible", tone=screens.IDLE,
                                    detail="Checking whether it is running")
        view = screens.home_view(self.status, self.doc("info"), self.doc("activity"),
                                 self.doc("capability"), self.doc("queue"),
                                 screens.network_fact(self.doc("setup"), self.lan,
                                                      self.host.lan_supported()))
        watch = self.watch_view()
        if watch is None or not self.running():
            return view
        return screens.HomeView(**{**view.__dict__, "work": (watch,) + view.work})

    def view(self, screen: str) -> Any:
        if screen == "home":
            return self.home()
        if not self.running():
            return self.home()
        if screen == "models":
            return screens.model_rows(self.doc("catalog"), self.doc("tasks"))
        if screen == "voices":
            return screens.voice_rows(self.doc("voices"), self.doc("catalog"), self.doc("tasks"),
                                      self.doc("info"))
        if screen == "packages":
            return screens.package_rows(self.doc("info"), self.doc("capability"), self.doc("tasks"))
        if screen == "activity":
            return screens.activity_view(self.doc("activity"), self.doc("tasks"), self.watch_view(),
                                         self.doc("queue"), self.wall())
        return screens.settings_view(self.doc("settings"), self.doc("setup"), self.lan,
                                     self.host.lan_supported())

    def screen_errors(self, screen: str) -> list[str]:
        return [screens.refusal_text(error) for name in NEEDS.get(screen, ())
                if (error := self.error(name)) is not None]
