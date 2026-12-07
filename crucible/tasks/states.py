from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable

from ..errors import CrucibleError
from ..jobs.base import CANCELLED, DONE, FAILED, RUNNING

TERMINAL_STATES = frozenset({DONE, FAILED, CANCELLED})

TASK_TYPES: tuple[str, ...] = (
    "pull",
    "install",
    "module",
    "engine",
    "engine-restart",
    "repair",
    "measure",
    "measure-climb",
)

HISTORY = 50


class TaskCancelled(CrucibleError):
    ...


class TaskFailedByHost(CrucibleError):

    def __init__(self, task: "Task") -> None:
        super().__init__(f"task {task.id} failed on the host")


@dataclass
class Task:

    id: str
    type: str
    request: dict[str, Any]
    created: str
    started: str
    state: str = RUNNING
    finished: str | None = None
    error: dict[str, str] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    # True when no more events will come (see Job.events_final); a task's stream then ends.
    events_final: bool = False
    unmet: list[dict[str, str]] = field(default_factory=list)
    # What a repair found and did (crucible/repair.py Report); None for every other type.
    result: dict[str, Any] | None = None
    cancel_requested: bool = False
    reason: str | None = None
    describe: Callable[["Task"], str | None] | None = None
    process: subprocess.Popen[str] | None = None
    # The secret this task's own steps send back to this server (CRU-45, updating.TaskSteps);
    # never shown, honoured only while the task runs.
    door_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.id,
            "type": self.type,
            "request": self.request,
            "state": self.state,
            "error": self.error,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "unmet": self.unmet,
            "result": self.result,
            "message": None if self.describe is None else self.describe(self),
        }

    def raise_if_cancelled(self) -> None:
        if self.cancel_requested:
            raise TaskCancelled(f"task {self.id} was cancelled")

    def reason_first(self) -> str:
        return "" if self.reason is None else f"{self.reason}. "


__all__ = [
    "CANCELLED",
    "DONE",
    "FAILED",
    "HISTORY",
    "RUNNING",
    "TASK_TYPES",
    "TERMINAL_STATES",
    "Task",
    "TaskCancelled",
    "TaskFailedByHost",
]
