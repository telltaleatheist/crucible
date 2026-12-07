from __future__ import annotations

import sys
import traceback
from pathlib import Path

from ..config import crucible_home
from ..errors import ConfigError
from .instance import FOCUS, Instance, signal
from .screens import install_line

LOG_NAME = "app.log"


def log_path(home: Path) -> Path:
    return home / LOG_NAME


def no_tk_message(exc: BaseException) -> str:
    return (
        f"app_no_tk: this Python cannot draw windows ({exc}). The Python that Crucible's "
        f"installer downloads can; run the installer again to get it:\n{install_line()}"
    )


def say(message: str) -> None:
    if sys.stderr is not None:
        print(f"crucible: {message}", file=sys.stderr)


def show_updating(home: Path) -> int:
    """Crucible is updating (CRU-46): say so in a small window until the update ends, instead
    of starting anything. Without Tk, say it on stderr."""
    from . import updatenotes

    found = updatenotes.updating(home)
    if found is None:
        return 0
    words = updatenotes.updating_words(found)
    try:
        import tkinter as tk
    except ImportError:
        say(words)
        return 0
    root = tk.Tk()
    root.title("Crucible")
    root.resizable(False, False)
    tk.Label(root, text=words, padx=24, pady=18, wraplength=360, justify="left").pack()
    tk.Button(root, text="OK", width=10, command=root.destroy).pack(pady=(0, 16))

    def watch() -> None:
        if updatenotes.updating(home) is None:
            root.destroy()
            return
        root.after(1000, watch)

    root.after(1000, watch)
    root.mainloop()
    return 0


def launch(home: Path) -> int:
    from . import updatenotes

    instance = Instance(home)
    if not instance.claim():
        signal(home, FOCUS)
        return 0
    if updatenotes.updating(home) is not None:
        # Opened while Crucible is updating: it says so and starts nothing (CRU-46).
        instance.close()
        return show_updating(home)
    try:
        try:
            from .window import run
        except ImportError as exc:
            say(no_tk_message(exc))
            return 1
        return run(home, instance)
    finally:
        instance.close()


def main(argv: list[str] | None = None) -> int:
    try:
        home = crucible_home()
    except ConfigError as exc:
        say(str(exc))
        return 1
    try:
        return launch(home)
    except Exception:
        log_path(home).write_text(traceback.format_exc(), encoding="utf-8")
        say(f"app_failed: the Crucible window stopped with an error. What happened is in {log_path(home)}")
        return 1
