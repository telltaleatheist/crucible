from __future__ import annotations

import contextlib
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Any

from .. import traylife
from . import screens, theme, views
from .api import LocalApi
from .controller import Controller
from .host import LocalHost
from .instance import FOCUS, QUIT, Instance
from .launchers import assets_dir
from .page import Page
from .widgets import PillButton, ScrollArea, Style

POLL_MS = 120
# The Update now button recolours every PULSE_MS while it shows, and checks every
# PULSE_IDLE_MS while the window is hidden (CRU-38).
PULSE_MS = 33
PULSE_IDLE_MS = 1000
REFRESH_MS = 2000
THEME_MS = 4000
SIDEBAR_WIDTH = 200
CONTENT_PAD = 36
WINDOWS_APP_ID = "Crucible.App"
DWM_DARK_TITLE = 20
MAC_REOPEN = "::tk::mac::ReopenApplication"
MAC_QUIT = "::tk::mac::Quit"


class Asker:
    """Questions from the controller's worker threads, answered on the window's thread:
    a yes/no, or which of an install's models to download."""

    def __init__(self) -> None:
        self.questions: queue.Queue = queue.Queue()

    def _wait(self, kind: str, payload: Any) -> dict[str, Any]:
        answer: dict[str, Any] = {}
        done = threading.Event()
        self.questions.put((kind, payload, answer, done))
        done.wait()
        return answer

    def __call__(self, question: str | screens.Question) -> bool:
        return bool(self._wait("yes", question).get("yes", False))

    def choose(self, question: str, options: list[screens.InstallOption]) -> list[str] | None:
        return self._wait("choose", (question, options)).get("picked")

    def answer_pending(self, root: tk.Tk) -> None:
        while not self.questions.empty():
            kind, payload, answer, done = self.questions.get_nowait()
            try:
                if kind == "yes":
                    answer["yes"] = question_dialog(root, payload)
                else:
                    answer["picked"] = choose_dialog(root, *payload)
            finally:
                done.set()


def question_dialog(root: tk.Misc, question: str | screens.Question) -> bool:
    """A modal question in Crucible's own look (not the system's message box): a bold title,
    plain lines, bullet points, and two pill buttons. True on the yes button only."""
    if isinstance(question, str):
        title, _, rest = question.partition("\n\n")
        question = screens.Question(title=title, lines=tuple(x for x in rest.split("\n\n") if x))
    palette = theme.current()
    style = Style(root, palette)
    top = tk.Toplevel(root, bg=palette.bg)
    top.title("Crucible")
    top.transient(root)
    top.resizable(False, False)
    dark_title_bar(top, palette.name == "dark")
    pad = style.px(24)
    wrap = style.px(440)
    tk.Label(top, text=question.title, font=style.font("section"), fg=palette.text, bg=palette.bg,
             justify="left", wraplength=wrap).pack(anchor="w", padx=pad, pady=(pad, style.px(10)))
    for line in question.lines:
        tk.Label(top, text=line, font=style.font("body"), fg=palette.text, bg=palette.bg,
                 justify="left", wraplength=wrap).pack(anchor="w", padx=pad, pady=(0, style.px(6)))
    for bullet in question.bullets:
        row = tk.Frame(top, bg=palette.bg)
        row.pack(anchor="w", fill="x", padx=pad, pady=(0, style.px(4)))
        tk.Label(row, text="•", font=style.font("body"), fg=palette.ember,
                 bg=palette.bg).pack(side="left", anchor="n", padx=(style.px(4), style.px(8)))
        tk.Label(row, text=bullet, font=style.font("body"), fg=palette.text, bg=palette.bg,
                 justify="left", wraplength=wrap - style.px(24)).pack(side="left", anchor="w")
    for line in question.after:
        tk.Label(top, text=line, font=style.font("small"), fg=palette.muted, bg=palette.bg,
                 justify="left", wraplength=wrap).pack(anchor="w", padx=pad, pady=(style.px(8), 0))
    result = {"yes": False}

    def yes() -> None:
        result["yes"] = True
        top.destroy()

    buttons = tk.Frame(top, bg=palette.bg)
    buttons.pack(fill="x", padx=pad, pady=(style.px(18), pad))
    PillButton(buttons, style, question.yes, yes, kind="primary").pack(side="right")
    if question.no:
        PillButton(buttons, style, question.no, top.destroy).pack(side="right", padx=(0, style.px(8)))
    top.bind("<Return>", lambda _e: yes())
    top.bind("<Escape>", lambda _e: top.destroy())
    top.protocol("WM_DELETE_WINDOW", top.destroy)
    top.update_idletasks()
    x = root.winfo_rootx() + max(0, (root.winfo_width() - top.winfo_reqwidth()) // 2)
    y = root.winfo_rooty() + max(0, (root.winfo_height() - top.winfo_reqheight()) // 3)
    top.geometry(f"+{x}+{y}")
    top.grab_set()
    top.focus_set()
    root.wait_window(top)
    return result["yes"]


def choose_dialog(root: tk.Misc, question: str,
                  options: list[screens.InstallOption]) -> list[str] | None:
    """A modal checklist: the ticked models' ids on Install, None on Cancel or close."""
    palette = theme.current()
    top = tk.Toplevel(root, bg=palette.bg)
    top.title("Crucible")
    top.transient(root)
    top.resizable(False, False)
    plain = {"bg": palette.bg, "fg": palette.text, "justify": "left"}
    tk.Label(top, text=question, wraplength=520, **plain).pack(anchor="w", padx=20, pady=(18, 12))
    ticked: dict[str, tk.BooleanVar] = {}
    for option in options:
        var = tk.BooleanVar(master=top, value=option.checked)
        tk.Checkbutton(top, text=option.label, variable=var, anchor="w",
                       state="normal" if option.enabled else "disabled",
                       bg=palette.bg, fg=palette.text, selectcolor=palette.entry,
                       activebackground=palette.bg, activeforeground=palette.text,
                       disabledforeground=palette.muted).pack(fill="x", padx=20)
        tk.Label(top, text=option.detail, wraplength=480, bg=palette.bg, fg=palette.muted,
                 justify="left").pack(anchor="w", padx=44, pady=(0, 8))
        if option.enabled:
            ticked[option.id] = var
    if not options:
        tk.Label(top, text="It has no models to download on this server.", **plain).pack(
            anchor="w", padx=20)
    result: dict[str, list[str]] = {}

    def install() -> None:
        result["picked"] = [model for model, var in ticked.items() if var.get()]
        top.destroy()

    buttons = tk.Frame(top, bg=palette.bg)
    buttons.pack(fill="x", padx=20, pady=(8, 18))
    tk.Button(buttons, text="Install", command=install, default="active").pack(side="right")
    tk.Button(buttons, text="Cancel", command=top.destroy).pack(side="right", padx=(0, 8))
    top.protocol("WM_DELETE_WINDOW", top.destroy)
    top.grab_set()
    root.wait_window(top)
    return result.get("picked")


def prepare_windows() -> None:
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def dark_title_bar(root: tk.Tk, dark: bool) -> None:
    if sys.platform != "win32":
        return
    import ctypes

    try:
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        value = ctypes.c_int(1 if dark else 0)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, DWM_DARK_TITLE, ctypes.byref(value),
                                                   ctypes.sizeof(value))
        if root.state() != "withdrawn":
            root.withdraw()
            root.deiconify()
    except (AttributeError, OSError):
        pass


class App:
    def __init__(self, root: tk.Tk, controller: Controller, asker: Asker, home: Path | None = None) -> None:
        self.root = root
        self.home = home
        self.c = controller
        self.asker = asker
        self.heard: queue.Queue = queue.Queue()
        self.screen = "home"
        self.shown: tuple | None = None
        self.palette = theme.current()
        self.icons = [tk.PhotoImage(file=str(assets_dir() / f"icon-{size}.png")) for size in (256, 64, 32, 16)]
        self.root.iconphoto(True, *self.icons)
        self.logo = tk.PhotoImage(file=str(assets_dir() / "icon-32.png"))
        self.actions = views.Actions(controller, self.go, self.copy)
        self.bind_window_manager()
        self.build()

    def bind_window_manager(self) -> None:
        self.root.protocol("WM_DELETE_WINDOW", self.close_button)
        if sys.platform == "darwin":
            self.root.createcommand(MAC_REOPEN, self.show)
            self.root.createcommand(MAC_QUIT, self.quit_with_tray)

    def tray_can_reopen(self) -> bool:
        return self.home is not None and traylife.running_pid(self.home) is not None

    def close_button(self) -> None:
        if sys.platform == "darwin" or self.tray_can_reopen():
            self.root.withdraw()
        else:
            self.root.destroy()

    def show(self) -> None:
        controller = getattr(self, "c", None)  # absent on a window still being built
        if controller is not None:
            controller.check_for_update()
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(200, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()

    def quit_with_tray(self) -> None:
        if self.home is not None:
            with contextlib.suppress(OSError):
                traylife.ask_to_close(self.home)
        self.root.destroy()

    def build(self) -> None:
        for child in self.root.winfo_children():
            child.destroy()
        self.style = Style(self.root, self.palette)
        self.root.configure(bg=self.palette.bg)
        self.root.update_idletasks()
        dark_title_bar(self.root, self.palette.name == "dark")
        self.sidebar = tk.Frame(self.root, bg=self.palette.sidebar, width=self.style.px(SIDEBAR_WIDTH))
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        self.scroll = ScrollArea(self.root, self.style)
        self.scroll.pack(side="left", fill="both", expand=True)
        self.shown = None
        self.draw_sidebar()

    def draw_sidebar(self) -> None:
        for child in self.sidebar.winfo_children():
            child.destroy()
        p, s = self.palette, self.style
        brand = tk.Frame(self.sidebar, bg=p.sidebar)
        brand.pack(fill="x", padx=s.px(18), pady=(s.px(22), s.px(18)))
        tk.Label(brand, image=self.logo, bg=p.sidebar).pack(side="left")
        tk.Label(brand, text="Crucible", font=s.font("brand"), fg=p.text, bg=p.sidebar).pack(
            side="left", padx=(s.px(10), 0))
        for key, title in views.SCREENS:
            self.nav_item(key, title)
        self.update_button()

    # ---- "Update now" (CRU-38): shown only when a newer release can be installed --------------

    def update_button(self) -> None:
        latest = self.c.update_available()
        pending = self.c.update_pending()
        checking = "update" in self.c.busy
        self.update_shown = (latest, pending, checking)
        self.update_label = None
        p, s = self.palette, self.style
        if latest is None:
            # Crucible runs all the time, so the person asks (Owen, 2026-12-07): a quiet
            # "Check for updates" that turns into the pulsing button when one is found.
            text = "Checking for updates…" if checking else "Check for updates"
            quiet = tk.Label(self.sidebar, text=text, font=s.font("nav"), anchor="w",
                             cursor="arrow" if checking else "hand2", fg=p.muted, bg=p.sidebar,
                             padx=s.px(12), pady=s.px(7))
            quiet.pack(fill="x", side="bottom", padx=s.px(10), pady=(0, s.px(14)))
            if not checking:
                quiet.bind("<Button-1>", lambda _e: self.c.check_now())
                quiet.bind("<Enter>", lambda _e: quiet.configure(fg=p.ember))
                quiet.bind("<Leave>", lambda _e: quiet.configure(fg=p.muted))
            return
        # CRU-45: while an update waits for the work to finish, the button says so; pressing
        # it offers to cancel.
        text = "Updating after this job" if pending else f"Update to {latest}"
        label = tk.Label(self.sidebar, text=text, font=s.font("nav"),
                         anchor="w", cursor="hand2", fg="#ffffff", bg=p.ember,
                         padx=s.px(12), pady=s.px(7))
        label.pack(fill="x", side="bottom", padx=s.px(10), pady=(0, s.px(14)))
        label.bind("<Button-1>", lambda _e: self.c.update_now())
        self.update_label = label
        self.pulse()

    def pulse(self) -> None:
        """Recolour the button from the clock every PULSE_MS; stop when it is gone or the
        window is hidden (it resumes when the window shows again, through draw_sidebar)."""
        label = getattr(self, "update_label", None)
        if label is None or not label.winfo_exists():
            return
        if self.root.state() == "withdrawn":
            self.root.after(PULSE_IDLE_MS, self.pulse)
            return
        level = theme.pulse_level(int(time.monotonic() * 1000))
        label.configure(bg=theme.pulse_colour(self.palette.ember, level))
        self.root.after(PULSE_MS, self.pulse)

    def nav_item(self, key: str, title: str) -> None:
        p, s = self.palette, self.style
        chosen = key == self.screen
        fill = p.selected if chosen else p.sidebar
        item = tk.Label(self.sidebar, text=title, font=s.font("nav"), anchor="w", cursor="hand2",
                        fg=p.text if chosen else p.muted, bg=fill, padx=s.px(12), pady=s.px(7))
        item.pack(fill="x", padx=s.px(10), pady=s.px(1))
        item.bind("<Button-1>", lambda _e: self.go(key))
        if not chosen:
            item.bind("<Enter>", lambda _e: item.configure(fg=p.text))
            item.bind("<Leave>", lambda _e: item.configure(fg=p.muted))

    def go(self, screen: str) -> None:
        self.screen = screen
        self.draw_sidebar()
        self.shown = None
        self.render(scroll_top=True)
        self.c.refresh(screen)

    def copy(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()

    def typing(self) -> bool:
        focus = self.root.focus_get()
        return isinstance(focus, tk.Entry)

    def signature(self) -> tuple:
        view = self.c.view(self.screen)
        return (self.screen, repr(view), repr(sorted(self.c.notices.items())), repr(sorted(self.c.busy)),
                repr(self.c.watch_view()), repr(self.c.screen_errors(self.screen)))

    def render(self, scroll_top: bool = False) -> None:
        signature = self.signature()
        if signature == self.shown or (self.typing() and self.shown is not None and not scroll_top):
            return
        self.shown = signature
        top = 0.0 if scroll_top else self.scroll.top()
        for child in self.scroll.inner.winfo_children():
            child.destroy()
        body = tk.Frame(self.scroll.inner, bg=self.palette.bg)
        body.pack(fill="both", expand=True, padx=self.style.px(CONTENT_PAD), pady=(0, self.style.px(28)))
        views.draw(Page(body, self.style), self.screen, self.c.view(self.screen), self.actions)
        self.scroll.restore(top)

    def poll(self) -> None:
        if self.c.check_updated():
            self.show()  # the person pressed Update now: the window says it is done (CRU-46)
        if (self.c.update_available(), self.c.update_pending(), "update" in self.c.busy) != getattr(
                self, "update_shown", None):
            self.draw_sidebar()
        self.asker.answer_pending(self.root)
        while not self.heard.empty():
            self.hear(self.heard.get_nowait())
        self.render()
        self.root.after(POLL_MS, self.poll)

    def hear(self, word: str) -> None:
        if word == QUIT:
            self.root.destroy()
            return
        if word == FOCUS:
            self.show()

    def tick(self) -> None:
        self.c.refresh(self.screen)
        self.root.after(REFRESH_MS, self.tick)

    def watch_theme(self) -> None:
        palette = theme.current()
        if palette != self.palette:
            self.palette = palette
            self.build()
        self.root.after(THEME_MS, self.watch_theme)

    def start(self) -> None:
        self.c.refresh(self.screen)
        self.root.after(POLL_MS, self.poll)
        self.root.after(REFRESH_MS, self.tick)
        self.root.after(THEME_MS, self.watch_theme)


def make_root() -> tk.Tk:
    prepare_windows()
    root = tk.Tk(className="Crucible")
    root.title("Crucible")
    scale = max(1.0, root.winfo_fpixels("1i") / 96.0) if sys.platform == "win32" else 1.0
    root.geometry(f"{round(920 * scale)}x{round(640 * scale)}")
    root.minsize(round(760 * scale), round(520 * scale))
    return root


def run(home: Path, instance: Instance, root: Any = None) -> int:
    root = root if root is not None else make_root()
    asker = Asker()
    controller = Controller(LocalApi(), LocalHost(home), asker, choose=asker.choose)
    controller.app_home = home
    app = App(root, controller, asker, home)
    instance.serve(app.heard.put)
    app.start()
    root.mainloop()
    return 0
