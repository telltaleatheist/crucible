from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass

THEME_ENV = "CRUCIBLE_APP_THEME"

DEFAULTS_SECONDS = 2


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    sidebar: str
    text: str
    muted: str
    line: str
    card: str
    selected: str
    primary: str
    primary_text: str
    secondary: str
    secondary_text: str
    ember: str
    track: str
    ok: str
    warn: str
    bad: str
    notice_bg: str
    entry: str


LIGHT = Palette(
    name="light", bg="#ffffff", sidebar="#f6f6f6", text="#111111", muted="#6e6e73",
    line="#ececec", card="#fafafa", selected="#e9e9eb", primary="#111111", primary_text="#ffffff",
    secondary="#efeff1", secondary_text="#111111", ember="#d66a30", track="#ececec",
    ok="#1f8a3b", warn="#b25e00", bad="#c62828", notice_bg="#fff4f0", entry="#ffffff",
)

DARK = Palette(
    name="dark", bg="#1b1b1c", sidebar="#141415", text="#f2f2f2", muted="#9b9ba1",
    line="#2c2c2e", card="#222224", selected="#2c2c2e", primary="#f2f2f2", primary_text="#111111",
    secondary="#2c2c2e", secondary_text="#f2f2f2", ember="#e07a42", track="#2f2f31",
    ok="#4cc26a", warn="#e0a045", bad="#ff6b6b", notice_bg="#33201a", entry="#262628",
)

TONES = ("ok", "warn", "bad")


def tone_colour(palette: Palette, tone: str) -> str:
    return getattr(palette, tone) if tone in TONES else palette.muted


def windows_dark() -> bool:
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return value == 0
    except OSError:
        return False


def mac_dark() -> bool:
    try:
        said = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"],
                              capture_output=True, text=True, timeout=DEFAULTS_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return False
    return said.stdout.strip().lower() == "dark"


def os_is_dark(platform: str = sys.platform) -> bool:
    if platform == "win32":
        return windows_dark()
    if platform == "darwin":
        return mac_dark()
    return False


def current(platform: str = sys.platform, env: dict | None = None) -> Palette:
    wanted = (env if env is not None else os.environ).get(THEME_ENV, "").lower()
    if wanted in ("light", "dark"):
        return DARK if wanted == "dark" else LIGHT
    return DARK if os_is_dark(platform) else LIGHT


# The Update now button's pulse (CRU-38), at the MW3 launcher's speed: mw3-re
# src/frontend/sdl/launcher_ui.cpp `update_pulse` and `update_pulse_rgb`, a 2 s sine driven by
# the clock (not the frame count), mixing linearly from a low colour to a high one. The
# launcher runs amber; Crucible runs its own ember, from about 65 % of it up to it (Owen,
# 2026-12-07: "it should pulse a color. orange maybe, since thats the theme color").
PULSE_PERIOD_MS = 2000
PULSE_LOW = 0.65


def pulse_level(ms: int) -> float:
    import math

    return 0.5 - 0.5 * math.cos(2 * math.pi * (ms % PULSE_PERIOD_MS) / PULSE_PERIOD_MS)


def pulse_colour(high: str, level: float, low_fraction: float = PULSE_LOW) -> str:
    """`high` (#rrggbb) at `level` of the pulse: low_fraction of it at 0, all of it at 1."""
    red, green, blue = (int(high[index:index + 2], 16) for index in (1, 3, 5))
    scale = low_fraction + (1 - low_fraction) * level
    return "#{:02x}{:02x}{:02x}".format(*(round(part * scale) for part in (red, green, blue)))
