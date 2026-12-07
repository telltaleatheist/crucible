"""updatekit: one update library for Owen's Python apps (Crucible first).

Owen, 2026-12-07: "just write an update library that can be shared between python apps".
It reads the apps catalog (where each app's releases are), asks for the newest release,
downloads its file, checks it against the release's SHA256SUMS and runs its install detached,
writing a log the app reads back. It never decides to update on its own and names no app:
an app is one catalog entry plus the hooks it supplies. Standard library only.
"""
from .catalog import App, Catalog, CatalogError, Home, fetch, problems, read, this_platform
from .install import Hooks, Updater, UpdateRefused, sums_line
from .releases import Release, Source, UpdateCheck, check

__version__ = "0.1.0"

__all__ = [
    "App",
    "Catalog",
    "CatalogError",
    "Home",
    "Hooks",
    "Release",
    "Source",
    "UpdateCheck",
    "UpdateRefused",
    "Updater",
    "check",
    "fetch",
    "problems",
    "read",
    "sums_line",
    "this_platform",
]
