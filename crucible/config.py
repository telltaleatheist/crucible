from __future__ import annotations

import ipaddress
import os
import re
import secrets
import socket
import stat
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import tomli_w

from .backend import CPU_VENDOR
from .capabilityrecord import DESKTOP_BASES, CapabilityRecord, CapabilityRow
from .classnames import (
    PACKAGE_NAMES,
    RETIRED_CLASSES,
    RETIRED_CLASSES_DATE,
    RETIRED_CLASSES_REASON,
    ROUTABLE_CLASSES,
    SELECTABLE_CLASSES,
)
from .errors import ConfigError
from .narratorengines import (
    DRAMA3,
    DRAMA3_MLX_MAX_NUM_SEQS,
    ESTIMATE_BASES,
    NARRATOR_ENGINE_SAMPLING,
    SERVING_ENVS,
    EngineFootprint,
)
from .tomltable import check_table
from .upstreamrecord import UPSTREAM_FIELD, UPSTREAM_NAMES, UpstreamRecord

CRUCIBLE_HOME_ENV = "CRUCIBLE_HOME"
DEFAULT_HOST = "127.0.0.1"

DEFAULT_OPEN_PAIRING = True

# `[auth] mode`: whether a caller must present this server's bearer token. Owen, 2026-10-11:
# "lets make it so b sides and any other claude agent is capable of making calls to crucible
# without requiring the access token. claude doesnt like handling access tokens and it isnt
# necessary anyway since we're behind a firewall. ollama doesnt require access tokens for
# calling its api". `none` is Ollama's behaviour: every route answers without a header, and a
# bearer that IS sent is ignored, right or wrong, so a client that stored a token keeps working.
AUTH_TOKEN = "token"
AUTH_NONE = "none"
AUTH_MODES = (AUTH_TOKEN, AUTH_NONE)
# A config written before the key existed keeps today's lock, so nothing opens on an upgrade.
DEFAULT_AUTH_MODE = AUTH_TOKEN
# What a NEW `crucible init` writes: Ollama's behaviour, by Owen's ruling above.
INIT_AUTH_MODE = AUTH_NONE

DEFAULT_RETENTION_DAYS = 7

DEFAULT_INSTALL_ON_SUBMIT = True
# `[jobs] side_lane` (CRU-48): a second job may run beside the one on the lane when its
# measured peak fits what is free and the GPU is not pinned. On unless turned off.
DEFAULT_SIDE_LANE = True

DEFAULT_ENABLE_IMAGE = False

DEFAULT_ENABLE_AUDIO = False

DEFAULT_ENABLE_SEGMENT = False
DEFAULT_ENABLE_VIDEO = False

DEFAULT_ENABLE_SCORE = False

DEFAULT_MAX_SESSION_HOLD_S = 0

DEFAULT_PORT = 7100
TOKEN_BYTES = 32

# The most a card's desktop is ever reserved without being stated: the cap on a measured
# reserve (ladder.desktop_allowance_from), and an unmeasured large card's default.
DEFAULT_DESKTOP_ALLOWANCE_BYTES = 3 * 1024 ** 3

# An unmeasured card's reserve scales with the card (Owen, 2026-10-09: "we shouldnt plan to
# hit the 8 gb wall, but we can get pretty close in most cases"; docs/VERB-SIZING.md 1b).
# An eighth agrees with both cards measured: owens-pc's 24 GiB 3090 Ti at the 3 GiB cap,
# and Victoria's 8 GiB laptop at 1 GiB. A flat 3 GiB left an 8 GiB card 5 GiB.
CARD_DESKTOP_ALLOWANCE_FRACTION = 0.125

# Never less than the smallest reserve a measurement can give: peak + max(peak, 1 GiB).
MIN_CARD_DESKTOP_ALLOWANCE_BYTES = 1 * 1024 ** 3

MLX_DESKTOP_ALLOWANCE_FRACTION = 0.25


def default_desktop_allowance_bytes(
    backend_kind: str, total_bytes: int, gpu_vendor: str
) -> int:
    """The reserve for a desktop nobody measured. Unified memory and a CPU build share
    their pool with the whole OS: a quarter of unified memory, and the flat 3 GiB of
    system memory. A card holds only the desktop's share of VRAM: an eighth of it,
    between 1 GiB and 3 GiB."""
    if backend_kind == "mlx-darwin":
        return int(total_bytes * MLX_DESKTOP_ALLOWANCE_FRACTION)
    if gpu_vendor == CPU_VENDOR:
        return DEFAULT_DESKTOP_ALLOWANCE_BYTES
    scaled = int(total_bytes * CARD_DESKTOP_ALLOWANCE_FRACTION)
    return min(DEFAULT_DESKTOP_ALLOWANCE_BYTES, max(MIN_CARD_DESKTOP_ALLOWANCE_BYTES, scaled))


WINDOWS_HOME_DIRNAME = "Crucible"


def crucible_home() -> Path:
    override = os.environ.get(CRUCIBLE_HOME_ENV)
    if override is not None and override != "":
        return Path(override).expanduser()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        if local is None or local == "":
            raise ConfigError(
                "%LOCALAPPDATA% is not set, so this Windows host cannot say "
                f"where Crucible's home is. Set {CRUCIBLE_HOME_ENV} to a "
                "directory on a disk with room for the weights"
            )
        return Path(local) / WINDOWS_HOME_DIRNAME
    return Path.home() / ".crucible"


def config_path(home: Path | None = None) -> Path:
    return (home if home is not None else crucible_home()) / "config.toml"


def mint_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def default_server_name() -> str:
    return f"crucible@{socket.gethostname()}"


@dataclass(frozen=True)
class RouteRecord:

    capability: str
    model: str


@dataclass(frozen=True)
class LocalModelRecord:

    capability: str
    model: str


@dataclass(frozen=True)
class Config:
    path: Path
    home: Path
    name: str
    host: str
    port: int
    token: str
    backend_kind: str
    enable_echo: bool
    enable_llm: bool
    enable_asr: bool
    enable_tts: bool
    enable_align: bool
    enable_rvc: bool
    enable_denoise: bool
    desktop_allowance_bytes: int
    desktop_allowance_basis: str
    enable_image: bool = DEFAULT_ENABLE_IMAGE
    enable_audio: bool = DEFAULT_ENABLE_AUDIO
    enable_segment: bool = DEFAULT_ENABLE_SEGMENT
    enable_video: bool = DEFAULT_ENABLE_VIDEO
    enable_score: bool = DEFAULT_ENABLE_SCORE
    advertise: tuple[str, ...] = ()
    tailscale_advertise: tuple[str, ...] = ()
    lan_advertise: tuple[str, ...] = ()
    # Web origins whose pages may call this server (crucible/api/cors.py): exact
    # `scheme://host[:port]`, empty unless configured.
    cors_origins: tuple[str, ...] = ()
    open_pairing: bool = True
    # `[auth] mode` (AUTH_MODES). The token above is kept either way: `none` stops asking
    # for it, and turning `token` back on needs no new one.
    auth: str = DEFAULT_AUTH_MODE
    retention_days: int = DEFAULT_RETENTION_DAYS
    desktop_allowance_note: str = ""
    install_on_submit: bool = DEFAULT_INSTALL_ON_SUBMIT
    side_lane: bool = DEFAULT_SIDE_LANE
    # `[gpu] check_s` (CRU-67): how often the GPU tracker looks at its marks' processes.
    gpu_check_s: int = 30
    capability: CapabilityRecord | None = None
    routes: tuple[RouteRecord, ...] = ()
    upstreams: tuple[UpstreamRecord, ...] = ()
    local_models: tuple[LocalModelRecord, ...] = ()
    tts_engines: tuple[EngineFootprint, ...] = ()
    max_session_hold_s: int = DEFAULT_MAX_SESSION_HOLD_S
    # `[audio] low_vram`: hold only the part of an audio model a stage uses on the card
    # (crucible/jobs/audio/yue2_worker.py), for a card too small to hold it whole. Only
    # models whose manifest declares a low-VRAM figure honour it. This is the value every
    # reader acts on; who decided it is audio_low_vram_auto.
    audio_low_vram: bool = False
    # True: Crucible decides `[audio] low_vram` from the card (crucible/lowvram.py), and
    # may change it whenever the card is decided again. False: a person set it, and
    # nothing but a person changes it.
    audio_low_vram_auto: bool = True
    # `[llm.concurrency]`: model id -> how many requests that model's engine runs at
    # once on this server, below what its manifest states (crucible/engines/__init__.py,
    # with_concurrency). A person's setting; nothing writes it but `crucible models
    # concurrency`. Read when the model loads.
    llm_concurrency: tuple[tuple[str, int], ...] = ()
    # The optional packages installed here (`[packages] <name> = true`; classnames
    # PACKAGE_NAMES). Written by `crucible install <package>`, read by every verb whose
    # models are in one.
    packages: frozenset[str] = frozenset()
    # `[catalog] removed_models`: the models a person removed on this machine
    # (crucible/removedmodels.py). No automatic pick takes one and install-on-submit never
    # pulls one back; an explicit pull clears it.
    removed_models: frozenset[str] = frozenset()
    # What this load dropped because it names a retired capability class
    # (classnames.RETIRED_CLASSES): "[routes] translate", "[capability] row clean", ...
    # Empty on a file that names none. A write from this Config leaves them out of the
    # file; rewrite_retired is the one write made only for that.
    retired_dropped: tuple[str, ...] = ()
    stamp: tuple[int, int] | None = None

    def follow_file(self) -> bool:
        try:
            current = self.path.stat()
        except FileNotFoundError as exc:
            raise ConfigError(
                f"{self.path} is gone from under a running server; the last "
                "document read from it is still being served"
            ) from exc
        seen = (current.st_mtime_ns, current.st_size)
        if seen == self.stamp:
            return False
        self.adopt(load_config(self.home))
        return True

    def engine_footprint(self, narrator_engine: str) -> EngineFootprint | None:
        for entry in self.tts_engines:
            if entry.engine == narrator_engine:
                return entry
        return None

    def concurrency_for(self, model: str) -> int | None:
        for entry, width in self.llm_concurrency:
            if entry == model:
                return width
        return None

    def route_model(self, capability: str) -> str | None:
        for entry in self.routes:
            if entry.capability == capability:
                return entry.model
        return None

    def local_model(self, capability: str) -> str | None:
        for entry in self.local_models:
            if entry.capability == capability:
                return entry.model
        return None

    def upstream(self, name: str) -> UpstreamRecord | None:
        for entry in self.upstreams:
            if entry.name == name:
                return entry
        return None

    def classes_routed_to(self, name: str) -> tuple[str, ...]:
        return tuple(
            entry.capability
            for entry in self.routes
            if entry.model.partition("/")[0] == name
        )

    def adopt(self, fresh: "Config") -> None:
        if fresh.path != self.path or fresh.home != self.home:
            raise ConfigError(
                f"refusing to adopt a config from {fresh.path} into the one this "
                f"server loaded from {self.path}. A reload re-reads THIS server's "
                "own file; a different file is a different server"
            )
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, getattr(fresh, name))

    @property
    def jobs_dir(self) -> Path:
        return self.home / "jobs"

    @property
    def uploads_dir(self) -> Path:
        return self.home / "uploads"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"


def _open_pairing(table: dict[str, Any]) -> bool:
    auth = table.get("auth")
    if not isinstance(auth, dict) or "open_pairing" not in auth:
        return DEFAULT_OPEN_PAIRING
    value = auth["open_pairing"]
    if not isinstance(value, bool):
        raise ConfigError(
            "config [auth] open_pairing: must be true or false, not "
            f"{value!r}. A quoted string here would read as true and open a "
            "door you meant to close"
        )
    return value


def check_auth_mode(value: Any, where: str = "config [auth] mode") -> str:
    if value not in AUTH_MODES:
        raise ConfigError(
            f"{where}: {value!r} is not one of {list(AUTH_MODES)}. \"token\" asks every "
            "caller for this server's bearer token; \"none\" asks for nothing, like Ollama"
        )
    return value


def _auth_mode(table: dict[str, Any]) -> str:
    auth = table.get("auth")
    if not isinstance(auth, dict) or "mode" not in auth:
        return DEFAULT_AUTH_MODE
    return check_auth_mode(auth["mode"])


def _kept_auth_mode(home: Path) -> str | None:
    """`[auth] mode` as the file on disk has it, or None when it has none: a rewrite that
    was not asked to change it writes it back exactly, and a file without the key stays
    without it (so it keeps meaning DEFAULT_AUTH_MODE)."""
    try:
        with open(config_path(home), "rb") as handle:
            auth = tomllib.load(handle).get("auth")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(auth, dict) or "mode" not in auth:
        return None
    return check_auth_mode(auth["mode"])


def _retention_days(table: dict[str, Any]) -> int:
    section = table.get("jobs")
    if section is None:
        raise ConfigError("config is missing the [jobs] section")
    if "retention_days" not in section:
        return DEFAULT_RETENTION_DAYS
    return check_retention_days(_require(table, "jobs", "retention_days", int))


def _desktop_basis(table: dict[str, Any]) -> str:
    value = _require(table, "accelerator", "desktop_allowance_basis", str)
    if value not in DESKTOP_BASES:
        raise ConfigError(
            f"config [accelerator] desktop_allowance_basis: {value!r} is not one of "
            f"{list(DESKTOP_BASES)}"
        )
    return value


def _desktop_note(table: dict[str, Any]) -> str:
    section = table.get("accelerator") or {}
    if "desktop_allowance_note" not in section:
        return ""
    return _require(table, "accelerator", "desktop_allowance_note", str)


def _max_session_hold_s(table: dict[str, Any]) -> int:
    """`[queue] max_session_hold_s`: how long one queue session may hold the server.
    Absent or 0 is no limit; a session stays open while its client keeps using it."""
    section = table.get("queue")
    if section is None or "max_session_hold_s" not in section:
        return DEFAULT_MAX_SESSION_HOLD_S
    return check_max_session_hold_s(_require(table, "queue", "max_session_hold_s", int))


def _removed_models(table: dict[str, Any]) -> frozenset[str]:
    """`[catalog] removed_models = ["<model id>", ...]`: the models a person removed here
    (crucible/removedmodels.py). Not a writer-owned table, so `crucible install` carries
    it as it is; removedmodels writes it through rewrite_config(unowned=)."""
    section = table.get("catalog")
    if section is None:
        return frozenset()
    if not isinstance(section, dict):
        raise ConfigError("config [catalog] must be a table")
    removed = section.get("removed_models", [])
    if not isinstance(removed, list) or not all(isinstance(m, str) for m in removed):
        raise ConfigError(
            "config [catalog] removed_models must be a list of model ids, e.g. "
            f'removed_models = ["qwen3.8-27b-4bit"]; got {removed!r}'
        )
    return frozenset(removed)


def _packages(table: dict[str, Any]) -> frozenset[str]:
    """`[packages]`: the optional packages installed here, `<name> = true`. Not a
    writer-owned table, so `crucible install` carries it as it is; `crucible install
    <package>` sets its key through rewrite_config(unowned=)."""
    section = table.get("packages")
    if section is None:
        return frozenset()
    if not isinstance(section, dict):
        raise ConfigError("config [packages] must be a table of package = true|false")
    unknown = sorted(set(section) - set(PACKAGE_NAMES))
    if unknown:
        raise ConfigError(
            f"config [packages] names {unknown}; this build's packages are "
            f"{list(PACKAGE_NAMES)}"
        )
    for name, value in section.items():
        if not isinstance(value, bool):
            raise ConfigError(
                f"config [packages] {name} = {value!r}: it is true when the package is "
                "installed here, false or absent when it is not"
            )
    return frozenset(name for name, value in section.items() if value)


@dataclass(frozen=True)
class AudioLowVram:
    """`[audio] low_vram` and who decided it.

    In the file: `low_vram = true|false` alone is a person's choice, and nothing but a
    person changes it. `low_vram = true` with `low_vram_auto = true` is Crucible's,
    written because this card cannot hold a splittable model whole. Neither key is
    Crucible's too, and off. Readers act on `on`; only crucible/lowvram.py decides an
    `auto` one.
    """

    on: bool
    auto: bool


def _audio_low_vram(table: dict[str, Any]) -> AudioLowVram:
    """[audio] is not a writer-owned table, so `crucible install` carries it as it is
    (_unowned_tables); write_config(audio_low_vram=) sets these two keys and keeps the
    rest of it."""
    section = table.get("audio") or {}
    if "low_vram_auto" in section:
        auto = _require(table, "audio", "low_vram_auto", bool)
        if "low_vram" not in section:
            raise ConfigError(
                "config [audio] low_vram_auto is set and low_vram is not. "
                "low_vram_auto only says that Crucible wrote low_vram; delete it, or "
                "run `crucible audio low-vram auto` to let Crucible decide"
            )
    else:
        auto = "low_vram" not in section
    if "low_vram" not in section:
        return AudioLowVram(on=False, auto=True)
    return AudioLowVram(on=_require(table, "audio", "low_vram", bool), auto=auto)


def _llm_concurrency(table: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    """[llm] is not a writer-owned table, so `crucible install` carries it as it is
    (_unowned_tables); write_config(llm_concurrency=) sets its `concurrency` table and
    keeps the rest of [llm]."""
    section = table.get("llm") or {}
    if "concurrency" not in section:
        return ()
    widths = section["concurrency"]
    if not isinstance(widths, dict):
        raise ConfigError(
            "config [llm] concurrency must be a table of model id = requests at once, "
            f'e.g. [llm.concurrency] "qwen3.8-27b-8bit" = 4; got {widths!r}'
        )
    entries: list[tuple[str, int]] = []
    for model, width in sorted(widths.items()):
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ConfigError(
                f"config [llm.concurrency] {model!r} = {width!r}: it is how many "
                "requests the model runs at once, a whole number of 1 or more. "
                f"`crucible models concurrency {model} default` removes it"
            )
        entries.append((model, width))
    return tuple(entries)


def _install_on_submit(table: dict[str, Any]) -> bool:
    section = table.get("jobs")
    if section is None:
        raise ConfigError("config is missing the [jobs] section")
    if "install_on_submit" not in section:
        return DEFAULT_INSTALL_ON_SUBMIT
    return _require(table, "jobs", "install_on_submit", bool)


def _gpu_check_s(table: dict[str, Any]) -> int:
    value = table.get("gpu", {}).get("check_s", 30)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 3600:
        raise ConfigError(f"config [gpu] check_s must be a whole number of seconds, 1 to 3600, not {value!r}")
    return value


def _optional_jobs_flag(table: dict[str, Any], key: str, default: bool) -> bool:
    if key not in table.get("jobs", {}):
        return default
    return _require(table, "jobs", key, bool)


def _kept_jobs_flag(home: Path, key: str, default: bool) -> bool:
    try:
        with open(config_path(home), "rb") as handle:
            value = tomllib.load(handle).get("jobs", {}).get(key)
    except (OSError, tomllib.TOMLDecodeError):
        return default
    return value if isinstance(value, bool) else default


def job_type_on_or_unknown(home: Path, job_type: str) -> bool:
    """Whether `[jobs] enable_<job_type>` is on in the config at `home`, answering True
    when the file cannot say (missing, unreadable, or without the key): a caller that
    stays quiet about an off type must not go quiet because the config is broken."""
    return _kept_jobs_flag(home, f"enable_{job_type}", True)


def _advertised(table: dict[str, Any]) -> tuple[str, ...]:
    server = table.get("server")
    if not isinstance(server, dict) or "advertise" not in server:
        return ()
    raw = server["advertise"]
    if not isinstance(raw, list) or not all(isinstance(entry, str) for entry in raw):
        raise ConfigError(
            "config [server] advertise: must be a list of strings, each an "
            "address something forwards to this server on "
            '(e.g. advertise = ["owens-pc.owenmorgan.com:7100"])'
        )
    cleaned: list[str] = []
    for entry in raw:
        authority = entry.strip()
        if authority == "":
            raise ConfigError(
                "config [server] advertise: an empty entry names no address"
            )
        if "://" in authority:
            raise ConfigError(
                f"config [server] advertise: {entry!r} carries a scheme; entries "
                "are authorities like `host` or `host:port`, and the scheme is "
                "the server's own"
            )
        if "/" in authority:
            raise ConfigError(
                f"config [server] advertise: {entry!r} carries a path; an address "
                "an app dials has nowhere to put one"
            )
        from urllib.parse import urlsplit
        try:
            parsed = urlsplit("http://" + authority)
            port = parsed.port
            if (not parsed.hostname or parsed.username is not None or parsed.password is not None
                    or parsed.query or parsed.fragment or any(c.isspace() for c in authority)
                    or "\\" in authority or parsed.hostname in ("0.0.0.0", "::")
                    or (port is not None and not 1 <= port <= 65535)):
                raise ValueError("not a dialable authority")
        except ValueError as exc:
            raise ConfigError(f"config [server] advertise: invalid authority {entry!r}: {exc}") from exc
        if authority not in cleaned:
            cleaned.append(authority)
    return tuple(cleaned)


def _cors_origins(table: dict[str, Any]) -> tuple[str, ...]:
    """`[server] cors_origins`: the web origins allowed to call this server.

    Each is an exact origin - a scheme and a host, a port when it is not the scheme's
    own, nothing else - because that is what a browser sends in `Origin` and what is
    compared. `*` is refused: the token is what protects this server, and a wildcard
    would hand every page on the internet the answers to whatever token it can find.
    """
    server = table.get("server")
    if not isinstance(server, dict) or "cors_origins" not in server:
        return ()
    raw = server["cors_origins"]
    if not isinstance(raw, list) or not all(isinstance(entry, str) for entry in raw):
        raise ConfigError(
            "config [server] cors_origins: must be a list of origins "
            '(e.g. cors_origins = ["capacitor://localhost"])'
        )
    origins: list[str] = []
    for entry in raw:
        if entry == "*":
            raise ConfigError(
                "config [server] cors_origins: '*' is refused; name each origin whose "
                "pages may call this server (e.g. capacitor://localhost)"
            )
        parsed = urlsplit(entry)
        if not parsed.scheme or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            raise ConfigError(
                f"config [server] cors_origins: {entry!r} is not an origin; an origin is "
                "a scheme and a host with nothing after it (capacitor://localhost, "
                "http://192.168.68.20:7300)"
            )
        if entry not in origins:
            origins.append(entry)
    return tuple(origins)


def _kept_cors_origins(home: Path) -> tuple[str, ...]:
    """The origins the file on disk lists, for a rewrite that was not asked to change them."""
    try:
        with open(config_path(home), "rb") as handle:
            return _cors_origins(tomllib.load(handle))
    except (OSError, tomllib.TOMLDecodeError):
        return ()


def _require(table: dict[str, Any], section: str, key: str, kind: type) -> Any:
    if section not in table:
        raise ConfigError(f"config is missing the [{section}] section")
    if key not in table[section]:
        raise ConfigError(f"config is missing {section}.{key}")
    value = table[section][key]
    wrong_type = not isinstance(value, kind)
    if kind is int and isinstance(value, bool):
        wrong_type = True
    if wrong_type:
        raise ConfigError(
            f"config key {section}.{key} must be {kind.__name__}, got "
            f"{type(value).__name__}"
        )
    return value


MAX_PORT = 65535

_HOSTNAME = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
)


def check_server_name(value: Any, where: str = "config [server] name") -> str:
    """`[server] name`: what apps list this server as. One line, because the service
    unit and every pairing line carry it."""
    if not isinstance(value, str) or value.strip() == "":
        raise ConfigError(f"{where}: a server's name is some text, got {value!r}")
    if value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ConfigError(
            f"{where}: {value!r} has a line break, a control character or spaces at an "
            "end; the service unit and every pairing line carry the name on one line"
        )
    return value


def check_bind_host(value: Any, where: str = "config [server] host") -> str:
    """`[server] host`: the address the server listens on, an IP address or a host name
    with nothing else (no scheme, no port)."""
    if not isinstance(value, str) or value == "":
        raise ConfigError(
            f"{where}: the address to listen on, like 127.0.0.1 (this computer only) or "
            f"0.0.0.0 (every network it is on), got {value!r}"
        )
    try:
        ipaddress.ip_address(value)
        return value
    except ValueError:
        pass
    if _HOSTNAME.fullmatch(value) is None:
        raise ConfigError(
            f"{where}: {value!r} is not an address to listen on. It is an IP address "
            "like 127.0.0.1 or 0.0.0.0, or a host name, with no scheme and no port"
        )
    return value


def check_port(value: Any, where: str = "config [server] port") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_PORT:
        raise ConfigError(
            f"{where}: a port is a whole number from 1 to {MAX_PORT}, got {value!r}"
        )
    return value


def check_retention_days(value: Any, where: str = "config [jobs] retention_days") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}: a whole number of days, got {value!r}")
    if value < 1:
        raise ConfigError(
            f"{where}: must be at least 1 day, got {value}. "
            "A server that kept a finished job for no days would delete its "
            "artifacts before the client that asked for them could fetch them"
        )
    return value


def check_max_session_hold_s(
    value: Any, where: str = "config [queue] max_session_hold_s"
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(
            f"{where}: must be 0 (no limit) or a number of seconds, got {value!r}"
        )
    return value


CAPABILITY_FLAGS: tuple[str, ...] = (
    "enable_echo",
    "enable_llm",
    "enable_asr",
    "enable_tts",
    "enable_align",
    "enable_rvc",
    "enable_denoise",
    "enable_image",
    "enable_audio",
    "enable_segment",
    "enable_video",
    "enable_score",
)


_CAPABILITY_REQUIRED: dict[str, type] = {
    "backend_kind": str,
    "total_bytes": int,
    "desktop_allowance_bytes": int,
}
_CAPABILITY_ROW_REQUIRED: dict[str, type] = {
    "capability": str,
    "enabled": bool,
    "selected": str,
    "reason": str,
    "summary": str,
    "shortfall_bytes": int,
}
# Written together, only on a granted row of a class that takes images.
_CAPABILITY_ROW_IMAGES: dict[str, type] = {
    "with_images": str,
    "with_images_reason": str,
}


def _capability_record(table: dict[str, Any]) -> CapabilityRecord | None:
    section = table.get("capability")
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ConfigError("config key capability must be a table")
    allowed = set(_CAPABILITY_REQUIRED) | {"classes"}
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(
            f"config [capability]: unknown key(s) {unknown}; this table takes "
            f"exactly {sorted(allowed)}"
        )
    for key, kind in _CAPABILITY_REQUIRED.items():
        if key not in section:
            raise ConfigError(f"config is missing capability.{key}")
        value = section[key]
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise ConfigError(
                f"config key capability.{key} must be {kind.__name__}, got "
                f"{type(value).__name__}"
            )
    raw_rows = section.get("classes")
    if raw_rows is None:
        raise ConfigError("config is missing capability.classes")
    if not isinstance(raw_rows, list):
        raise ConfigError(
            "config key capability.classes must be an array of tables, one per "
            "capability class"
        )
    rows: list[CapabilityRow] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_rows):
        where = f"config [[capability.classes]][{index}]"
        if not isinstance(raw, dict):
            raise ConfigError(f"{where} must be a table")
        unknown = sorted(
            set(raw) - set(_CAPABILITY_ROW_REQUIRED) - set(_CAPABILITY_ROW_IMAGES)
        )
        if unknown:
            raise ConfigError(
                f"{where}: unknown key(s) {unknown}; a row takes "
                f"{sorted(_CAPABILITY_ROW_REQUIRED)}, and "
                f"{sorted(_CAPABILITY_ROW_IMAGES)} together"
            )
        images = [key for key in _CAPABILITY_ROW_IMAGES if key in raw]
        if images and len(images) != len(_CAPABILITY_ROW_IMAGES):
            raise ConfigError(
                f"{where}: has {images} without the rest of "
                f"{sorted(_CAPABILITY_ROW_IMAGES)}; they are written together"
            )
        for key in images:
            if not isinstance(raw[key], str):
                raise ConfigError(
                    f"{where}: {key} must be str, got {type(raw[key]).__name__}"
                )
        for key, kind in _CAPABILITY_ROW_REQUIRED.items():
            if key not in raw:
                raise ConfigError(f"{where}: missing required key {key!r}")
            value = raw[key]
            if not isinstance(value, kind) or (
                kind is int and isinstance(value, bool)
            ):
                raise ConfigError(
                    f"{where}: {key} must be {kind.__name__}, got "
                    f"{type(value).__name__}"
                )
        name = raw["capability"]
        if name in seen:
            raise ConfigError(
                f"{where}: capability {name!r} is recorded twice; one class has "
                "one verdict"
            )
        seen.add(name)
        rows.append(
            CapabilityRow(
                capability=name,
                enabled=raw["enabled"],
                selected=raw["selected"],
                reason=raw["reason"],
                shortfall_bytes=raw["shortfall_bytes"],
                summary=raw["summary"],
                with_images=raw.get("with_images"),
                with_images_reason=raw.get("with_images_reason"),
            )
        )
    return CapabilityRecord(
        backend_kind=section["backend_kind"],
        total_bytes=section["total_bytes"],
        desktop_allowance_bytes=section["desktop_allowance_bytes"],
        rows=tuple(rows),
    )


def _upstream_records(table: dict[str, Any]) -> tuple[UpstreamRecord, ...]:
    section = table.get("upstreams")
    if section is None:
        return ()
    if not isinstance(section, dict):
        raise ConfigError("config key upstreams must be a table")
    unknown = sorted(set(section) - set(UPSTREAM_NAMES))
    if unknown:
        raise ConfigError(
            f"config [upstreams]: unknown_upstream {unknown}; this server speaks "
            f"to exactly {list(UPSTREAM_NAMES)}"
        )
    found: list[UpstreamRecord] = []
    for name in UPSTREAM_NAMES:
        entry = section.get(name)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise ConfigError(f"config key upstreams.{name} must be a table")
        wanted = UPSTREAM_FIELD[name]
        extra = sorted(set(entry) - {wanted})
        if extra:
            raise ConfigError(
                f"config [upstreams.{name}]: upstream_bad_field {extra}; this "
                f"upstream is configured with a {wanted!r} and nothing else"
            )
        value = entry.get(wanted)
        if not isinstance(value, str) or value.strip() == "":
            raise ConfigError(
                f"config is missing upstreams.{name}.{wanted}; an upstream "
                "table that exists is one this server can call, and one it "
                "cannot call must be absent instead"
            )
        if wanted == "key":
            found.append(UpstreamRecord(name=name, key=value))
        else:
            found.append(UpstreamRecord(name=name, url=value.rstrip("/")))
    return tuple(found)


def _route_records(
    table: dict[str, Any], upstreams: tuple[UpstreamRecord, ...]
) -> tuple[RouteRecord, ...]:
    section = table.get("routes")
    if section is None:
        return ()
    if not isinstance(section, dict):
        raise ConfigError("config key routes must be a table")
    configured = {entry.name for entry in upstreams}
    found: list[RouteRecord] = []
    for name in sorted(section):
        if name not in ROUTABLE_CLASSES:
            raise ConfigError(
                f"config [routes]: route_not_routable {name!r}; only "
                f"{list(ROUTABLE_CLASSES)} may run anywhere but this card"
            )
        model = section[name]
        if not isinstance(model, str):
            raise ConfigError(
                f"config key routes.{name} must be a string, got "
                f"{type(model).__name__}"
            )
        if model == "local":
            raise ConfigError(
                f"config [routes]: routes.{name} is \"local\", which is the "
                "absence of a route and is never written; remove the key"
            )
        upstream_name, _, rest = model.partition("/")
        if upstream_name not in UPSTREAM_NAMES or rest == "":
            raise ConfigError(
                f"config [routes]: route_bad_model {model!r} for {name}; a "
                f"route's value is `<upstream>/<model>` with the upstream one "
                f"of {list(UPSTREAM_NAMES)}"
            )
        if upstream_name not in configured:
            raise ConfigError(
                f"config [routes]: route_upstream_unconfigured — {name} is "
                f"routed to {model!r} and [upstreams.{upstream_name}] is not in "
                "this config. This server never holds a route it cannot serve"
            )
        found.append(RouteRecord(capability=name, model=model))
    return tuple(found)


def _local_model_records(table: dict[str, Any]) -> tuple[LocalModelRecord, ...]:
    section = table.get("local_models")
    if section is None:
        return ()
    if not isinstance(section, dict):
        raise ConfigError("config key local_models must be a table")
    found: list[LocalModelRecord] = []
    for name in sorted(section):
        if name not in SELECTABLE_CLASSES:
            raise ConfigError(
                f"config [local_models]: local_model_not_selectable {name!r}; "
                f"only {list(SELECTABLE_CLASSES)} choose a local model"
            )
        model = section[name]
        if not isinstance(model, str):
            raise ConfigError(
                f"config key local_models.{name} must be a string, got "
                f"{type(model).__name__}"
            )
        if model == "":
            raise ConfigError(
                f"config [local_models]: local_models.{name} is empty, which is "
                "the absence of a selection and is never written; remove the key"
            )
        found.append(LocalModelRecord(capability=name, model=model))
    return tuple(found)


_TTS_ENGINE_REQUIRED: dict[str, type] = {
    "memory_bytes_estimate": int,
    "estimate_basis": str,
    "max_num_seqs": int,
    "max_num_seqs_note": str,
}
_TTS_ENGINE_OPTIONAL: dict[str, type] = {
    "estimate_note": str,
    "mem_fraction": object,
    "mem_fraction_note": str,
    "context_length": int,
    "context_length_note": str,
    "serving_env": str,
    "serving_env_note": str,
    # CRU-63: Drama 3's render defaults.
    "history": str,
    "history_note": str,
    "temperature": object,
    "top_p": object,
    "top_k": int,
    "sampling_note": str,
    "min_lane_chunks": int,
    "min_lane_chunks_note": str,
    "lane_scope": str,
    "lane_scope_note": str,
    "overlay_bits": int,
    "overlay_bits_note": str,
    "overlay_scope": str,
    "overlay_scope_note": str,
    "history_codes": str,
    "history_codes_note": str,
    "stall_guard_s": (int, float),
    "stall_guard_s_note": str,
    "mlx_weights": str,
    "mlx_weights_note": str,
    # CRU-88: anchor+recent's recent takes (an int >= 0 or "max") and how many anchors.
    "history_chunks": object,
    "history_chunks_note": str,
    "anchors": object,
    "anchors_note": str,
}


def _tts_engine_lever(where: str, block: dict[str, Any], key: str) -> Any:
    note = block.get(f"{key}_note")
    value = block.get(key)
    if value is None:
        if note is not None:
            raise ConfigError(
                f"{where}: states {key}_note and no {key}. The note says where a "
                "number came from and there is no number"
            )
        return None
    if note is None or note.strip() == "":
        raise ConfigError(
            f"{where}: {key} carries no note. It reconfigures the server "
            "narrator starts, so the next person to touch it has to be able to "
            "find out where the number came from"
        )
    return value


def _tts_engine_records(table: dict[str, Any]) -> tuple[EngineFootprint, ...]:
    section = table.get("tts")
    if section is None:
        return ()
    if not isinstance(section, dict):
        raise ConfigError("config key tts must be a table")
    found: list[EngineFootprint] = []
    for engine in sorted(section):
        where = f"config [tts.{engine}]"
        if engine not in NARRATOR_ENGINE_SAMPLING:
            raise ConfigError(
                f"{where}: {engine!r} is not one of narrator's engines; they are "
                f"{sorted(NARRATOR_ENGINE_SAMPLING)}. A footprint for an engine "
                "nothing serves is a number nothing reads"
            )
        block = section[engine]
        if not isinstance(block, dict):
            raise ConfigError(f"{where}: must be a table")
        check_table(
            where, block, _TTS_ENGINE_REQUIRED, _TTS_ENGINE_OPTIONAL, error=ConfigError
        )
        if block["memory_bytes_estimate"] <= 0:
            raise ConfigError(
                f"{where}: memory_bytes_estimate must be positive, got "
                f"{block['memory_bytes_estimate']}"
            )
        basis = block["estimate_basis"]
        if basis not in ESTIMATE_BASES:
            raise ConfigError(
                f"{where}: estimate_basis {basis!r} is not one of "
                f"{sorted(ESTIMATE_BASES)}"
            )
        note = block.get("estimate_note")
        if basis == "declared" and (note is None or note.strip() == ""):
            raise ConfigError(
                f"{where}: estimate_basis is 'declared' and there is no "
                "estimate_note. A declared number came from somewhere — an "
                "engine's configured reservation, a sibling machine's "
                "measurement — and the reader of a /v1/voices row has to be able "
                "to find out where"
            )
        if basis == "measured" and note is not None:
            raise ConfigError(
                f"{where}: estimate_basis is 'measured' and it also carries an "
                "estimate_note. Put the measurement in a comment beside the "
                "number; estimate_note is what a DECLARED number owes"
            )
        if block["max_num_seqs"] < 1:
            raise ConfigError(
                f"{where}: max_num_seqs must be at least 1, got "
                f"{block['max_num_seqs']}"
            )
        if block["max_num_seqs_note"].strip() == "":
            raise ConfigError(
                f"{where}: max_num_seqs carries no note. The number is contested "
                "— the deathstalker cap certificate was measured at 64 while the "
                "shipped width is 16 — so the next person to touch it has to be "
                "able to find out where it came from"
            )
        mem_fraction = _tts_engine_lever(where, block, "mem_fraction")
        if mem_fraction is not None:
            if isinstance(mem_fraction, bool) or not isinstance(
                mem_fraction, (int, float)
            ):
                raise ConfigError(
                    f"{where}: mem_fraction is {mem_fraction!r}, which is not a "
                    "fraction"
                )
            if not 0 < mem_fraction < 1:
                raise ConfigError(
                    f"{where}: mem_fraction must be a fraction in (0, 1), got "
                    f"{mem_fraction}. It is SGLang's --mem-fraction-static, and "
                    "narrator's launcher refuses anything else by name"
                )
            mem_fraction = float(mem_fraction)
        if engine == DRAMA3:
            # CRU-63: max_num_seqs is the MLX batch width (1 to 16), whichever engine is
            # the default: a job may ask for MLX on a machine whose default is
            # audio.cpp, which always serves one chunk at a time.
            if not 1 <= block["max_num_seqs"] <= DRAMA3_MLX_MAX_NUM_SEQS:
                raise ConfigError(
                    f"{where}: max_num_seqs is Drama 3's MLX batch width, 1 to "
                    f"{DRAMA3_MLX_MAX_NUM_SEQS}; got {block['max_num_seqs']}"
                )
            if block.get("mem_fraction") is not None:
                raise ConfigError(
                    f"{where}: mem_fraction is not a Drama 3 lever. mem_fraction "
                    "configures sglang-omni, and Drama 3 on the Mac runs in "
                    "audiocpp_server or in-process on MLX"
                )
        history, sampling = _drama3_render_levers(where, engine, block)
        overlay_bits = _tts_engine_lever(where, block, "overlay_bits")
        if overlay_bits is not None and (engine != DRAMA3 or overlay_bits not in (4, 8, 16)):
            raise ConfigError(
                f"{where}: overlay_bits is Drama 3's MLX fine-tune overlay precision: 8 (the "
                "default), 4, or 16 for bf16 as trained")
        history_codes = _tts_engine_lever(where, block, "history_codes")
        if history_codes is not None and (engine != DRAMA3
                                          or history_codes not in ("generated", "reencode")):
            raise ConfigError(
                f"{where}: history_codes is how Drama 3 on MLX feeds earlier takes back: "
                "generated (the default; the codes each take was generated from) or reencode "
                "(its audio re-encoded, as audio.cpp does)")
        mlx_weights = _tts_engine_lever(where, block, "mlx_weights")
        if mlx_weights is not None and (engine != DRAMA3 or mlx_weights not in ("4bit", "8bit", "int4")):
            raise ConfigError(
                f"{where}: mlx_weights is which weights Drama 3 on MLX runs: 4bit (the "
                "default), 8bit (about 42 GB; pull them with `crucible install tts "
                "--narrator-engine drama3-mlx --mlx-weights 8bit`) or int4 (the 4-bit build "
                "with the PC's exact int4 dense and tower layers over it)")
        history_chunks, anchors = _drama3_anchor_levers(where, engine, block)
        stall_guard_s = _tts_engine_lever(where, block, "stall_guard_s")
        if stall_guard_s is not None and (
                engine != DRAMA3 or isinstance(stall_guard_s, bool) or stall_guard_s < 0):
            raise ConfigError(
                f"{where}: stall_guard_s is Drama 3's stall guard: re-render a chunk with a "
                "pause longer than this many seconds inside it; a number of seconds, 0 turns "
                "it off (3 is the default)")
        overlay_scope = _tts_engine_lever(where, block, "overlay_scope")
        if overlay_scope is not None and (engine != DRAMA3
                                          or overlay_scope not in ("backbone", "all")):
            raise ConfigError(
                f"{where}: overlay_scope is which of Drama 3's MLX overlay linears "
                "overlay_bits re-quantizes: backbone (the default; the tower stays bf16) or all")
        lane_scope = _tts_engine_lever(where, block, "lane_scope")
        if lane_scope is not None and (engine != DRAMA3 or lane_scope not in ("book", "chapter")):
            raise ConfigError(
                f"{where}: lane_scope is Drama 3's anchor+previous lane plan: book (one "
                "anchor, width lanes over the whole job) or chapter (an anchor and lanes per "
                "chapter)")
        min_lane = _tts_engine_lever(where, block, "min_lane_chunks")
        if min_lane is not None and (engine != DRAMA3 or min_lane < 1):
            raise ConfigError(
                f"{where}: min_lane_chunks is Drama 3's shortest history lane, at least 1")
        context_length = _tts_engine_lever(where, block, "context_length")
        if context_length is not None and context_length <= 0:
            raise ConfigError(
                f"{where}: context_length must be positive, got {context_length}"
            )
        serving_env = _tts_engine_lever(where, block, "serving_env")
        if serving_env is not None and serving_env not in SERVING_ENVS.get(engine, ()):
            raise ConfigError(
                f"{where}: serving_env {serving_env!r} is not an env {engine} can be "
                f"served from; leave it out for its own env (tts-{engine}), or name "
                f"one of {list(SERVING_ENVS.get(engine, ()))}"
            )
        found.append(
            EngineFootprint(
                engine=engine,
                memory_bytes_estimate=block["memory_bytes_estimate"],
                estimate_basis=basis,
                estimate_note=note,
                max_num_seqs=block["max_num_seqs"],
                max_num_seqs_note=block["max_num_seqs_note"],
                mem_fraction=mem_fraction,
                mem_fraction_note=block.get("mem_fraction_note"),
                context_length=context_length,
                context_length_note=block.get("context_length_note"),
                serving_env=serving_env,
                serving_env_note=block.get("serving_env_note"),
                history=history,
                history_note=block.get("history_note"),
                temperature=sampling.get("temperature"),
                top_p=sampling.get("top_p"),
                top_k=sampling.get("top_k"),
                sampling_note=block.get("sampling_note"),
                min_lane_chunks=min_lane,
                overlay_bits=overlay_bits,
                overlay_bits_note=block.get("overlay_bits_note"),
                overlay_scope=overlay_scope,
                overlay_scope_note=block.get("overlay_scope_note"),
                history_codes=history_codes,
                history_codes_note=block.get("history_codes_note"),
                mlx_weights=mlx_weights,
                mlx_weights_note=block.get("mlx_weights_note"),
                stall_guard_s=stall_guard_s,
                stall_guard_s_note=block.get("stall_guard_s_note"),
                history_chunks=history_chunks,
                history_chunks_note=block.get("history_chunks_note"),
                anchors=anchors,
                anchors_note=block.get("anchors_note"),
                min_lane_chunks_note=block.get("min_lane_chunks_note"),
                lane_scope=lane_scope,
                lane_scope_note=block.get("lane_scope_note"),
            )
        )
    return tuple(found)


DRAMA3_HISTORY_MODES = ("none", "previous", "anchor+previous", "anchor", "anchor+recent")


def _drama3_anchor_levers(
    where: str, engine: str, block: dict[str, Any]
) -> tuple[int | str | None, int | str | None]:
    """`[tts.drama3] history_chunks` and `anchors` (CRU-88, Owen 2026-12-16), each with its
    note: how many recent takes anchor+recent feeds (an int >= 0 or "max") and how many of
    the voice's anchors (an int >= 1 or "all")."""
    from .drama3options import check_anchors, check_history_chunks

    found: list[int | str | None] = []
    for key, check in (("history_chunks", check_history_chunks), ("anchors", check_anchors)):
        value = _tts_engine_lever(where, block, key)
        if value is not None:
            if engine != DRAMA3:
                raise ConfigError(f"{where}: {key} is a Drama 3 render setting, not {engine}'s")
            try:
                value = check(value)
            except ValueError as exc:
                raise ConfigError(f"{where}: {exc}") from None
        found.append(value)
    return found[0], found[1]


def _drama3_render_levers(
    where: str, engine: str, block: dict[str, Any]
) -> tuple[str | None, dict[str, Any]]:
    """`[tts.drama3]` history and sampling defaults (CRU-63): Drama 3 only, each with its
    note (`history_note`; `sampling_note` for temperature, top_p and top_k together)."""
    sampling_keys = ("temperature", "top_p", "top_k")
    stated = [key for key in ("history", *sampling_keys) if block.get(key) is not None]
    if stated and engine != DRAMA3:
        raise ConfigError(f"{where}: {stated} are Drama 3 render settings, not {engine}'s")
    history = _tts_engine_lever(where, block, "history")
    if history is not None and history not in DRAMA3_HISTORY_MODES:
        raise ConfigError(
            f"{where}: history {history!r} is not one of {list(DRAMA3_HISTORY_MODES)}")
    sampling = {key: block[key] for key in sampling_keys if block.get(key) is not None}
    note = block.get("sampling_note")
    if sampling and (note is None or note.strip() == ""):
        raise ConfigError(
            f"{where}: {sorted(sampling)} carry no sampling_note; a default sampling "
            "changes every Drama 3 render, so say where the numbers came from")
    if not sampling and note is not None:
        raise ConfigError(f"{where}: states sampling_note and no sampling")
    for key, low, high in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
        if key in sampling:
            value = sampling[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                    low < value <= high):
                raise ConfigError(f"{where}: {key} {value!r} is not in ({low}, {high}]")
            sampling[key] = float(value)
    if "top_k" in sampling and sampling["top_k"] < 1:
        raise ConfigError(
            f"{where}: top_k {sampling['top_k']} is below 1; 4097 is every main-token "
            "candidate (uncapped)")
    return history, sampling




def tts_engine_record(engine: str, block: dict[str, Any]) -> EngineFootprint:
    """One `[tts.<engine>]` table read by the same rules as the file, for a writer that
    must refuse what the reader would."""
    (found,) = _tts_engine_records({"tts": {engine: block}})
    return found


def tts_engine_footprints(home: Path | None = None) -> dict[str, EngineFootprint]:
    _root, _path, table = _read_document(home)
    return {entry.engine: entry for entry in _tts_engine_records(table)}


RECORD_COMMAND = "crucible capability --write"


def _record_agrees(
    record: CapabilityRecord | None, backend_kind: str, desktop_allowance_bytes: int
) -> None:
    if record is None:
        return
    if record.backend_kind != backend_kind:
        raise ConfigError(
            f"config [capability] backend_kind is {record.backend_kind!r} but "
            f"[backend] kind is {backend_kind!r}: the capability record was "
            f"decided for another backend. `{RECORD_COMMAND}` rewrites the "
            "record from this host"
        )
    if record.desktop_allowance_bytes != desktop_allowance_bytes:
        raise ConfigError(
            f"config [capability] desktop_allowance_bytes is "
            f"{record.desktop_allowance_bytes} but [accelerator] "
            f"desktop_allowance_bytes is {desktop_allowance_bytes}: the "
            "capability record was decided with another desktop reserve. "
            f"`{RECORD_COMMAND}` rewrites the record with the reserve"
        )


def _read_document(home: Path | None) -> tuple[Path, Path, dict[str, Any]]:
    root = home if home is not None else crucible_home()
    path = config_path(root)
    if not path.exists():
        raise ConfigError(
            f"no config at {path} — run `crucible init` (or set {CRUCIBLE_HOME_ENV})"
        )
    try:
        with path.open("rb") as handle:
            return root, path, tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc


def own_engine_backend(home: Path | None = None) -> str | None:
    if not config_path(home if home is not None else crucible_home()).exists():
        return None
    _root, _path, table = _read_document(home)
    if "server" not in table:
        return None
    return _require(table, "backend", "kind", str)


def load_config(
    home: Path | None = None, *, tolerate_stale_record: bool = False
) -> Config:
    stamped = config_path(home if home is not None else crucible_home())
    try:
        before = stamped.stat()
        stamp: tuple[int, int] | None = (before.st_mtime_ns, before.st_size)
    except FileNotFoundError:
        stamp = None
    root, path, table = _read_document(home)

    table, dropped = drop_retired_classes(table)
    if dropped:
        _say_retired_dropped(path, dropped)
    upstreams = _upstream_records(table)
    record = _capability_record(table)
    low_vram = _audio_low_vram(table)
    llm_concurrency = _llm_concurrency(table)
    if not tolerate_stale_record:
        _record_agrees(
            record,
            _require(table, "backend", "kind", str),
            _require(table, "accelerator", "desktop_allowance_bytes", int),
        )
    return Config(
        path=path,
        home=root,
        name=check_server_name(_require(table, "server", "name", str)),
        host=check_bind_host(_require(table, "server", "host", str)),
        port=check_port(_require(table, "server", "port", int)),
        advertise=_advertised(table),
        tailscale_advertise=_advertised({"server": {"advertise": table.get("server", {}).get("tailscale_advertise", [])}}),
        lan_advertise=_advertised({"server": {"advertise": table.get("server", {}).get("lan_advertise", [])}}),
        cors_origins=_cors_origins(table),
        token=_require(table, "auth", "token", str),
        open_pairing=_open_pairing(table),
        auth=_auth_mode(table),
        backend_kind=_require(table, "backend", "kind", str),
        enable_echo=_require(table, "jobs", "enable_echo", bool),
        enable_llm=_require(table, "jobs", "enable_llm", bool),
        enable_asr=_require(table, "jobs", "enable_asr", bool),
        enable_tts=_require(table, "jobs", "enable_tts", bool),
        enable_align=_require(table, "jobs", "enable_align", bool),
        enable_rvc=_require(table, "jobs", "enable_rvc", bool),
        enable_denoise=_require(table, "jobs", "enable_denoise", bool),
        enable_image=_optional_jobs_flag(table, "enable_image", DEFAULT_ENABLE_IMAGE),
        enable_audio=_optional_jobs_flag(table, "enable_audio", DEFAULT_ENABLE_AUDIO),
        enable_segment=_optional_jobs_flag(table, "enable_segment", DEFAULT_ENABLE_SEGMENT),
        enable_video=_optional_jobs_flag(table, "enable_video", DEFAULT_ENABLE_VIDEO),
        enable_score=_optional_jobs_flag(table, "enable_score", DEFAULT_ENABLE_SCORE),
        install_on_submit=_install_on_submit(table),
        side_lane=_optional_jobs_flag(table, "side_lane", DEFAULT_SIDE_LANE),
        gpu_check_s=_gpu_check_s(table),
        retention_days=_retention_days(table),
        desktop_allowance_bytes=_require(
            table, "accelerator", "desktop_allowance_bytes", int
        ),
        desktop_allowance_basis=_desktop_basis(table),
        desktop_allowance_note=_desktop_note(table),
        capability=record,
        routes=_route_records(table, upstreams),
        local_models=_local_model_records(table),
        upstreams=upstreams,
        tts_engines=_tts_engine_records(table),
        max_session_hold_s=_max_session_hold_s(table),
        audio_low_vram=low_vram.on,
        audio_low_vram_auto=low_vram.auto,
        llm_concurrency=llm_concurrency,
        packages=_packages(table),
        removed_models=_removed_models(table),
        retired_dropped=dropped,
        stamp=stamp,
    )


def drop_retired_classes(table: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The migration for the capability classes retired on 2026-10-25
    (classnames.RETIRED_CLASSES): a config.toml written before then may name them in
    [local_models], [routes] and the [capability] record's rows. The document comes back
    without them, with what was dropped named ("[routes] translate", ...), so the parsers
    after it see only classes that exist and still refuse every name that never was one.
    The caller's document is not changed."""
    dropped: list[str] = []
    out = dict(table)
    for section in ("local_models", "routes"):
        entries = table.get(section)
        if not isinstance(entries, dict):
            continue
        retired = sorted(name for name in entries if name in RETIRED_CLASSES)
        if retired:
            out[section] = {k: v for k, v in entries.items() if k not in RETIRED_CLASSES}
            dropped.extend(f"[{section}] {name}" for name in retired)
    record = table.get("capability")
    rows = record.get("classes") if isinstance(record, dict) else None
    if isinstance(rows, list):
        kept = [
            row for row in rows
            if not (isinstance(row, dict) and row.get("capability") in RETIRED_CLASSES)
        ]
        if len(kept) != len(rows):
            dropped.extend(
                f"[capability] row {row['capability']}"
                for row in rows
                if isinstance(row, dict) and row.get("capability") in RETIRED_CLASSES
            )
            out["capability"] = {**record, "classes": kept}
    return out, tuple(dropped)


_RETIRED_SAID: set[tuple[Path, tuple[str, ...]]] = set()


def retired_dropped_sentence(path: Path, dropped: tuple[str, ...]) -> str:
    return (
        f"{path} names capability classes retired on {RETIRED_CLASSES_DATE} "
        f"({', '.join(RETIRED_CLASSES)}), so {', '.join(dropped)} "
        f"{'was' if len(dropped) == 1 else 'were'} dropped on load and "
        f"{'leaves' if len(dropped) == 1 else 'leave'} the file on its next write: "
        f"{RETIRED_CLASSES_REASON}"
    )


def _say_retired_dropped(path: Path, dropped: tuple[str, ...]) -> None:
    """Said on the log once per file and drop list in this process: a running server
    re-reads its config on every change, and the sentence is news only the first time."""
    key = (path, dropped)
    if key in _RETIRED_SAID:
        return
    _RETIRED_SAID.add(key)
    print(f"crucible: {retired_dropped_sentence(path, dropped)}", file=sys.stderr)


def rewrite_retired(config: Config) -> Path | None:
    """The migration for the retired capability classes (classnames.RETIRED_CLASSES):
    a server starting on a config.toml that still names them writes it back once without
    them, so the file says what the server serves. None: the file names none."""
    dropped = config.retired_dropped
    if not dropped:
        return None
    path = rewrite_config(config)
    config.adopt(load_config(config.home, tolerate_stale_record=True))
    print(f"crucible: rewrote {path} without {', '.join(dropped)}", file=sys.stderr)
    return path


WRITER_OWNED_TABLES = frozenset(
    {
        "server",
        "auth",
        "backend",
        "jobs",
        "accelerator",
        "capability",
        "routes",
        "tts",
        "local_models",
        "upstreams",
    }
)


def _unowned_tables(path: Path) -> dict[str, Any]:
    """Tables in the file on disk that write_config does not produce, kept as they are.

    [hf] token is the one that mattered: every `crucible install <type>` rewrites the
    config through write_config, and until 1.0.68 that dropped [hf], so the next gated
    pull (LTX-2.5 on 2026-09-30) was refused for want of a token that had been there.
    Anything a person or another version added survives the same way.
    """
    import tomllib

    try:
        existing = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return {
        name: table
        for name, table in existing.items()
        if name not in WRITER_OWNED_TABLES and isinstance(table, dict)
    }


def write_config(
    home: Path,
    *,
    name: str,
    host: str,
    port: int,
    token: str,
    backend_kind: str,
    enable_echo: bool,
    enable_llm: bool,
    enable_asr: bool,
    enable_tts: bool,
    enable_align: bool,
    enable_rvc: bool,
    enable_denoise: bool,
    desktop_allowance_bytes: int,
    retention_days: int,
    desktop_allowance_basis: str,
    desktop_allowance_note: str,
    install_on_submit: bool | None = None,
    enable_image: bool | None = None,
    enable_audio: bool | None = None,
    enable_segment: bool | None = None,
    enable_video: bool | None = None,
    enable_score: bool | None = None,
    capability: CapabilityRecord | None = None,
    routes: tuple[RouteRecord, ...] = (),
    local_models: tuple[LocalModelRecord, ...] = (),
    upstreams: tuple[UpstreamRecord, ...] = (),
    advertise: tuple[str, ...] = (),
    tailscale_advertise: tuple[str, ...] = (),
    lan_advertise: tuple[str, ...] = (),
    cors_origins: tuple[str, ...] | None = None,
    open_pairing: bool = DEFAULT_OPEN_PAIRING,
    auth: str | None = None,
    tts_engines: tuple[EngineFootprint, ...] = (),
    carried_tables: dict[str, Any] | None = None,
    audio_low_vram: AudioLowVram | None = None,
    llm_concurrency: tuple[tuple[str, int], ...] | None = None,
    unowned: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    path = config_path(home)
    document: dict[str, Any] = {
        "server": {"name": name, "host": host, "port": port},
        "auth": {"token": token, "open_pairing": open_pairing},
        "backend": {"kind": backend_kind},
        "jobs": {
            "enable_echo": enable_echo,
            "enable_llm": enable_llm,
            "enable_asr": enable_asr,
            "enable_tts": enable_tts,
            "enable_align": enable_align,
            "enable_rvc": enable_rvc,
            "enable_denoise": enable_denoise,
            "enable_image": (
                _kept_jobs_flag(home, "enable_image", DEFAULT_ENABLE_IMAGE)
                if enable_image is None
                else enable_image
            ),
            "enable_audio": (
                _kept_jobs_flag(home, "enable_audio", DEFAULT_ENABLE_AUDIO)
                if enable_audio is None
                else enable_audio
            ),
            "enable_segment": (
                _kept_jobs_flag(home, "enable_segment", DEFAULT_ENABLE_SEGMENT)
                if enable_segment is None
                else enable_segment
            ),
            "enable_video": (
                _kept_jobs_flag(home, "enable_video", DEFAULT_ENABLE_VIDEO)
                if enable_video is None
                else enable_video
            ),
            "enable_score": (
                _kept_jobs_flag(home, "enable_score", DEFAULT_ENABLE_SCORE)
                if enable_score is None
                else enable_score
            ),
            "install_on_submit": (
                _kept_jobs_flag(home, "install_on_submit", DEFAULT_INSTALL_ON_SUBMIT)
                if install_on_submit is None
                else install_on_submit
            ),
            "retention_days": retention_days,
        },
        "accelerator": {
            "desktop_allowance_bytes": desktop_allowance_bytes,
            "desktop_allowance_basis": desktop_allowance_basis,
        },
    }
    # [auth] is this writer's table: a mode nobody asked to change is the one on disk, and
    # a file that never had the key keeps not having it.
    mode = _kept_auth_mode(home) if auth is None else check_auth_mode(auth)
    if mode is not None:
        document["auth"]["mode"] = mode
    if desktop_allowance_basis not in DESKTOP_BASES:
        raise ConfigError(
            f"desktop_allowance_basis {desktop_allowance_basis!r} is not one of "
            f"{list(DESKTOP_BASES)}"
        )
    if desktop_allowance_note:
        document["accelerator"]["desktop_allowance_note"] = desktop_allowance_note
    if capability is not None:
        document["capability"] = capability.to_dict()
    if advertise:
        document["server"]["advertise"] = list(advertise)
    if tailscale_advertise:
        document["server"]["tailscale_advertise"] = list(tailscale_advertise)
    if lan_advertise:
        document["server"]["lan_advertise"] = list(lan_advertise)
    # [server] is this writer's table, so a key it does not write is lost on the next
    # `crucible install`. The origins a person listed are kept unless a caller says otherwise.
    origins = _kept_cors_origins(home) if cors_origins is None else cors_origins
    if origins:
        document["server"]["cors_origins"] = list(origins)
    if routes:
        document["routes"] = {entry.capability: entry.model for entry in routes}
    if tts_engines:
        document["tts"] = {entry.engine: entry.to_dict() for entry in tts_engines}
    if local_models:
        document["local_models"] = {
            entry.capability: entry.model for entry in local_models
        }
    if upstreams:
        document["upstreams"] = {
            entry.name: (
                {"key": entry.key}
                if UPSTREAM_FIELD[entry.name] == "key"
                else {"url": entry.url}
            )
            for entry in upstreams
        }
    for table_name, table in _unowned_tables(path).items():
        document[table_name] = table
    if audio_low_vram is not None:
        # [audio] stays a table this writer does not own: only its two low_vram keys
        # are set, and anything else a person put in [audio] is carried as it was.
        audio = _low_vram_keys(document.get("audio", {}), audio_low_vram)
        if audio:
            document["audio"] = audio
        else:
            document.pop("audio", None)
    if llm_concurrency is not None:
        # [llm] is likewise not this writer's: only its concurrency table is set.
        llm = {k: v for k, v in document.get("llm", {}).items() if k != "concurrency"}
        if llm_concurrency:
            llm["concurrency"] = dict(llm_concurrency)
        if llm:
            document["llm"] = llm
        else:
            document.pop("llm", None)
    for table_name, keys in (unowned or {}).items():
        table = _with_unowned_keys(table_name, document.get(table_name, {}), keys)
        if table:
            document[table_name] = table
        else:
            document.pop(table_name, None)
    for table_name, table in (carried_tables or {}).items():
        if table_name in document:
            raise ConfigError(
                f"carried_tables names [{table_name}], which this writer already "
                "owns. A table with two writers is a table whose value depends on "
                "which one ran last; carry the tables section 2 added and nothing "
                "else."
            )
        document[table_name] = table
    import tempfile
    data = tomli_w.dumps(document).encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix="config-", suffix=".tmp", dir=home)
    staged = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(staged, 0o600)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def _with_unowned_keys(
    table_name: str, table: Mapping[str, Any], keys: Mapping[str, Any]
) -> dict[str, Any]:
    """`table_name` with `keys` set in it (None removes a key) and every other key in it
    carried as it was: [queue], [hf] and [video_desktop] are tables this writer does not
    own, so a setting changes the keys it names and nothing else. A table left empty is
    dropped, so a default is no table at all."""
    if table_name in WRITER_OWNED_TABLES:
        raise ConfigError(
            f"[{table_name}] is a table this writer owns; its keys are write_config's "
            "own parameters, not loose keys"
        )
    written = dict(table)
    for key, value in keys.items():
        if value is None:
            written.pop(key, None)
        else:
            written[key] = value
    return written


def unowned_table(path: Path, table_name: str) -> dict[str, Any]:
    """One table this writer does not own, as the file on disk has it ({} when absent)."""
    return dict(_unowned_tables(path).get(table_name, {}))


def _low_vram_keys(audio: dict[str, Any], setting: AudioLowVram) -> dict[str, Any]:
    """[audio] with `setting` written into it (AudioLowVram says what each form means).
    Crucible's own off is no keys at all, so a host that never needed it keeps a file
    with no [audio] in it."""
    kept = {k: v for k, v in audio.items() if k not in ("low_vram", "low_vram_auto")}
    if setting.auto and setting.on:
        return {**kept, "low_vram": True, "low_vram_auto": True}
    if setting.auto:
        return kept
    return {**kept, "low_vram": setting.on}


def rewrite_config(
    config: Config,
    *,
    flags: dict[str, bool] | None = None,
    audio_low_vram: AudioLowVram | None = None,
    llm_concurrency: tuple[tuple[str, int], ...] | None = None,
    name: str | None = None,
    host: str | None = None,
    port: int | None = None,
    token: str | None = None,
    open_pairing: bool | None = None,
    auth: str | None = None,
    advertise: tuple[str, ...] | None = None,
    tailscale_advertise: tuple[str, ...] | None = None,
    lan_advertise: tuple[str, ...] | None = None,
    cors_origins: tuple[str, ...] | None = None,
    install_on_submit: bool | None = None,
    retention_days: int | None = None,
    tts_engines: tuple[EngineFootprint, ...] | None = None,
    unowned: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Write `config` back to its own file with only the named settings changed.

    Every keyword left None is written as it was read: the token, the capability record,
    routes, upstreams, local models, the [tts] footprints, the advertised addresses and
    every table this writer does not own. `unowned` sets keys in a table this writer
    does not own ([queue], [hf], [video_desktop]; None removes one) and keeps the rest
    of that table. This is the door for `crucible jobs enable`, `crucible audio
    low-vram` and every Settings write: a setting that changes one key must never cost
    a new token, which is what `crucible init --force` would.
    """
    changed = dict(flags or {})
    unknown = sorted(set(changed) - set(CAPABILITY_FLAGS))
    if unknown:
        raise ConfigError(
            f"{unknown} are not [jobs] flags; the flags are {list(CAPABILITY_FLAGS)}"
        )
    values = {flag: changed.get(flag, getattr(config, flag)) for flag in CAPABILITY_FLAGS}

    def kept(value: Any, field: str) -> Any:
        return getattr(config, field) if value is None else value

    return write_config(
        config.home,
        name=kept(name, "name"),
        host=kept(host, "host"),
        port=kept(port, "port"),
        token=kept(token, "token"),
        backend_kind=config.backend_kind,
        desktop_allowance_bytes=config.desktop_allowance_bytes,
        desktop_allowance_basis=config.desktop_allowance_basis,
        desktop_allowance_note=config.desktop_allowance_note,
        retention_days=kept(retention_days, "retention_days"),
        install_on_submit=kept(install_on_submit, "install_on_submit"),
        capability=config.capability,
        routes=config.routes,
        local_models=config.local_models,
        upstreams=config.upstreams,
        advertise=kept(advertise, "advertise"),
        tailscale_advertise=kept(tailscale_advertise, "tailscale_advertise"),
        lan_advertise=kept(lan_advertise, "lan_advertise"),
        cors_origins=kept(cors_origins, "cors_origins"),
        open_pairing=kept(open_pairing, "open_pairing"),
        auth=auth,
        tts_engines=kept(tts_engines, "tts_engines"),
        audio_low_vram=audio_low_vram,
        llm_concurrency=llm_concurrency,
        unowned=unowned,
        **values,
    )


def config_mode(path: Path) -> str:
    return oct(stat.S_IMODE(path.stat().st_mode))


