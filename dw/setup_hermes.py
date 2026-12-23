"""Registering dw with Hermes Agent: one entry added to its YAML config, and removing exactly that entry.

Hermes reads `$HERMES_HOME/config.yaml`, else `~/.hermes/config.yaml`, and an MCP
stdio server is `mcp_servers.<name>` with `command` and `args` (checked against
Hermes's MCP docs and config reference). A YAML library would drop the file's
comments, so setup edits text, as `setup_codex` does: the entry goes right under an
existing `mcp_servers:` line, else in a new `mcp_servers:` block at the end. The
result is parsed before it is written, and anything but "the same config plus dw" is
refused with the entry to paste. The manifest keeps the exact text; uninstall cuts it
only while it is there verbatim and the rest still parses to the config without dw.

Hermes's docs give no Windows path, so Windows is not registered.
"""

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from dw.setup_state import (
    Manifest,
    SetupError,
    back_up_once,
    beside_python,
    write_text_atomic,
)

NAME = "hermes"
LABEL = "Hermes Agent"
_SERVER = "dw"
_KEY = "mcp_servers"
_HEADER = "# added by dw setup"
# A block-style `mcp_servers:` line, and the indent of the first entry under it
_KEY_LINE = re.compile(rf"^{_KEY}:[ \t]*(?:#[^\n]*)?\n", re.M)
_CHILD = re.compile(r"(?:[ \t]*(?:#[^\n]*)?\n)*( +)[^\s#]")


def config_path() -> Path:
    """Hermes's config file (it may not exist yet)."""
    home = os.environ.get("HERMES_HOME")
    return (Path(home) if home else Path.home() / ".hermes") / "config.yaml"


def _entry(command: str) -> dict:
    return {"command": command, "args": []}


def _entry_text(command: str, indent: str = "  ") -> str:
    quoted = "'" + command.replace("'", "''") + "'"
    return (
        f"{indent}{_HEADER}\n{indent}{_SERVER}:\n"
        f"{indent * 2}command: {quoted}\n{indent * 2}args: []\n"
    )


def _read(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError as e:
        raise SetupError(f"{path} is not UTF-8: {e}") from e
    except OSError as e:
        raise SetupError(f"cannot read {path}: {e}") from e


def _parse(text: str) -> dict | None:
    """The config as a mapping ({} when empty), or None when it is not one, or
    when its `mcp_servers` is not."""
    try:
        data = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError):
        return None
    data = {} if data is None else data
    if not isinstance(data, dict) or not isinstance(data.get(_KEY) or {}, dict):
        return None
    return data


def _without_dw(data: dict) -> dict:
    """`data` less the dw server, and less `mcp_servers` when nothing is left in it."""
    servers = {k: v for k, v in (data.get(_KEY) or {}).items() if k != _SERVER}
    rest = {k: v for k, v in data.items() if k != _KEY}
    return {**rest, _KEY: servers} if servers else rest


def _added(text: str, command: str) -> tuple[str, str]:
    """`text` with the dw entry in it, and the exact text that was inserted."""
    line = _KEY_LINE.search(text)
    if line:
        child = _CHILD.match(text, line.end())
        wrote = _entry_text(command, child[1] if child else "  ")
        return text[: line.end()] + wrote + text[line.end() :], wrote
    lead = "" if not text or text.endswith("\n") else "\n"
    wrote = f"{lead}{_KEY}:\n{_entry_text(command)}"
    return text + wrote, wrote


def _cut(text: str, data: dict, wrote: str) -> str | None:
    """`text` without setup's entry, or None when it is not there verbatim or
    what is left would not be the same config minus dw."""
    if not wrote or text.count(wrote) != 1:
        return None
    rest = text.replace(wrote, "", 1)
    after = _parse(rest)
    if after is None or _without_dw(after) != _without_dw(data):
        return None
    return None if _SERVER in (after.get(_KEY) or {}) else rest


def _recorded(manifest: Manifest) -> dict:
    entry = next(iter(manifest.entries(NAME)), None)
    return (entry or {}).get("detail") or {}


def _ours(data: dict, detail: dict) -> bool:
    """Whether the dw entry is the one setup recorded. Compared parsed, since
    Hermes may rewrite the file's text without changing the entry."""
    command = detail.get("command")
    return bool(command) and (data.get(_KEY) or {}).get(_SERVER) == _entry(command)


def _refuse(path: Path, why: str, command: str) -> SetupError:
    return SetupError(
        f"cannot add dw to {path} ({why}); add this entry by hand:\n"
        f"{_KEY}:\n{_entry_text(command)}"
    )


def register(manifest: Manifest) -> str:
    """Add setup's entry and record it. A dw entry setup did not write is
    reported and left as it is; setup's own, naming another dw-mcp, is replaced."""
    path = config_path()
    if not path.parent.is_dir():
        return f"{LABEL} is not installed; skipped"
    path = Path(os.path.realpath(path))  # write through a symlink, keep it a link
    command = str(beside_python("dw-mcp"))
    existed = path.exists()
    text = _read(path)
    data = _parse(text)
    if data is None:
        raise _refuse(path, "it does not parse as a YAML mapping", command)
    detail = _recorded(manifest)
    base, replacing = text, False
    if _SERVER in (data.get(_KEY) or {}):
        if not _ours(data, detail):
            return (
                f"{LABEL} already has a dw entry in {path} that setup did not "
                "write; left as it is"
            )
        if detail["command"] == command:
            return f"dw is already registered in {LABEL} ({path})"
        rest = _cut(text, data, detail.get("block") or "")
        if rest is None:
            raise _refuse(path, "setup's old entry was reformatted", command)
        base, replacing = rest, True
    # Checked here, not by the parse below: PyYAML takes the last of two equal
    # keys without a word, so a second `mcp_servers:` would look right
    if _KEY in (_parse(base) or {}) and not _KEY_LINE.search(base):
        raise _refuse(path, f"its {_KEY} is not in block style", command)
    updated, wrote = _added(base, command)
    after = _parse(updated)
    if (
        after is None
        or (after.get(_KEY) or {}).get(_SERVER) != _entry(command)
        or _without_dw(after) != _without_dw(data)
    ):
        raise _refuse(path, "the result would not be the same config plus dw", command)
    back_up_once(path)
    write_text_atomic(path, updated, newline="")
    created = detail.get("created", False) if replacing else not existed
    manifest.record(
        NAME,
        _SERVER,
        {"path": str(path), "command": command, "block": wrote, "created": created},
    )
    manifest.save()
    return f"registered dw in {LABEL} ({path})"


def unregister(manifest: Manifest) -> str:
    """Cut the entry setup recorded, if it is still there verbatim (deleting a
    file setup created and left empty); forget the record either way."""
    entry = next(iter(manifest.entries(NAME)), None)
    if entry is None:
        return f"nothing to remove: setup did not register {LABEL}"
    detail = entry.get("detail") or {}
    path = Path(detail["path"]) if detail.get("path") else config_path()
    path = Path(os.path.realpath(path))
    text = _read(path)
    data = _parse(text)
    ours = data is not None and _ours(data, detail)
    rest = _cut(text, data, detail.get("block") or "") if ours else None
    if rest == "" and detail.get("created"):
        path.unlink()
    elif rest is not None:
        write_text_atomic(path, rest, newline="")
    manifest.forget(NAME, entry["key"])
    manifest.save()
    if rest is not None:
        return f"removed dw from {LABEL} ({path})"
    if ours:
        return (
            f"{path} was reformatted since setup; left as it is. Remove dw with "
            "`hermes mcp remove dw`"
        )
    return f"the dw entry in {LABEL} was changed since setup; left as it is"


def state(manifest: Manifest) -> str:
    """`--status`'s word for Hermes, as `setup_clients.client_state` gives them."""
    path = config_path()
    if not path.parent.is_dir():
        return "not installed"
    try:
        data = _parse(_read(path))
    except SetupError:
        return "unparseable"
    if data is None:
        return "unparseable"
    if _SERVER not in (data.get(_KEY) or {}):
        return "not registered"
    return "registered" if _ours(data, _recorded(manifest)) else "foreign"


def reads_skills_from(directory: Path) -> bool:
    """Whether `skills.external_dirs` names `directory`: Hermes reads its own
    `~/.hermes/skills` and only the other directories listed there."""
    try:
        data = _parse(_read(config_path())) or {}
    except SetupError:
        return False
    skills = data.get("skills")
    listed = skills.get("external_dirs") if isinstance(skills, dict) else None
    listed = [listed] if isinstance(listed, str) else listed or []
    return any(
        Path(os.path.expandvars(str(d))).expanduser() == directory for d in listed
    )


@dataclass(frozen=True)
class HermesClient:
    """Hermes's row in `setup_clients.CLIENTS`."""

    name: str = NAME
    label: str = LABEL

    def present(self, platform: str = sys.platform) -> bool:
        return platform != "win32" and config_path().parent.is_dir()

    def register(self, manifest: Manifest, platform: str = sys.platform) -> str:
        if platform == "win32":
            return (
                f"{LABEL} on Windows: skipped, its docs give no Windows path; add "
                "the entry by hand (docs/HARNESSES.md)"
            )
        return register(manifest)

    def unregister(self, manifest: Manifest, platform: str = sys.platform) -> str:
        return unregister(manifest)

    def state(self, manifest: Manifest, platform: str = sys.platform) -> str:
        return "unsupported" if platform == "win32" else state(manifest)
