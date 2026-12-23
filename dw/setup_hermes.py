"""Registering dw with Hermes Agent: one entry added to its YAML config, and removing exactly that entry.

Hermes reads `$HERMES_HOME/config.yaml`, else `~/.hermes/config.yaml`, and an MCP
stdio server is `mcp_servers.<name>` with `command` and `args` (checked against
Hermes's MCP docs and config reference). A YAML library would drop the file's
comments, so setup edits text, as `setup_codex` does: the entry goes right under an
existing `mcp_servers:` line (an empty `mcp_servers: {}` or `~` is opened into one),
else in a new `mcp_servers:` block at the end; CRLF and a BOM are kept. The
result is parsed before it is written, and anything but "the same config plus dw" is
refused with the entry to paste. The manifest keeps the exact text, per config file;
uninstall cuts it (or, once another server shares the block, the entry's own lines)
only while verbatim and the rest still parses to the config without dw.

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
    read_config_text,
    remove_each,
    write_text_atomic,
)

NAME = "hermes"
LABEL = "Hermes Agent"
_SERVER = "dw"
_KEY = "mcp_servers"
_HEADER = "# added by dw setup"
_BOM = "\ufeff"  # kept in the file; the line patterns below match without it
# A block-style `mcp_servers:` line, and the indent of the first entry under it
_KEY_LINE = re.compile(rf"^{_KEY}:[ \t]*(?:#[^\n]*)?(?:\r?\n|\Z)", re.M)
_CHILD = re.compile(r"(?:[ \t]*(?:#[^\n]*)?\r?\n)*( +)[^\s#]")
# An `mcp_servers` with nothing in it, written as a value on its own line
_EMPTY_LINE = re.compile(
    rf"^{_KEY}:[ \t]*(?:\{{[ \t]*\}}|~|null|Null|NULL)"
    r"(?P<comment>(?:[ \t]+#[^\r\n]*)?)[ \t]*(?:\r?\n|\Z)",
    re.M,
)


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


def _added(text: str, command: str) -> tuple[str, str, str]:
    """`text` with the dw entry in it, the exact text that was written, and the
    text it took the place of ('' unless `mcp_servers` was an empty value)."""
    bom = _BOM if text.startswith(_BOM) else ""
    body = text.removeprefix(_BOM)
    newline = "\r\n" if "\r\n" in body else "\n"

    def entry(indent: str = "  ") -> str:
        return _entry_text(command, indent).replace("\n", newline)

    line = _KEY_LINE.search(body)
    if line:
        child = _CHILD.match(body, line.end())
        lead = "" if line[0].endswith("\n") else newline
        wrote, was = lead + entry(child[1] if child else "  "), ""
        start = end = line.end()
    elif empty := _EMPTY_LINE.search(body):
        wrote = f"{_KEY}:{empty['comment']}{newline}{entry()}"
        was, (start, end) = empty[0], empty.span()
    else:
        lead = "" if not body or body.endswith("\n") else newline
        wrote, was = f"{lead}{_KEY}:{newline}{entry()}", ""
        start = end = len(body)
    return bom + body[:start] + wrote + body[end:], wrote, was


def _cut(text: str, data: dict, detail: dict) -> str | None:
    """`text` without setup's entry, or None when it cannot be cut: what setup
    wrote is put back as it was, else (another server now shares the
    `mcp_servers:` setup wrote) only the entry's own lines go. Either must
    leave the same config minus dw."""
    wrote = detail.get("block") or ""
    at = wrote.find(_HEADER)
    entry = wrote[wrote.rfind("\n", 0, at) + 1 :] if at >= 0 else ""
    for old, new in ((wrote, detail.get("was") or ""), (entry, "")):
        if not old or text.count(old) != 1:
            continue
        rest = text.replace(old, new, 1)
        after = _parse(rest)
        if after is None or _without_dw(after) != _without_dw(data):
            continue
        if _SERVER not in (after.get(_KEY) or {}):
            return rest
    return None


def _recorded(manifest: Manifest, path: Path) -> dict:
    """What setup recorded for the config file `path`."""
    entry = manifest.at_path(NAME, path)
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
    text = read_config_text(path)
    data = _parse(text)
    if data is None:
        raise _refuse(path, "it does not parse as a YAML mapping", command)
    detail = _recorded(manifest, path)
    base, replacing = text, False
    if _SERVER in (data.get(_KEY) or {}):
        if not _ours(data, detail):
            return (
                f"{LABEL} already has a dw entry in {path} that setup did not "
                "write; left as it is"
            )
        if detail["command"] == command:
            return f"dw is already registered in {LABEL} ({path})"
        rest = _cut(text, data, detail)
        if rest is None:
            raise SetupError(
                f"the dw entry in {path} names {detail['command']}, and the file "
                "was rewritten since setup, so setup cannot replace it; remove it "
                "with `hermes mcp remove dw`, then run dw setup again"
            )
        base, replacing = rest, True
    # Checked here, not by the parse below: PyYAML takes the last of two equal
    # keys without a word, so a second `mcp_servers:` would look right
    body = base.removeprefix(_BOM)
    block_style = _KEY_LINE.search(body) or _EMPTY_LINE.search(body)
    if _KEY in (_parse(base) or {}) and not block_style:
        raise _refuse(path, f"its {_KEY} is not in block style", command)
    updated, wrote, was = _added(base, command)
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
    manifest.record_at(
        NAME,
        _SERVER,
        path,
        {"command": command, "block": wrote, "was": was, "created": created},
    )
    manifest.save()
    return f"registered dw in {LABEL} ({path}){_elsewhere(manifest, path)}"


def _elsewhere(manifest: Manifest, path: Path) -> str:
    """A note naming the other config files setup still has an entry in."""
    here = manifest.at_path(NAME, path)
    others = [e["detail"]["path"] for e in manifest.entries(NAME) if e != here]
    if not others:
        return ""
    return f"; also recorded in {', '.join(others)} (--uninstall removes each)"


def unregister(manifest: Manifest) -> str:
    """Cut each entry setup recorded, if its lines are still there verbatim
    (deleting a file setup created and left empty); forget the record either way."""
    entries = manifest.entries(NAME)
    if not entries:
        return f"nothing to remove: setup did not register {LABEL}"
    return remove_each(entries, lambda entry: _remove(manifest, entry))


def _remove(manifest: Manifest, entry: dict) -> str:
    detail = entry.get("detail") or {}
    path = Path(detail["path"]) if detail.get("path") else config_path()
    path = Path(os.path.realpath(path))
    text = read_config_text(path)
    data = _parse(text)
    ours = data is not None and _ours(data, detail)
    rest = _cut(text, data, detail) if ours else None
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
            f"the dw entry in {path} is no longer laid out as setup wrote it "
            "(the file was rewritten or rearranged), so it was left. Remove it "
            "with `hermes mcp remove dw`"
        )
    return f"the dw entry in {LABEL} ({path}) was changed since setup; left as it is"


def state(manifest: Manifest) -> str:
    """`--status`'s word for Hermes, as `setup_clients.client_state` gives them."""
    path = config_path()
    if not path.parent.is_dir():
        return "not installed"
    try:
        data = _parse(read_config_text(path))
    except SetupError:
        return "unparseable"
    if data is None:
        return "unparseable"
    if _SERVER not in (data.get(_KEY) or {}):
        return "not registered"
    return "registered" if _ours(data, _recorded(manifest, path)) else "foreign"


def reads_skills_from(directory: Path) -> bool:
    """Whether `skills.external_dirs` names `directory`: Hermes reads its own
    `~/.hermes/skills` and only the other directories listed there."""
    try:
        data = _parse(read_config_text(config_path())) or {}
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
