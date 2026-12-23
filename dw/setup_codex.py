"""Registering dw with Codex CLI: one block appended to its TOML config, and removing exactly that block.

Codex reads `$CODEX_HOME/config.toml`, else `~/.codex/config.toml`, and an MCP
stdio server is a `[mcp_servers.<name>]` table with `command` and `args`
(checked against Codex's config reference and MCP docs, #1986). dw carries no
TOML writer, so setup never rewrites the file: it reads it with `tomllib`,
appends one block (`BLOCK_HEADER` and the table) after every existing byte, and
re-parses the result before writing it, refusing anything that would not parse
(an inline-table `mcp_servers`, say). The manifest keeps the exact block text;
uninstall cuts that text out only while it is still there verbatim, so the file
goes back to its original bytes, and an edited block is the person's.
"""

import json
import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from dw.setup_state import (
    Manifest,
    SetupError,
    back_up_once,
    beside_python,
    read_config_text,
    remove_each,
    write_text_atomic,
)

NAME = "codex"
LABEL = "Codex CLI"
_SERVER = "dw"
BLOCK_HEADER = "# added by dw setup"


def config_path() -> Path:
    """Codex's user config file (it may not exist yet): `$CODEX_HOME/config.toml`,
    else `~/.codex/config.toml`, on every OS."""
    home = os.environ.get("CODEX_HOME")
    return (Path(home) if home else Path.home() / ".codex") / "config.toml"


def _toml_string(value: str) -> str:
    """`value` as a TOML string: a literal string (no escaping, so a Windows
    path stays as it is) unless it holds a quote or a line break, which only a
    basic string can carry."""
    if "'" in value or "\n" in value or "\r" in value:
        return json.dumps(value, ensure_ascii=False)
    return f"'{value}'"


def block(command: str) -> str:
    """The text setup appends: a blank line, its comment and the dw table."""
    return (
        f"\n{BLOCK_HEADER}\n[mcp_servers.{_SERVER}]\n"
        f"command = {_toml_string(command)}\nargs = []\n"
    )


def _snippet(command: str) -> str:
    return block(command).lstrip("\n")


def _parse(text: str) -> dict | None:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None


def _servers(data: dict):
    return data.get("mcp_servers")


def _recorded(manifest: Manifest, path: Path) -> dict:
    """What setup recorded for the config file `path`."""
    entry = manifest.at_path(NAME, path)
    return (entry or {}).get("detail") or {}


def _ours(text: str, data: dict, detail: dict) -> bool:
    """Whether the dw table in `text` is the block setup recorded, unedited."""
    wrote = detail.get("block")
    servers = _servers(data)
    if not (wrote and wrote in text and isinstance(servers, dict)):
        return False
    written = _parse(wrote)
    if written is None:
        return False
    # the parsed table must be exactly what setup wrote: a key added under the
    # block, or a `[mcp_servers.dw.*]` table below it, makes it the person's
    return servers.get(_SERVER) == (_servers(written) or {}).get(_SERVER)


def _cut(text: str, wrote: str) -> str:
    """`text` without the last copy of `wrote` (setup appends, so it is the last)."""
    at = text.rfind(wrote)
    return text[:at] + text[at + len(wrote) :]


def _refuse(path: Path, why: str, command: str) -> SetupError:
    return SetupError(
        f"cannot add dw to {path} ({why}); add this entry by hand:\n{_snippet(command)}"
    )


def register(manifest: Manifest, platform: str = sys.platform) -> str:
    """Append setup's `[mcp_servers.dw]` block to Codex's config and record it.
    A dw table setup did not write is reported and left as it is; setup's own
    block naming another dw-mcp is replaced."""
    path = config_path()
    if not path.parent.is_dir():
        return f"{LABEL} is not installed; skipped"
    path = Path(os.path.realpath(path))  # write through a symlink, keep it a link
    command = str(beside_python("dw-mcp"))
    new = block(command)
    existed = path.exists()
    text = read_config_text(path)
    data = _parse(text)
    if data is None:
        raise _refuse(path, "it does not parse as TOML", command)
    detail = _recorded(manifest, path)
    base, replacing = text, False
    if _ours(text, data, detail):
        if detail["block"] == new:
            return f"dw is already registered in {LABEL} ({path})"
        base, replacing = _cut(text, detail["block"]), True
        data = _parse(base)
        if data is None:
            raise _refuse(path, "it does not parse without setup's old block", command)
    servers = _servers(data)
    if servers is not None and not isinstance(servers, dict):
        raise _refuse(path, "mcp_servers is not a table", command)
    if servers and _SERVER in servers:
        return (
            f"{LABEL} already has a dw entry in {path} that setup did not "
            "write; left as it is"
        )
    updated = base + new
    after = _parse(updated)
    if after is None or (_servers(after) or {}).get(_SERVER) != {
        "command": command,
        "args": [],
    }:
        raise _refuse(
            path, "the appended table would not parse (inline mcp_servers?)", command
        )
    back_up_once(path)
    write_text_atomic(path, updated, newline="")
    # a file setup created stays setup's to delete when its block is replaced
    created = detail.get("created", False) if replacing else not existed
    manifest.record_at(
        NAME,
        _SERVER,
        path,
        {"command": command, "block": new, "created": created},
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


def unregister(manifest: Manifest, platform: str = sys.platform) -> str:
    """Cut each block setup recorded out of its config if it is still there
    verbatim (deleting a file setup created and left empty); forget the record
    either way."""
    entries = manifest.entries(NAME)
    if not entries:
        return f"nothing to remove: setup did not register {LABEL}"
    return remove_each(entries, lambda entry: _remove(manifest, entry))


def _remove(manifest: Manifest, entry: dict) -> str:
    detail = entry.get("detail") or {}
    path = Path(detail["path"]) if detail.get("path") else config_path()
    path = Path(os.path.realpath(path))  # write through a symlink, keep it a link
    wrote = detail.get("block") or ""
    removed = False
    if wrote and path.exists():
        text = read_config_text(path)
        data = _parse(text)
        if data is not None and _ours(text, data, detail):
            rest = _cut(text, wrote)
            if _parse(rest) is not None:
                if rest == "" and detail.get("created"):
                    path.unlink()
                else:
                    write_text_atomic(path, rest, newline="")
                removed = True
    manifest.forget(NAME, entry["key"])
    manifest.save()
    if removed:
        return f"removed dw from {LABEL} ({path})"
    return f"the dw entry in {LABEL} ({path}) was changed since setup; left as it is"


def state(manifest: Manifest, platform: str = sys.platform) -> str:
    """`--status`'s word for Codex: registered, not registered, foreign (a dw
    table setup did not write), not installed or unparseable."""
    path = config_path()
    if not path.parent.is_dir():
        return "not installed"
    try:
        text = read_config_text(path)
    except SetupError:
        return "unparseable"
    data = _parse(text)
    if data is None:
        return "unparseable"
    servers = _servers(data)
    if servers is not None and not isinstance(servers, dict):
        return "unparseable"
    if not servers or _SERVER not in servers:
        return "not registered"
    return "registered" if _ours(text, data, _recorded(manifest, path)) else "foreign"


@dataclass(frozen=True)
class CodexClient:
    """Codex's row in `setup_clients.CLIENTS`: the same four calls a
    `JsonClient` answers, over the append-only TOML block."""

    name: str = NAME
    label: str = LABEL

    def present(self, platform: str = sys.platform) -> bool:
        return config_path().parent.is_dir()

    def register(self, manifest: Manifest, platform: str = sys.platform) -> str:
        return register(manifest, platform)

    def unregister(self, manifest: Manifest, platform: str = sys.platform) -> str:
        return unregister(manifest, platform)

    def state(self, manifest: Manifest, platform: str = sys.platform) -> str:
        return state(manifest, platform)
