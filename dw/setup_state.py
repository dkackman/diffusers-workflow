"""What `dw setup` knows and has changed: the install record, the setup manifest and a safe JSON merge.

The install record (`<root>/install.json`) says how the venv was built - the torch
index, the dw version and the diffusers commit - so an update rebuilds it the same way.
The setup manifest (`setup-manifest.json` in the settings directory) lists every
outside change setup made (a service, a Claude, Codex, Cursor,
Gemini CLI or Hermes registration, a skill link, linger), so `dw setup
--uninstall` undoes exactly those and nothing else. `merge_json_file` is how setup
edits a config file it does not own: it merges, backs the original up to
`<file>.dw-backup` before the first change, and refuses a file it cannot parse rather
than overwrite something the user wrote.
"""

import json
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from dw.security import SecurityError, validate_path
from dw.settings import get_settings_dir

_APP = "diffusers-workflow"
_KINDS = (
    "service",
    "desktop",
    "code-plugin",
    "code-marketplace",
    "code-mcp",
    "codex",
    "cursor",
    "gemini",
    "hermes",
    "skill",
    "shim",
    "linger",
)


class SetupError(Exception):
    """Setup cannot continue; the message names the file or step at fault."""


def install_root() -> Path:
    """Where dw is installed: `DW_INSTALL_ROOT`, else the per-OS user data directory.

    The override goes through `validate_path()` with no base (the root is the
    user's choice): normalized, and refused with a SetupError on traversal."""
    override = os.environ.get("DW_INSTALL_ROOT")
    if override:
        try:
            return Path(validate_path(override))
        except SecurityError as e:
            raise SetupError(f"DW_INSTALL_ROOT {override!r} refused: {e}") from e
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / _APP
    return Path.home() / ".local" / "share" / _APP


def shim_dir() -> Path:
    """The directory of launcher shims. The same path on every OS, because the
    Claude plugin's launchers (`plugins/dw/bin/`) name it."""
    return Path.home() / ".local" / "share" / _APP / "bin"


def beside_python(name: str, platform: str | None = None) -> Path:
    """The executable `name` beside the interpreter running now.

    Everything setup registers (the service's dw-serve, Claude's dw-mcp, the
    Update button's `dw setup`) names this, not the install root's venv: a
    checkout running `venv/bin/dw setup` then registers its own venv, and an
    installed copy's interpreter is the install root's venv anyway.
    """
    suffix = ".exe" if (platform or sys.platform) == "win32" else ""
    return Path(sys.executable).parent / f"{name}{suffix}"


# Where Homebrew and the npm global prefix put `claude` on macOS and Linux
CLAUDE_SYSTEM_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")


def claude_executable(platform: str | None = None) -> str | None:
    """The `claude` CLI: on PATH, else where its installers put it.

    The service dw-serve runs under (and so the Update button's `dw setup`)
    gets the service manager's short PATH, which rarely holds `claude`. The
    full path is also what lets Windows run npm's `claude.cmd` without a
    shell.
    """
    found = shutil.which("claude")
    if found:
        return found
    home = Path.home()
    if (platform or sys.platform) == "win32":
        appdata = os.environ.get("APPDATA") or str(home / "AppData" / "Roaming")
        names = ("claude.exe", "claude.cmd")
        dirs = [
            home / ".local" / "bin",
            Path(appdata) / "npm",
            home / ".claude" / "local",
        ]
    else:
        names = ("claude",)
        dirs = [home / ".local" / "bin", home / ".claude" / "local"]
        dirs += [Path(d) for d in CLAUDE_SYSTEM_DIRS]
    for directory in dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


class UnparseableConfig(SetupError):
    """A file that exists and reads, but is not a JSON object."""


def read_json_object(path: Path, what: str) -> dict:
    """The JSON object in `path`; a missing or empty file is `{}`.

    The one decision of whether a setup-touched config parses: `merge_json_file`,
    the JSON clients' snippet refusal and `--status` all ask here. A file that
    cannot be read raises `SetupError`; one that reads but is not a JSON object
    (comments, bad UTF-8, a list) raises `UnparseableConfig`.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError as e:
        raise UnparseableConfig(f"{what} {path} is not valid JSON: {e}") from e
    except OSError as e:
        raise SetupError(f"cannot read {what} {path}: {e}") from e
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise UnparseableConfig(f"{what} {path} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise UnparseableConfig(f"{what} {path} is not a JSON object")
    return data


def read_install_record(root: Path | None = None) -> dict | None:
    """The install record, or None when there is none."""
    path = (root if root is not None else install_root()) / "install.json"
    if not path.exists():
        return None
    return read_json_object(path, "install record")


class Manifest:
    """The changes setup made outside the install root, by kind and key."""

    def __init__(self, path: Path, entries: list[dict]):
        self._path = path
        self._entries = entries

    @classmethod
    def load(cls, path: Path | None = None) -> "Manifest":
        path = path if path is not None else get_settings_dir() / "setup-manifest.json"
        data = read_json_object(path, "setup manifest")
        entries = data.get("entries", [])
        if not isinstance(entries, list):
            raise SetupError(f"setup manifest {path} has no entries list")
        for entry in entries:
            if not (
                isinstance(entry, dict)
                and isinstance(entry.get("kind"), str)
                and isinstance(entry.get("key"), str)
            ):
                raise SetupError(
                    f"setup manifest {path} has a malformed entry: {entry!r}"
                )
        return cls(path, entries)

    def record(self, kind: str, key: str, detail: dict) -> None:
        if kind not in _KINDS:
            raise SetupError(f"unknown manifest kind {kind!r}")
        self.forget(kind, key)
        self._entries.append({"kind": kind, "key": key, "detail": detail})

    def forget(self, kind: str, key: str) -> None:
        self._entries = [
            e for e in self._entries if not (e["kind"] == kind and e["key"] == key)
        ]

    def entries(self, kind: str | None = None) -> list[dict]:
        return [e for e in self._entries if kind is None or e["kind"] == kind]

    def has(self, kind: str, key: str) -> bool:
        return any(e["kind"] == kind and e["key"] == key for e in self._entries)

    def at_path(self, kind: str, path: Path) -> dict | None:
        """The `kind` entry recorded for the config file `path`, symlinks resolved."""
        real = os.path.realpath(path)
        for entry in self.entries(kind):
            recorded = (entry.get("detail") or {}).get("path")
            if recorded and os.path.realpath(recorded) == real:
                return entry
        return None

    def record_at(self, kind: str, name: str, path: Path, detail: dict) -> None:
        """Record `detail` for the config file `path`, one entry per file: a client
        whose home moved (`HERMES_HOME`, `CODEX_HOME`) keeps the earlier file's
        entry, so uninstall removes both. The first entry's key is `name`."""
        entry = self.at_path(kind, path)
        if entry:
            key = entry["key"]
        else:
            key = f"{name}:{path}" if self.has(kind, name) else name
        self.record(kind, key, {**detail, "path": str(path)})

    def save(self) -> None:
        _write_atomic(self._path, {"entries": self._entries})


def remove_recorded(
    manifest: Manifest,
    kind: str,
    label: str,
    remove: Callable[[Manifest, dict], str],
) -> str:
    """`remove` every `kind` entry setup recorded; one that fails stays recorded
    and does not stop the others, and the step then raises with every outcome."""
    entries = manifest.entries(kind)
    if not entries:
        return f"nothing to remove: setup did not register {label}"
    done: list[str] = []
    failed: list[str] = []
    for entry in entries:
        try:
            done.append(remove(manifest, entry))
        except (SetupError, OSError) as e:
            failed.append(str(e))
    if failed:
        raise SetupError("; ".join(failed + done))
    return "; ".join(done)


def elsewhere_note(manifest: Manifest, kind: str, path: Path) -> str:
    """A note naming the other config files setup still has a `kind` entry in."""
    here = manifest.at_path(kind, path)
    others = [e["detail"]["path"] for e in manifest.entries(kind) if e != here]
    if not others:
        return ""
    return f"; also recorded in {', '.join(others)} (--uninstall removes each)"


def _write_atomic(path: Path, data: dict) -> None:
    write_text_atomic(path, json.dumps(data, indent=2) + "\n")


def read_config_text(path: Path) -> str:
    """The file's text, '' when it does not exist; one that cannot be read or
    decoded raises SetupError."""
    try:
        return path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError as e:
        raise SetupError(f"{path} is not UTF-8: {e}") from e
    except OSError as e:
        raise SetupError(f"cannot read {path}: {e}") from e


def write_text_atomic(path: Path, text: str, newline: str | None = None) -> None:
    """Write beside the target and `os.replace` it, so a crash never leaves half a file.

    `newline` is `open`'s: `""` writes `text` byte for byte, None translates
    `\n` to the OS's line ending, as the JSON configs always were."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)
        if path.exists():  # keep the target's permission bits (mkstemp makes 0600)
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def back_up_once(path: Path) -> None:
    """Copy a non-empty `path` to `<path>.dw-backup`, unless a backup is there
    already: the first original is the one kept."""
    backup = path.with_name(path.name + ".dw-backup")
    if path.exists() and path.read_bytes().strip() and not backup.exists():
        data = path.read_bytes()
        # created owner-only, then given the original's mode: it can hold tokens
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(backup, stat.S_IMODE(path.stat().st_mode))


def merge_json_file(path: Path, update: Callable[[dict], dict]) -> bool:
    """Apply `update` to the JSON object in `path`; return whether the file changed.

    A missing or empty file is `{}`. The original is copied to `<path>.dw-backup`
    before the first change and the backup is never overwritten. A file that does
    not parse raises `SetupError` and is left as it was.
    """
    path = Path(os.path.realpath(path))  # write through a symlink, keep it a link
    current = read_json_object(path, "config file")
    updated = update(json.loads(json.dumps(current)))
    if updated == current:
        return False
    back_up_once(path)
    _write_atomic(path, updated)
    return True
