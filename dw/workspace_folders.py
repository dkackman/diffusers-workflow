"""Workspace folders: which folder of the web UI's sidebar a workspace is
filed in.

Display only. A workspace stays '<root>/<name>' whatever folder it is shown
under, so no path, reference, job or URL changes when it is filed; that is
why this is one small file at the root and not a directory move.

The file holds `{"placed": {<workspace>: <folder>}}`. A folder is only a name
its workspaces share: it exists while it holds one, and renaming it places
its workspaces under the new name. `""` is a workspace a person took out of a
folder, which the sidebar then leaves alone; one never placed is absent, and
the sidebar may still group it by its name's prefix.
"""

import json
import os
import threading
import unicodedata

from .runs import write_json_atomic
from .security import MAX_WORKSPACE_NAME_LENGTH, InvalidInputError
from .workspace import DEFAULT_WORKSPACE_NAME

# Starts with a dot, which no workspace name can, so it needs no reserving
FOLDERS_FILE_NAME = ".workspace-folders.json"

_lock = threading.Lock()


def clean_folder_name(name):
    """The folder name as stored: '' for no folder, else trimmed and checked.
    It is a label, never a path, so spaces and punctuation are fine."""
    name = unicodedata.normalize("NFC", name).strip()
    if len(name) > MAX_WORKSPACE_NAME_LENGTH:
        raise InvalidInputError(
            f"a folder name is at most {MAX_WORKSPACE_NAME_LENGTH} characters, "
            f"got {len(name)}"
        )
    if any(unicodedata.category(c) in ("Cc", "Cs") for c in name):
        raise InvalidInputError("a folder name cannot hold control characters")
    return name


def read_placed(root):
    """Every placement on file. A file that is missing or unreadable is no
    folders, never an error: the workspaces themselves are all still there."""
    try:
        with open(os.path.join(root, FOLDERS_FILE_NAME), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    placed = data.get("placed") if isinstance(data, dict) else None
    if not isinstance(placed, dict):
        return {}
    return {
        name: folder
        for name, folder in placed.items()
        if isinstance(folder, str) and name != DEFAULT_WORKSPACE_NAME
    }


def place_workspaces(root, changes, known):
    """Apply `{workspace: folder}` in one write and answer every placement.

    A folder of `""` takes the workspace out; None forgets it was ever
    placed. `known` is the root's workspace names: a placement of one that is
    gone is dropped on the way.

    Raises:
        InvalidInputError: For the default workspace, which is never filed,
            or a name a folder cannot take
        FileNotFoundError: For a workspace that is not there
    """
    cleaned = {}
    for name, folder in changes.items():
        if name == DEFAULT_WORKSPACE_NAME:
            raise InvalidInputError("The default workspace cannot be put in a folder")
        if name not in known:
            raise FileNotFoundError(f"No such workspace: {name}")
        cleaned[name] = None if folder is None else clean_folder_name(folder)
    with _lock:
        before = read_placed(root)
        placed = {**before, **cleaned}
        placed = {
            name: folder
            for name, folder in sorted(placed.items())
            if folder is not None and name in known
        }
        if placed != before:
            write_json_atomic(os.path.join(root, FOLDERS_FILE_NAME), {"placed": placed})
    return placed


def forget_workspace(root, name):
    """Drop a deleted workspace's placement, so one made later under the same
    name starts outside every folder."""
    with _lock:
        placed = read_placed(root)
        if placed.pop(name, None) is not None:
            write_json_atomic(os.path.join(root, FOLDERS_FILE_NAME), {"placed": placed})
