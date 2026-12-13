"""Which of the server's workspaces this session works in.

A server holds several - each with its own workflows, assets and outputs,
all sharing one prompt library - and several agents can work against one
server without sharing a namespace. The selection is a session default
rather than a parameter on every tool: switching is then one visible call in
the transcript instead of an argument that can be forgotten on the one call
where it mattered.
"""

import logging

from packaging.version import InvalidVersion, Version

from dw_mcp.client import DEFAULT_WORKSPACE, DwApiError, api_path, clip_note, project
from dw_mcp import catalog

logger = logging.getLogger(__name__)


# What a compact workspace entry keeps: enough to choose one or judge its
# size, nothing that only naming its folders needs
WORKSPACE_SUMMARY_FIELDS = ("name", "default", "usage", "note")

# What create_workspace answers with: the name to address it by, never the
# folders the server made for it - no MCP response carries an absolute
# server path unasked (#521, #527, GHSA-crqf-hw9p-r739)
CREATED_WORKSPACE_FIELDS = ("name", "default")

# dw.serve --mcp builds one DwClient for every connected agent (#298) - the
# pin is server-global there, not per-session, and that is a deliberate scope
# decision (this server is single-user) rather than a bug to fix with session
# tracking. The one thing owed to a caller is honesty: when the mounted
# client's pin is about to move away from a workspace that was not the
# default, warn - it may be this same caller switching again, or it may be
# another connected agent's work about to lose its isolation
_CONCURRENT_PIN_WARNING = (
    "This server's MCP mount shares workspace state across every connected "
    "client (dw.serve --mcp has no per-session pin). The pin was "
    "'{previous}' and is now '{name}' - if another agent is also connected, "
    "its calls saw the workspace change too, and its next switch will "
    "change what this session sees. Pass workspace='{name}' on calls that "
    "accept it if you need isolation from other clients."
)


def _switch(client, name):
    """Set client.workspace to `name`, returning a warning string when the
    mounted (shared) client is about to overwrite a pin already in use for
    something other than the default - see `_CONCURRENT_PIN_WARNING`."""
    previous = client.workspace
    warning = None
    if client.mounted and previous != DEFAULT_WORKSPACE and previous != name:
        warning = _CONCURRENT_PIN_WARNING.format(previous=previous, name=name)
        logger.warning(
            "mcp workspace pin changed from %r to %r on the shared mounted "
            "client - another connected agent may be affected",
            previous,
            name,
        )
    client.workspace = name
    return warning


def list_workspaces(client, detail=False):
    """The workspaces on the server, and which one this session is using.

    Compact by default - each entry cut to `name`, `default`, `usage`
    (files/bytes) and its `note` (clipped, `note_truncated` when cut) -
    because a server that has accumulated dozens of
    workspaces across episodes and regression runs answers in the tens of
    KB otherwise for a question that is usually "which workspaces exist and
    how big are they" (#249). Pass `detail=True` for each entry's full
    folder paths (`root`, `workflows`, `assets`, `outputs`, `prompts`,
    `common_assets`), needed before naming one to `use_workspace` or a
    remote read.
    """
    result = client.get_json("/api/workspaces")
    if not detail:
        entries = result.get("workspaces")
        if isinstance(entries, list):
            result = {
                **result,
                "workspaces": [
                    clip_note(project(entry, WORKSPACE_SUMMARY_FIELDS))
                    for entry in entries
                    if isinstance(entry, dict)
                ],
                "note": (
                    "Compact: each entry is name/default/usage and any note. "
                    "Call list_workspaces(detail=True) for full folder paths."
                ),
            }
    return {**result, "current": client.workspace}


def use_workspace(client, name):
    """Work in a different workspace for the rest of this session.

    Checked against the server before it takes effect: a typo that silently
    scoped every later call to a workspace that does not exist would fail
    one call at a time, far from its cause.
    """
    name = name or DEFAULT_WORKSPACE
    listing = client.get_json("/api/workspaces")
    entries = listing.get("workspaces")
    # Membership is checked when the server said what it has. A listing that
    # does not say is not grounds to refuse: the request reached the server,
    # and a name it does not know will be refused by the next call that uses
    # it - with the name in the message, which is what matters
    known = (
        [entry["name"] for entry in entries if isinstance(entry, dict)]
        if isinstance(entries, list)
        else None
    )
    if known and name not in known:
        raise DwApiError(
            f"No workspace named '{name}' on this server. It has: "
            f"{', '.join(known)}. Create one with create_workspace."
        )
    warning = _switch(client, name)
    result = {"current": name, "workspaces": known or [name]}
    if warning:
        result["warning"] = warning
    return result


def create_workspace(client, name, use=False):
    """Make a new workspace on the server. It gets its own workflows, assets
    and outputs, and shares the server's one prompt library. Creating it
    does not switch to it unless `use` is true - the natural
    create-then-run sequence otherwise runs in the workspace the session
    was already in, and the result says which that is.

    The answer names the workspace, not its folders; list_workspaces
    (detail=True) is the opt-in for those."""
    body = project(
        client.post_json("/api/workspaces", {"name": name}), CREATED_WORKSPACE_FIELDS
    )
    warning = _switch(client, name) if use else None
    result = {
        **body,
        "current": client.workspace,
        "next": (
            f"This session now works in '{client.workspace}'."
            if use
            else f"This session still works in '{client.workspace}' - call "
            f"use_workspace('{name}') or pass workspace='{name}' to "
            f"run_workflow before running anything meant for it."
        ),
    }
    if warning:
        result["warning"] = warning
    return result


def copy_to_workspace(client, destination, runs=None, assets=None, source=None):
    """Copy runs and assets into another workspace under the same root.
    `source` defaults to this session's workspace. The server hard-links
    media and copies sidecars, skips what the destination already holds
    (`already_present`), refuses a differing asset at the same path, and
    reports renumbered `vN` and warnings."""
    source = source or client.workspace
    return client.post_json(
        api_path("api", "workspaces", destination, "copy"),
        {"source": source, "runs": list(runs or []), "assets": list(assets or [])},
    )


def delete_workspace(client, name, acknowledged_cost=False):
    """Delete a workspace and every workflow, asset and generated file in it.

    Refuses without `acknowledged_cost=True`, and reports what it would
    remove instead - a count of files is what makes this an informed choice
    rather than a surprise.
    """
    if not acknowledged_cost:
        # Unacknowledged, the server answers 409 with what it would remove -
        # which the client turns into the error text below, so the count
        # reaches the caller rather than a bare refusal. A name that fails
        # for another reason (404 not found, 400 for the default workspace)
        # never reaches that 409, and acknowledging cannot fix it - the
        # acknowledgement sentence belongs only on the 409
        try:
            client.delete_json(api_path("api", "workspaces", name))
        except DwApiError as e:
            if e.status_code == 409:
                raise DwApiError(
                    f"{e} Call delete_workspace again with "
                    f"acknowledged_cost=True to proceed."
                )
            raise
        raise DwApiError(
            f"Deleting workspace '{name}' removes everything in it. Call "
            f"again with acknowledged_cost=True to proceed."
        )
    result = client.delete_json(
        api_path("api", "workspaces", name), params={"acknowledged": "true"}
    )
    if client.workspace == name:
        client.workspace = DEFAULT_WORKSPACE
    return {**result, "current": client.workspace}


def server_info(client, cache_entries=False):
    """What this installation can do and where it keeps things: the
    accelerator, version, directories, and which workspace this session works
    in. The directories are the session workspace's. `cache_entries` lists
    each entry of a cache that has them (the quantized cache).
    """
    # /api/server answers for the session's workspace (the client scopes
    # every request), so its directories are already this workspace's
    info = catalog.get_server_info(client)
    info["workspace"] = client.workspace
    caches = _cache_sizes(client, cache_entries)
    if caches is not None:
        info["caches"] = caches
    plugin = plugin_status(info.get("version"))
    if plugin is not None:
        info["plugin"] = plugin
    return info


# How a user brings the dw Claude Code plugin up to date (#1535). Claude Code
# has no `/plugin update` slash command (only the shell's `claude plugin
# update`, and the /plugin panel's "Update now"), so the in-session commands
# are a marketplace refresh then a reinstall - a wrong command is worse than
# none (Don's ruling on #1535's Q2).
# `dw` and `dw-remote` load the same skills, so the server can't tell which one
# the client has: both pairs are listed, each under the line saying whose it is.
# Installing `dw` over `dw-remote` brings back a server that fails to start
# (#1940)
PLUGIN_UPDATE_COMMANDS = (
    "/plugin marketplace update diffusers-workflow",
    "Then run one pair only, for the plugin you have (your dw skills are "
    "prefixed dw: or dw-remote:). Never install the other.",
    "If you have dw:",
    "/plugin uninstall dw@diffusers-workflow",
    "/plugin install dw@diffusers-workflow",
    "If you have dw-remote:",
    "/plugin uninstall dw-remote@diffusers-workflow",
    "/plugin install dw-remote@diffusers-workflow",
)


def plugin_current_from(version):
    """The oldest dw plugin release that counts as current against a server
    at `version`, or None when `version` won't parse.

    A release X.Y.Z gives X.Y.0. A pre-release X.Y.Z-... gives X.(Y-1).0,
    the last minor that could have shipped - otherwise every session against
    a develop server would flag the latest released plugin - or X.Y.0 when Y
    is 0."""
    if not isinstance(version, str):
        return None
    try:
        parsed = Version(version)
    except InvalidVersion:
        return None
    major, minor = parsed.major, parsed.minor
    if parsed.is_prerelease and minor > 0:
        minor -= 1
    return f"{major}.{minor}.0"


def plugin_status(version):
    """The `plugin` block get_server_info carries: the floor a loaded dw
    skill's stated release is compared with, and the commands that update
    the plugin. None when the server's version won't parse."""
    current_from = plugin_current_from(version)
    if current_from is None:
        return None
    return {"current_from": current_from, "update": list(PLUGIN_UPDATE_COMMANDS)}


# What get_server_info carries of each cache: enough to see what dw's disk use
# is. The root, cost and last-used time stay in GET /api/caches, for the page
# that clears them
_CACHE_FIELDS = ("name", "bytes", "files", "enabled", "clearable", "disk_free")


def _cache_sizes(client, cache_entries=False):
    """dw's disk caches (#828), or None from a server without /api/caches -
    the rest of get_server_info doesn't depend on them."""
    try:
        listing = client.get_json("/api/caches")
    except DwApiError:
        return None
    caches = listing.get("caches") if isinstance(listing, dict) else None
    if not isinstance(caches, list):
        return None
    return [
        _cache_summary(cache, cache_entries)
        for cache in caches
        if isinstance(cache, dict)
    ]


# What `cache_entries` carries of each entry: which model component it holds
_ENTRY_FIELDS = (
    "id",
    "model",
    "subfolder",
    "component",
    "bytes",
    "files",
    "unreadable",
    "created",
    "last_hit",
)


def _cache_summary(cache, cache_entries=False):
    summary = {field: cache.get(field) for field in _CACHE_FIELDS}
    # A cache with entries (quantized) is counted; `cache_entries` lists them
    entries = cache.get("entries")
    if isinstance(entries, list):
        summary["entry_count"] = len(entries)
        if cache_entries:
            summary["entries"] = [
                {field: entry.get(field) for field in _ENTRY_FIELDS}
                for entry in entries
                if isinstance(entry, dict)
            ]
    return summary
