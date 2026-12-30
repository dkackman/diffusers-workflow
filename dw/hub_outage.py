"""A component load during a Hugging Face Hub outage (#1877).

With the Hub unreachable, huggingface_hub's own per-file downloads fall back
to the local cache, but diffusers' sharded-checkpoint path calls
`model_info()` unguarded unless `local_files_only` is set, so a component
whose every file is on disk still fails to load. A load that failed with a
*connection-class* error - the Hub could not be reached at all, or its
gateway answered 502, 503 or 504 for it; not a 4xx or 500 the Hub answered
with, and not an out-of-memory - is retried once with
`local_files_only=True`. That reads only what is on disk for the revision the
workflow asked for (an unpinned `main` is the cached `main`).

A retry that loads emits the job warning `hub_unreachable_cached`, naming the
component, repo, revision asked for and the cached commit it loaded. A retry
that fails does so with "the Hub was unreachable and `<repo>` at `<revision>`
is not fully in the local cache", carrying the network error and what the
retry itself failed with (a missing file, usually; not always).

The offline reads of the hub cache live here too: `_cached_file` and
`resolve_commit` (the commit a revision names on disk), which the retry's
warning, `dw.quantized_cache`'s key and the download plan share - here, below
`component_load`, so none of them imports back up.

Two callers: `component_load.load_checked` (the modular path, where diffusers
swallows the exception and only its logged text is left, so the test reads
that text, whole) and `pipeline_processors.components.load_component` (the
standard path, `from_pretrained` or `from_single_file`, where the exception
itself is tested along its cause chain). `hub_file_url`, which says what repo
and file a `from_single_file` URL is, is shared with `dw.plan_downloads`.
"""

import functools
import importlib
import logging
import os
import re
import socket

from .events import emit_warning

logger = logging.getLogger("dw")

WARNING_KIND = "hub_unreachable_cached"

# Where a logged traceback starts: diffusers' own "Traceback:" line, or
# Python's header. format_exc() puts the first chained cause after the former
_TRACEBACK_START = re.compile(r"^Traceback\b", re.MULTILINE)

# The Hub could not be reached: a refused, reset or timed-out connection, a
# transport failure, no route, or a name that would not resolve. The names
# are httpx's (and httpx2's, and httpcore's) transport errors, as
# `_connection_types` takes them by class on the standard path
_CONNECTION_TEXT = re.compile(
    r"\b(?:ConnectError|ConnectTimeout|ReadTimeout|ReadError|WriteError"
    r"|RemoteProtocolError|TransportError|ConnectionError|ConnectionResetError)\b"
    r"|Connection refused|Connection reset|Network is unreachable|timed out"
    r"|getaddrinfo|\[Errno -[23]\]|\[Errno 8\] nodename"
    r"|Name or service not known|Temporary failure in name resolution"
    r"|nodename nor servname"
)
# The gateway in front of the Hub answering that the Hub is down: an outage
# like an unreached one (#1899). A 500 is not here - the Hub itself answered,
# and the fault can be the request's. The wordings are requests' and httpx's
GATEWAY_STATUSES = frozenset({502, 503, 504})
_GATEWAY_TEXT = re.compile(r"\b50[234] Server Error|Server error '50[234] ")
# The Hub answered (a 4xx/5xx), or the load ran out of memory: never an
# outage. `LocalEntryNotFoundError` - huggingface_hub's "not on the Hub and
# not in the cache" during an outage - is not an `EntryNotFoundError` here
_NOT_UNREACHABLE_TEXT = re.compile(
    r"\b[45]\d\d (?:Client|Server) Error"
    r"|(?<![A-Za-z])(?:RepositoryNotFoundError|RevisionNotFoundError"
    r"|EntryNotFoundError|GatedRepoError|HfHubHTTPError)"
    r"|OutOfMemoryError|out of memory",
)


def _connection_types():
    """The exception classes that say the Hub could not be reached.
    huggingface_hub 2.x raises its own transport's (`huggingface_hub.utils
    .httpx`, the `httpx2` package), no subclass of `httpx`'s: both are taken,
    so a connect or read timeout, a reset and "Network is unreachable" count
    whichever client raised them (#1899)."""
    types = [socket.gaierror, ConnectionRefusedError, ConnectionResetError]
    try:
        from huggingface_hub import utils

        types.append(utils.httpx.TransportError)
    except (ImportError, AttributeError):  # huggingface_hub 1.x: plain httpx
        pass
    for module, name in (("httpx", "TransportError"), ("requests", "ConnectionError")):
        try:
            types.append(getattr(importlib.import_module(module), name))
        except (ImportError, AttributeError):  # pragma: no cover
            pass
    return tuple(types)


def _status(error):
    from huggingface_hub.errors import HfHubHTTPError

    if not isinstance(error, HfHubHTTPError):
        return None
    return getattr(getattr(error, "response", None), "status_code", None)


def _answered_or_oom(error):
    if _status(error) is not None:
        return True
    return _NOT_UNREACHABLE_TEXT.search(type(error).__name__) is not None


def is_connection_error(error):
    """Whether an exception, or anything in its cause/context chain, says
    the Hub could not be reached or its gateway answered for it (502, 503,
    504) - and nothing in it says the Hub answered or memory ran out."""
    connection = _connection_types()
    seen = set()
    found = False
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if _status(error) in GATEWAY_STATUSES:
            found = True
        elif _answered_or_oom(error):
            return False
        elif isinstance(error, connection):
            found = True
        error = error.__cause__ or error.__context__
    return found


def _exception_lines(message):
    """A logged failure's exception lines, every chained cause included. A
    frame's indented source line (huggingface_hub's own `except
    RepositoryNotFoundError`) names errors nothing raised, so it is left out."""
    start = _TRACEBACK_START.search(message)
    if start is None:
        return message.splitlines()
    return [
        line
        for line in message[start.start() :].splitlines()
        if line and not line[0].isspace()
    ]


def connection_error_line(message):
    """The exception line in diffusers' whole logged failure - its traceback,
    chained causes included, never the shortened text a user is shown - that
    says the Hub could not be reached (a gateway's 502, 503 or 504 included);
    None when it doesn't, or when another line says the Hub answered or
    memory ran out. diffusers wraps the error
    (`Unable to load <name> using load method: ...`), so only the text is
    left to read."""
    lines = _exception_lines(message)
    gateway = [line for line in lines if _GATEWAY_TEXT.search(line)]
    if any(_NOT_UNREACHABLE_TEXT.search(line) for line in lines if line not in gateway):
        return None
    return next(
        (line for line in lines if _CONNECTION_TEXT.search(line) or line in gateway),
        None,
    )


def is_connection_message(message):
    """Whether diffusers' logged failure says the Hub could not be reached."""
    return connection_error_line(message) is not None


# How much of the cache-only retry's own error a message carries
_RETRY_DETAIL_CHARS = 400


def not_cached_message(repo, revision, retry_error=None):
    """The failure of a cache-only retry, with what the retry itself failed
    with: a file not on disk is the usual reason, never the only one."""
    message = (
        f"the Hub was unreachable and `{repo}` at `{revision or 'main'}` is not "
        "fully in the local cache"
    )
    detail = " ".join(str(retry_error or "").split())
    if len(detail) > _RETRY_DETAIL_CHARS:
        detail = detail[:_RETRY_DETAIL_CHARS] + "..."
    if detail:
        message += f" (the cache-only retry failed with: {detail})"
    return message


class NotCachedError(RuntimeError):
    """The Hub was unreachable and the files a load needs are not on disk."""


_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _hub_cache_dir(cache_dir=None):
    if cache_dir:
        return os.path.abspath(str(cache_dir))
    from huggingface_hub import constants

    return os.path.abspath(constants.HF_HUB_CACHE)


def _cached_file(model_name, filename, revision, cache_dir):
    """The path of `filename` in the hub cache's snapshot for `revision`,
    resolved offline by huggingface_hub (a branch or tag through `refs/`,
    the blob behind the symlink checked present), or None."""
    from huggingface_hub import try_to_load_from_cache

    try:
        path = try_to_load_from_cache(
            str(model_name),
            filename,
            cache_dir=_hub_cache_dir(cache_dir),
            revision=revision,
        )
    except Exception:
        return None
    return path if isinstance(path, str) else None


def _in_folder(subfolder, name):
    return f"{subfolder}/{name}" if subfolder else name


def resolve_commit(
    model_name, revision=None, cache_dir=None, subfolder=None, filename="config.json"
):
    """The commit `revision` names in the hub cache, read offline: the
    snapshot in which huggingface_hub finds `<subfolder>/<filename>` for
    it. None when the cache holds no such snapshot."""
    filename = _in_folder(subfolder, filename)
    path = _cached_file(model_name, filename, revision or "main", cache_dir)
    if path is None:
        return None
    commit = os.path.basename(os.path.normpath(path[: -len(filename)]))
    return commit if _COMMIT_PATTERN.match(commit) else None


def _cached_commit(repo, revision, subfolder, cache_dir, filename):
    try:
        return resolve_commit(repo, revision, cache_dir, subfolder, filename)
    except Exception:
        return None


def report_cached(
    component,
    repo,
    revision,
    subfolder=None,
    cache_dir=None,
    filename="config.json",
):
    """The job warning for a component the retry loaded from the cache.
    `filename` is the file its commit is read by: a single-file checkpoint's
    repo often has no config.json, so there it is the checkpoint."""
    commit = _cached_commit(repo, revision, subfolder, cache_dir, filename)
    emit_warning(
        f"The Hugging Face Hub was unreachable: {component} loaded from the local "
        f"cache, {repo} at {revision or 'main'} (cached commit "
        f"{commit or 'unknown'})",
        kind=WARNING_KIND,
        component=component,
        repo=str(repo),
        revision=revision or "main",
        commit=commit,
    )


def hub_file_url(url):
    """`(repo, filename)` the loader reads a `from_single_file` URL as, else
    None. The split is diffusers' own (`_extract_repo_id_and_weights_name`,
    imported here because it pulls the loaders in), never a second parser: it
    is what `from_single_file` runs on the string."""
    try:
        from diffusers.loaders.single_file_utils import (
            _extract_repo_id_and_weights_name,
        )

        repo, filename = _extract_repo_id_and_weights_name(url)
    except Exception:
        return None
    if isinstance(repo, str) and isinstance(filename, str) and filename:
        return repo, filename
    return None


def _load_or_cached(component_name, load, arguments, repo, revision, **cached):
    """`load(**arguments)`, retried once from the local cache when it failed
    because the Hub could not be reached. `repo` and `revision` are what the
    warning and the failure name; `cached` is where `report_cached` finds the
    commit the retry loaded."""
    try:
        return load(**arguments)
    except Exception as error:
        if arguments.get("local_files_only") or not is_connection_error(error):
            raise
        logger.warning(
            f"The Hub was unreachable loading {component_name} ({error}); "
            "retrying from the local cache"
        )
        try:
            component = load(**{**arguments, "local_files_only": True})
        except OSError as missing:
            # huggingface_hub's LocalEntryNotFoundError, diffusers' and
            # transformers' EnvironmentError: a file the load needs isn't
            # on disk. Anything else (an OOM, say) is its own failure
            logger.debug(f"Cache retry of {component_name} failed: {missing}")
            raise NotCachedError(not_cached_message(repo, revision, missing)) from error
        report_cached(component_name, repo, revision, **cached)
        return component


def from_pretrained_or_cached(component_name, component_type, model_name, arguments):
    """`component_type.from_pretrained(model_name, **arguments)`, with the
    cache-only retry."""
    return _load_or_cached(
        component_name,
        functools.partial(component_type.from_pretrained, model_name),
        arguments,
        model_name,
        arguments.get("revision"),
        subfolder=arguments.get("subfolder"),
        cache_dir=arguments.get("cache_dir"),
    )


def single_file_repo(checkpoint, arguments):
    """The Hub repo a `from_single_file` load reads: the checkpoint URL's, else
    (a file on this machine) the `config` repo beside it. None for neither."""
    hub_file = hub_file_url(checkpoint)
    return hub_file[0] if hub_file else arguments.get("config")


def from_single_file_or_cached(component_name, component_type, checkpoint, arguments):
    """`component_type.from_single_file(checkpoint, **arguments)`, with the
    cache-only retry. diffusers hands `local_files_only` to the checkpoint's
    download and to its `config` repo's, so the retry covers both."""
    hub_file = hub_file_url(checkpoint)
    if hub_file:
        revision = arguments.get("revision")
        cached = {"filename": hub_file[1], "cache_dir": arguments.get("cache_dir")}
    else:
        # Only the config is fetched, at its own revision, and diffusers reads
        # it from the default cache whatever `cache_dir` says
        revision = arguments.get("config_revision")
        cached = {"subfolder": arguments.get("subfolder")}
    return _load_or_cached(
        component_name,
        functools.partial(component_type.from_single_file, checkpoint),
        arguments,
        single_file_repo(checkpoint, arguments) or checkpoint,
        revision,
        **cached,
    )
