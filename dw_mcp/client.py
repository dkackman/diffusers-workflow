"""HTTP access to a running dw.serve, and the single place an API failure
becomes a message a non-developer can act on."""

import json
import math
import os
import tempfile
from urllib.parse import quote

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8765"

# Twin of dw/server/netinfo.py's LOOPBACK_HOSTS. Duplicated rather than imported:
# importing anything under dw/ runs dw/__init__.py and pulls in torch, which
# this pure HTTP client must not do (tests/test_mcp_server.py guards that).
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Hosts a URL cannot be handed to another machine with: each one names
# whichever machine reads it - loopback, plus the wildcard binds (a URL
# naming 127.* is caught by prefix where this set is read). A different
# question from LOOPBACK_HOSTS's "is unauthenticated safe", so a second set
UNSHAREABLE_HOSTS = LOOPBACK_HOSTS | {"0.0.0.0", "::"}


def base64_size(n):
    """How long `n` bytes are once base64-encoded - what an inline payload
    costs. dw.media.base64_size's formula; tests/test_mcp_twins.py pins it."""
    return 4 * math.ceil(n / 3)


def project(entry, fields):
    """`entry` cut to the named fields it has - how a compact listing keeps
    enough to choose an entry and nothing that only reading one needs."""
    return {key: entry.get(key) for key in fields if key in entry}


def libraries_by_origin(answer):
    """A listing with each of its `libraries` cut to `origin` and `writable`,
    what an agent chooses by. The HTTP listing also carries each `root`, a
    directory on the server, which `dw_mcp.confine` reads for itself."""
    if not isinstance(answer, dict) or not isinstance(answer.get("libraries"), list):
        return answer
    libraries = [
        project(library, ("origin", "writable"))
        for library in answer["libraries"]
        if isinstance(library, dict)
    ]
    return {**answer, "libraries": libraries}


NOTE_CLIP = 200


def clip_note(entry, limit=NOTE_CLIP):
    """`entry` with a `note` cut to its first line, and to `limit` characters
    of that line, plus an ellipsis and `note_truncated` set - so a listing of
    many notes stays small and says which ones to read in full (get_job,
    get_gallery_metadata)."""
    note = entry.get("note")
    if not isinstance(note, str):
        return entry
    first = note.split("\n", 1)[0].rstrip("\r")
    if len(first) > limit:
        return {**entry, "note": first[:limit] + "\u2026", "note_truncated": True}
    if first != note:
        return {**entry, "note": first, "note_truncated": True}
    return entry


def is_loopback_url(url):
    """True when `url` names this machine's loopback interface - the case
    where an unauthenticated dw.serve is only reachable by this user."""
    from urllib.parse import urlparse

    return (urlparse(url).hostname or "").lower() in LOOPBACK_HOSTS


def coerce_json_object(value, param_name):
    """A tool argument typed as an object can still arrive as a JSON-encoded
    string (a caller that serialized it before handing it over, or a client
    that couldn't parse a malformed document and passed the raw text
    through). Accept that case rather than letting it reach the server as a
    string, where the schema rejection names the wrong problem - not "this
    isn't an object" but a bare pydantic `type=dict_type, input_type=str`,
    which reads as if the field itself were misdeclared."""
    if value is None or isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise DwApiError(
            f"`{param_name}` must be a JSON object, not {type(value).__name__}."
        )
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as e:
        raise DwApiError(f"`{param_name}` is not valid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise DwApiError(
            f"`{param_name}` must be a JSON object, not {type(parsed).__name__}."
        )
    return parsed


def workflow_source(name=None, workflow_path=None, workflow=None, inline_workflow=None):
    """(stored name, inline definition) from the tools' two spellings of
    each - `name`/`workflow_path` and `workflow`/`inline_workflow` - either
    of which may be None. Giving both spellings of one is refused; whether
    exactly one of the two answers was given is the caller's to check,
    after any refusal of its own."""
    workflow = coerce_json_object(workflow, "workflow")
    inline_workflow = coerce_json_object(inline_workflow, "inline_workflow")
    if workflow is not None and inline_workflow is not None:
        raise DwApiError(
            "`workflow` and `inline_workflow` are the same thing - provide only one."
        )
    if name is not None and workflow_path is not None:
        raise DwApiError(
            "`name` and `workflow_path` are the same thing - provide only one."
        )
    stored = name if name is not None else workflow_path
    inline = workflow if workflow is not None else inline_workflow
    return stored, inline


def path_segment(name):
    """Percent-encode a name for interpolation into a request path,
    including its '/' characters.

    httpx normalizes dot-segments (`..`) out of a request URL client-side,
    before the request ever reaches the server - so an unquoted name like
    `../escape` is silently rewritten into a different, valid-looking path
    and the server's own path-traversal check never runs on it. Quoting
    keeps the literal bytes intact on the wire, so it is the server's own
    validation - not this client - that decides what a name is allowed to
    contain. A segment that is only dots ('.', '..') is not touched by
    `quote`, so its dots are encoded too: unencoded, httpx would drop it.
    """
    if name and name.strip(".") == "":
        return "%2E" * len(name)
    return quote(name, safe="")


def _declared_length(headers):
    """The body length a response declares, or None when it declares none
    (a chunked answer) or something that is not a number."""
    value = headers.get("content-length")
    try:
        return int(value) if value not in (None, "") else None
    except ValueError:
        return None


def api_path(*segments):
    """Build a request path from literal and caller-supplied segments,
    percent-encoding each one - including its '/' characters.

    httpx normalizes dot-segments (`..`) out of a request URL client-side,
    before the request ever reaches the server - so an unquoted segment like
    `../escape` is silently rewritten into a different, valid-looking path
    and the server's own path-traversal check never runs on it. Quoting
    keeps the literal bytes intact on the wire, so it is the server's own
    validation - not this client - that decides what a segment is allowed to
    contain.

    This is the only sanctioned way to interpolate a value into a request
    path: a handler that builds one with an f-string instead re-opens the
    hole this closes, one call site at a time.
    """
    return "/" + "/".join(path_segment(str(segment)) for segment in segments)


class DwApiError(Exception):
    """A request to dw.serve failed. The message is meant to be read by the
    person driving the MCP client, not by a developer with a stack trace.

    `status_code` is the HTTP status that produced it when it came from a
    response (`None` for a connection failure or timeout, raised before any
    status exists) - a caller that reacts differently to a 404 than to a 409
    needs that without parsing the message text."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class DwTimeoutError(DwApiError):
    """The server was reached (or at least not refused) but did not answer
    within the client's timeout - distinct from no server at all, since a
    request that timed out may still have been acted on."""


def resolve_token(explicit=None):
    """The bearer token dw.serve was started with, if any: the explicit
    value, else DW_API_TOKEN - the same variable dw.serve itself reads, so
    one export configures both ends. Empty means unauthenticated."""
    return explicit or os.environ.get("DW_API_TOKEN") or ""


# The workspace name every request is scoped to when the session has chosen
# one. Not DW_WORKSPACE: that names a *directory* to the engine, where this
# names one of a server's workspaces - two different things that would be a
# confusing single variable
WORKSPACE_ENV_VAR = "DW_MCP_WORKSPACE"

DEFAULT_WORKSPACE = "default"


def resolve_workspace(explicit=None):
    """Which of the server's workspaces this session works in: the explicit
    value, else DW_MCP_WORKSPACE, else the server's default."""
    return explicit or os.environ.get(WORKSPACE_ENV_VAR) or DEFAULT_WORKSPACE


def resolve_base_url(explicit=None):
    """Where dw.serve is: the explicit value, else DW_MCP_URL, else the
    default port."""
    url = explicit or os.environ.get("DW_MCP_URL") or DEFAULT_BASE_URL
    return url.rstrip("/")


def _cost_gate_sentence(plan, acknowledge):
    """What a 409 from the cost gate adds to its message: what the run
    costs now, so a client that only sees the message can re-quote from it,
    and the acknowledgement to resend, ready-made by the server. An older
    server sends none, and then that sentence is left out rather than
    rebuilt here. json.dumps, not a repr: `minutes` is None for most inline
    workflows, and a client pastes the object back (#107)."""
    estimate = plan.get("estimate") or {}
    reason = estimate.get("unpriced_reason")
    if estimate.get("minutes") is None and reason:
        # The plan says why it has no figure (#948): quote it, not a bare null
        sentence = f" It is now unpriced: {reason}"
    elif estimate.get("minutes") is None:
        sentence = f" It now has no measured estimate (basis {estimate.get('basis')})"
    else:
        sentence = (
            f" It now estimates {estimate.get('minutes')} minutes "
            f"(basis {estimate.get('basis')})"
        )
    downloads = [
        (
            f"{entry['repo']}/{entry['filename']}"
            if entry.get("repo") and entry.get("filename")
            else entry.get("repo") or entry.get("url")
        )
        for entry in plan.get("downloads_required") or []
    ]
    if downloads:
        sentence += f", and would download {', '.join(downloads)} first"
    if isinstance(acknowledge, dict):
        sentence += ". Re-acknowledge with " + json.dumps(acknowledge) + "."
    return sentence


class DwClient:
    """One method per kind of REST call. Knows nothing about MCP - the tool
    handlers are plain functions over this."""

    def __init__(
        self,
        base_url=None,
        timeout=30.0,
        transport=None,
        token=None,
        workspace=None,
    ):
        self.base_url = resolve_base_url(base_url)
        # True only for the client dw.serve --mcp builds for its own mounted
        # tool surface (dw/server/mcp_mount.py). It is what distinguishes
        # "local disk" meaning the caller's own machine (stdio dw-mcp) from
        # it meaning the GPU box a remote agent is talking to - which decides
        # whether download_output may write outside the workspace (#113)
        self.mounted = False
        # Mutable: use_workspace switches it for the rest of the session,
        # which is what makes a switch one visible call rather than a
        # parameter on every tool
        self.workspace = resolve_workspace(workspace)
        self.timeout = timeout
        token = resolve_token(token)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers=headers,
        )

    def close(self):
        self._http.close()

    # ------------------------------------------------------------- requests

    def get_json(self, path, params=None, workspace=None, headers=None):
        """`headers` are extra for this one call (the notes channel marks its
        list poll that way); the session's own always go."""
        extra = {"headers": headers} if headers else {}
        return self._json(
            self._request("GET", path, params=params, workspace=workspace, **extra),
            path,
        )

    def post_json(self, path, payload=None, params=None, workspace=None):
        """`params` is for a route whose options are query parameters rather
        than a body - the export route, which takes `overwrite` beside the
        workspace selector `_scoped` adds."""
        return self._json(
            self._request(
                "POST", path, json=payload or {}, params=params, workspace=workspace
            ),
            path,
        )

    def put_json(self, path, payload, workspace=None):
        return self._json(
            self._request("PUT", path, json=payload, workspace=workspace), path
        )

    def patch_json(self, path, payload, workspace=None):
        return self._json(
            self._request("PATCH", path, json=payload, workspace=workspace), path
        )

    def delete_json(self, path, params=None, workspace=None):
        return self._json(
            self._request("DELETE", path, params=params, workspace=workspace), path
        )

    def post_bytes(self, path, data, params=None, workspace=None):
        """Send a file's bytes as the request body - the shape
        POST /api/uploads takes, so a single file needs no multipart
        parser at either end."""
        return self._json(
            self._request(
                "POST", path, content=data, params=params, workspace=workspace
            ),
            path,
        )

    def get_media_if(
        self, path, accept_content_type, workspace=None, params=None, max_bytes=None
    ):
        """A body plus its content type, downloaded only when
        `accept_content_type(content_type)` is true, and the response
        headers come back with it - a media route says what it cut in
        them.

        Headers arrive before the body over HTTP, so a rejection closes the
        connection having read nothing past them - useful for `/outputs`,
        where a rejected file (a video, say) can be arbitrarily large.
        `max_bytes` rejects the same way on size: when the server declares
        a `content-length` whose base64 form would exceed it, the body is
        not read - a refusal that costs the whole download first is no
        saving. Returns `(None, content_type, headers)` on rejection,
        `(body, content_type, headers)` on acceptance; the caller tells the
        two rejections apart by the headers. An error status is still
        raised either way, since the body has to be read to report it.
        """
        kwargs = {"params": params} if params else {}
        response = self._stream_request("GET", path, workspace=workspace, **kwargs)
        try:
            content_type = response.headers.get("content-type", "")
            if response.status_code < 400 and not accept_content_type(content_type):
                return None, content_type, response.headers
            if response.status_code < 400 and max_bytes is not None:
                declared = _declared_length(response.headers)
                if declared is not None and base64_size(declared) > max_bytes:
                    return None, content_type, response.headers
            self._call_httpx(response.read, path)
            self._raise_for_status(response, path)
            return response.content, content_type, response.headers
        finally:
            response.close()

    def get_bytes_if(self, path, accept_content_type, workspace=None):
        """`get_media_if` without the headers, for the callers that only
        want the body."""
        body, content_type, _headers = self.get_media_if(
            path, accept_content_type, workspace=workspace
        )
        return body, content_type

    def stream_to_file(self, path, destination, workspace=None):
        """Stream `path`'s body straight to `destination` on disk, in
        chunks, rather than buffering it whole - for a body too large to
        hold in memory (the videos the inline tools cannot return). Returns
        `(content_type, bytes_written)`.

        Written atomically: chunks land in a temp file next to
        `destination` first, moved into place with `os.replace` only after
        the whole body has arrived. A connection drop or server error
        mid-stream removes the temp file and re-raises rather than leaving
        a torn partial file at `destination` - which would otherwise
        "exist" for a later `overwrite=False` caller and mask the failure.
        """
        response = self._stream_request("GET", path, workspace=workspace)
        try:
            if response.status_code >= 400:
                self._call_httpx(response.read, path)
                self._raise_for_status(response, path)
            content_type = response.headers.get("content-type", "")
            parent = os.path.dirname(destination) or "."
            fd, temp_path = tempfile.mkstemp(dir=parent)

            def write_chunks():
                written = 0
                with os.fdopen(fd, "wb") as file:
                    for chunk in response.iter_bytes():
                        file.write(chunk)
                        written += len(chunk)
                return written

            try:
                written = self._call_httpx(write_chunks, path)
                os.replace(temp_path, destination)
            except BaseException:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
                raise
            return content_type, written
        finally:
            response.close()

    # ------------------------------------------------------------ internals

    def _request(self, method, path, workspace=None, **kwargs):
        return self._call_httpx(
            lambda: self._http.request(method, path, **self._scoped(kwargs, workspace)),
            path,
        )

    def _scoped(self, kwargs, workspace=None):
        """Add the workspace a request is for to its query string.

        One place rather than a parameter on every handler: routes that are
        not workspace-scoped (prompts, models, system) ignore an unknown
        query parameter, and the server treats a missing selector as its
        default - so the default workspace sends nothing and every request
        looks exactly as it did before workspaces existed.

        `workspace` is the per-call pin - "for this one call, without
        switching the session" - and wins over the session's own. Naming the
        default explicitly is the way to reach it from a session that is
        somewhere else, so it sends no selector rather than the session's
        (#99).
        """
        name = workspace or self.workspace
        if name == DEFAULT_WORKSPACE:
            return kwargs
        params = dict(kwargs.get("params") or {})
        params.setdefault("workspace", name)
        return {**kwargs, "params": params}

    def _stream_request(self, method, path, workspace=None, **kwargs):
        scoped = self._scoped(kwargs, workspace)
        return self._call_httpx(
            lambda: self._http.send(
                self._http.build_request(method, path, **scoped), stream=True
            ),
            path,
        )

    def _call_httpx(self, send, path):
        try:
            return send()
        # ConnectTimeout is a subclass of TimeoutException, so it must be
        # caught here, before TimeoutException below.
        except (httpx.ConnectTimeout, httpx.ConnectError):
            raise DwApiError(
                f"Cannot reach diffusers-workflow at {self.base_url}. "
                "Start the server with `dw-serve` (or `python -m dw.serve`) "
                "and try again."
            )
        except httpx.TimeoutException:
            raise DwTimeoutError(
                f"Request to {path} timed out after {self.timeout}s. The "
                "server may be busy loading a model."
            )
        except httpx.HTTPError as e:
            raise DwApiError(f"Request to {path} failed: {e}")

    def _json(self, response, path):
        self._raise_for_status(response, path)
        try:
            return response.json()
        except ValueError:
            raise DwApiError(f"{path} returned a non-JSON body: {response.text[:200]}")

    def _raise_for_status(self, response, path):
        if response.status_code < 400:
            return
        # 5xx is always a server-side failure, even when the body happens to
        # carry a `detail` (dw/server/deps.py raises 500s with one) - the
        # status has to survive so it reads as distinct from a validation
        # message.
        if response.status_code < 500:
            detail = None
            try:
                body = response.json()
                if isinstance(body, dict):
                    detail = body.get("detail")
            except ValueError:
                detail = None
            if detail:
                # The API writes these for humans already - 400s carry
                # validation messages, 404s and 409s carry the reason
                formatted_detail = self._format_detail(detail)
                raise DwApiError(formatted_detail, status_code=response.status_code)
        raise DwApiError(
            f"{path} failed with HTTP {response.status_code}: "
            f"{response.text[:200] or 'no body'}",
            status_code=response.status_code,
        )

    def _format_detail(self, detail):
        """Format a detail from an API error response into a human-readable
        message. FastAPI validation errors (422) have detail as a list of dicts
        with 'loc' and 'msg' keys; a route that has to say what it would do
        sends a dict ('message' plus 'contents' or 'entries'), which str()
        would hand back as a Python repr; string details are returned
        verbatim."""
        if isinstance(detail, dict) and "message" in detail:
            formatted = str(detail["message"])
            if detail.get("code") == "no_workspace":
                formatted += (
                    " - list_workspaces shows what exists; use_workspace switches."
                )
            contents = detail.get("contents")
            if isinstance(contents, dict):
                held = [
                    f"{folder}: {value.get('files', 0)} file(s), "
                    f"{value.get('bytes', 0)} bytes"
                    for folder, value in contents.items()
                    if isinstance(value, dict) and value.get("files")
                ]
                formatted += f" Holds {'; '.join(held) if held else 'nothing'}."
            entries = detail.get("entries")
            if isinstance(entries, list) and entries:
                formatted += f" Also holds: {', '.join(str(e) for e in entries)}."
            plan = detail.get("plan")
            if isinstance(plan, dict):
                formatted += _cost_gate_sentence(plan, detail.get("acknowledge"))
            return formatted
        if isinstance(detail, list):
            messages = []
            for entry in detail:
                if isinstance(entry, dict):
                    msg = entry.get("msg")
                    loc = entry.get("loc")
                    if msg is None:
                        messages.append(str(entry))
                    elif loc and isinstance(loc, list):
                        field_name = loc[-1]
                        messages.append(f"{field_name}: {msg}")
                    else:
                        messages.append(msg)
                else:
                    messages.append(str(entry))
            return ". ".join(messages) if messages else str(detail)
        formatted = str(detail)
        # When a workspace was deleted elsewhere, give the agent a path
        # to recovery: list available workspaces and switch to one
        if isinstance(detail, str) and detail.startswith("No such workspace"):
            formatted += " - list_workspaces shows what exists; use_workspace switches."
        return formatted
