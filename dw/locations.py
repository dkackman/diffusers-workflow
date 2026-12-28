"""The one policy for a location a workflow's arguments supply.

A workflow JSON is untrusted input under the default posture (see
docs/SECURITY.md's Trust model section). Its media arguments name *where* to
read from, and until this module existed each loader answered that question
for itself: `fetch_image` accepted any absolute path the JSON wrote,
`gather_images` handed its `glob` straight to the filesystem, and any
`http(s)` URL was fetched whatever host it named. That is arbitrary file read
and SSRF from a document the server treats as data (#114, #115, #116, #112).

Two rules, applied wherever a caller-supplied location is resolved:

- A path must land inside one of the roots this installation already works
  in - the workflow's own directory, the asset libraries on the search path,
  the output root. `..` never appears in a legitimate one and `validate_path`
  already refuses it, so in practice this closes the *absolute* path that
  pointed somewhere else entirely. The remedy is an `asset:` reference, which
  is what the roots exist for.
- An `http(s)` URL must not name a host inside the deployment - loopback,
  link-local (the cloud metadata address), a private range, or anything else
  that is not globally routable (100.64.0.0/10, Tailscale's range). The check
  runs on the resolved address, not on the literal string, so a hostname that
  answers 127.0.0.1 is caught too. `dw/outbound.py` runs the request and
  applies this check on every hop it makes.

Both yield to `--trust-workflows`, exactly as the import and remote-code
gates do: an operator who has vouched for a workflow's source may point it at
a scratch directory or an internal endpoint. Neither yields to anything else -
there is no per-argument opt-out, because the argument is the untrusted part.

Enforcement is in two places on purpose. `location_errors` runs at validation
time, so `validate_workflow` refuses the workflow before a model load is
spent on it; the loaders call the same functions at run time, because a
location that arrives through a variable or a previous result was never in
the document to check.
"""

import ipaddress
import json
import logging
import os
import socket
from urllib.parse import urlparse, urlsplit

from . import references
from .security import (
    ALLOWED_JSON_EXTENSIONS,
    FONT_RULE,
    InvalidInputError,
    PathTraversalError,
    validate_file_extension,
    validate_json_size,
    validate_path,
    validate_url,
    validate_weight_name,
)
from .tasks.registry import RegistryTable
from .trust import workflows_are_trusted

logger = logging.getLogger("dw")

# Media argument names follow the same conventions realize_args dispatches on
# (dw/arguments.py): a key named like its media, or an explicit
# {"media_type", "location"} reference, or an object's "from_file"
MEDIA_KEY_SUFFIXES = ("_image", "_video", "_audio")
MEDIA_KEY_NAMES = ("image", "video", "audio", "location", "from_file")

# Pipeline arguments that read a file but are not named like their media, so
# the key match above would miss them: MiniMax-H3's `latent_anchor` (#1166,
# `h3_rules.LATENT_ANCHOR_INPUT`, pinned equal by tests/test_h3_anchor.py)
# takes a video the way a guide's `video` does, and is refused here the same
# way rather than only by the loader at run time (SE-F061); and a chain's
# `keystone_images` (`chain_rules.CHAIN_KEYSTONE_IMAGES`), one image per
# segment, which the chain loads itself (#1308 Amendment 1)
PIPELINE_MEDIA_ARGUMENTS = ("latent_anchor", "keystone_images")

# Task arguments that name a file to read but not by the conventions above -
# a generic name the key match would miss, so each command declares them on
# its registration (`register_command(media_arguments=...)`,
# dw/tasks/registry.py) and this is a view of them. Each gets the same
# validate-time refusal as a media key, rather than only the loader's one at
# run time (#630) - join_windows' `source`, the finishing commands' `media`
# and apply_lut's `lut` (#635, SE-F044), the face-track and fit commands'
# `clip`, `repaired`, `track` and `fit` (#773, SE-F045), and the joining
# commands' `videos` list (SE-F045, GHSA-75fh-g499-53cf)
TASK_MEDIA_ARGUMENTS = RegistryTable("media_arguments")

# Of those, the task arguments that load one still picture whatever their name
# (`register_command(still_arguments=...)`): a video file named for one is
# refused at validate (dw/video_extensions.py, #1893)
TASK_STILL_ARGUMENTS = RegistryTable("still_arguments")
# {argument: {kind: command}}: the media kind a task argument refuses at
# validation, and the command that takes it (dw/media_alternatives.py, #2052)
TASK_MEDIA_ALTERNATIVES = RegistryTable("media_alternatives")
# {command: "image" | "video"}: the media kind a command hands on to a
# `previous_result:` of a step that declares no `result.content_type`
# (`register_command(result_kind=...)`, or a `video/...`
# `result_content_type`), read by dw/media_alternatives.py (#2052)
TASK_RESULT_KINDS = RegistryTable("result_kind")

# Task arguments that name a file inside the command's model repo by a name
# other than `weight_name` - the spandrel and RIFE commands' `filename`
# (`register_command(weight_file_arguments=...)`). hf_hub_download joins it
# onto the cache directory, so it gets validate_weight_name's refusal of an
# absolute or climbing name, the same as a weight_name (GHSA-ch56-2p9f-95cg)
TASK_WEIGHT_FILE_ARGUMENTS = RegistryTable("weight_file_arguments")

# Of those, the arguments read from a local file only: no loader fetches
# them, so an http(s) URL is refused rather than passed on as a location
LOCAL_ONLY_TASK_ARGUMENTS = {
    "apply_lut": ("lut",),
    "paste_face_track": ("track",),
    "restore_to_source": ("fit",),
    "text_card": ("font",),
    "text_overlay": ("font",),
}

# The tasks whose arguments name a filesystem pattern rather than one file
GLOB_ARGUMENT = "glob"


def is_http_url(value):
    """Whether a value is a string the loaders would fetch over HTTP."""
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _refuse_other_url(location, what):
    """Refuse a location written as a URL whose scheme is not http(s).

    No loader opens a `file://` (or any other scheme) URL, but as a relative
    path it joined onto the workflow directory, landed inside a root and so
    passed containment - a refusal at run time only because no such directory
    existed, and none at validation (#618). The rule `validate_model_name`
    applies to a model_name (#117), applied to every media location.

    "://" is what makes a location a URL; whether its scheme is allowed is
    `validate_url`'s decision, so the two never disagree (`HTTPS://` is a
    URL it accepts, not a refusal here).
    """
    text = str(location)
    if "://" not in text:
        return
    try:
        validate_url(text)
    except InvalidInputError as e:
        scheme = urlparse(text).scheme or text.split("://", 1)[0]
        raise InvalidInputError(
            f"Refusing to read {what} at '{location}': it is a '{scheme}' URL, "
            f"and only http(s) URLs are fetched ({e}). Name a local file by "
            f"its path or with an 'asset:' reference."
        ) from e


def media_roots(base_dir=None):
    """Every directory a workflow's own locations may point inside, resolved.

    The workflow's directory, each asset library on the search path, and the
    output root - the three places this installation keeps the media a
    workflow works with. A root that cannot be resolved (no workspace, no
    active run) is dropped rather than failing the check open.

    Args:
        base_dir: The workflow file's directory, when one anchors the search
    """
    candidates = []
    if base_dir:
        candidates.append(base_dir)

    from .assets import asset_library

    try:
        candidates.extend(
            root.root for root in asset_library(base_dir=base_dir).roots()
        )
    except Exception:
        logger.debug("Could not resolve the asset search path", exc_info=True)

    from .runs import output_root

    try:
        candidates.append(output_root())
    except Exception:
        logger.debug("Could not resolve the output root", exc_info=True)

    roots = []
    for candidate in candidates:
        if not candidate:
            continue
        try:
            resolved = os.path.normpath(
                os.path.realpath(os.path.abspath(os.path.expanduser(str(candidate))))
            )
        except (OSError, ValueError):
            continue
        if resolved not in roots:
            roots.append(resolved)
    return roots


def _within(path, root):
    return path == root or path.startswith(root + os.sep)


def validate_media_path(
    location, base_dir=None, what="a media argument", require_exists=True
):
    """The validated absolute path a media location names, confined.

    Args:
        location: The path the workflow supplied, relative or absolute
        base_dir: Directory a relative path is resolved against - the
            workflow file's directory
        what: Short phrase naming the argument, for the error message
        require_exists: Whether a contained path that does not exist is an
            error. False for the validation-time pass, which is about policy
            rather than about what happens to be on disk right now

    Returns:
        The absolute, resolved, contained path

    Raises:
        PathTraversalError: If the path resolves outside every root
        InvalidInputError, PathTraversalError: Whatever validate_path raises
    """
    _refuse_other_url(location, what)
    # base_dir is the first root, so a relative path keeps resolving against
    # the workflow file exactly as it did before this check existed.
    # allow_create here, with the existence check moved below the containment
    # one: refusing an out-of-root path only once it turned out to exist made
    # the refusal itself a file-existence oracle for the whole filesystem
    # (#114)
    resolved = validate_path(
        location if os.path.isabs(str(location)) else _joined(location, base_dir),
        allow_create=True,
    )
    if not workflows_are_trusted():
        roots = media_roots(base_dir)
        if not any(_within(resolved, root) for root in roots):
            own = _own_output_hint(location)
            raise PathTraversalError(
                f"Refusing to read {what} at '{location}': it resolves "
                f"outside every directory this workflow may read "
                f"(its own directory, the asset libraries and the output "
                f"root). This includes "
                f"another workspace's own directories - each workspace is "
                f"isolated by design, not just a generic path-traversal "
                f"refusal, so a bare path into one is refused the same way "
                f"a path outside the installation entirely would be. Put "
                f"the file in the asset library and name it with an "
                f"'asset:' reference, use keep_output(shared=True) to copy "
                f"a generated file into the library every workspace shares "
                f"if it needs to cross that boundary on purpose, or pass "
                f"--trust-workflows if you trust this workflow's source." + own
            )

    if require_exists and not os.path.exists(resolved):
        # Named as written: the resolved path is the server's own layout
        raise InvalidInputError(f"Path does not exist: '{location}'")
    return resolved


def _own_output_hint(location):
    """A sentence naming `output:<location>` when the bare relative name is a
    file in this workspace's own outputs, else an empty string."""
    text = str(location)
    if os.path.isabs(text) or ".." in text.replace("\\", "/").split("/"):
        return ""
    try:
        from .runs import resolve_output_reference

        ref = references.make_ref(references.OUTPUT, text)
        resolve_output_reference(ref)
        return (
            f" This file is one of this workspace's own outputs, so "
            f"you most likely want '{ref}' - no copy into the "
            f"asset library is needed."
        )
    except (InvalidInputError, PathTraversalError, ValueError):
        pass
    except Exception:
        logger.debug("Could not check the output root for a hint", exc_info=True)
    return ""


def _joined(location, base_dir):
    return os.path.join(base_dir, str(location)) if base_dir else str(location)


def load_json_record(path, workspace=None, what="a record argument"):
    """The parsed JSON a step saved at `path` - the one way a task reads a
    record back. Confinement, extension and size are checked before the file
    is opened.

    Args:
        path: The location the workflow supplied
        workspace: Directory a relative path is resolved against
        what: Short phrase naming the argument, for the error message
    """
    resolved = validate_media_path(path, workspace, what)
    validate_file_extension(resolved, ALLOWED_JSON_EXTENSIONS)
    validate_json_size(resolved)
    with open(resolved, encoding="utf-8") as handle:
        return json.load(handle)


def validate_media_glob(pattern, base_dir=None, what="a glob argument"):
    """The validated glob pattern, confined to one of the media roots.

    A glob is a location with wildcards in it, and it is checked the same
    way - but on the pattern's fixed leading directory, since the pattern
    itself does not exist as a path. Each *match* is checked individually
    too by the loader that opens it, which is what catches a wildcard
    escaping through a symlink.

    Returns:
        The pattern, absolute, for glob to expand
    """
    absolute = pattern if os.path.isabs(str(pattern)) else _joined(pattern, base_dir)
    if workflows_are_trusted():
        return absolute

    # The part of the pattern before the first wildcard: the directory the
    # expansion starts from, which is the thing containment is about
    fixed = str(absolute)
    for wildcard in ("*", "?", "["):
        cut = fixed.find(wildcard)
        if cut >= 0:
            fixed = fixed[:cut]
    fixed = os.path.dirname(fixed) if not fixed.endswith(os.sep) else fixed
    if ".." in fixed.replace("\\", "/").split("/"):
        raise PathTraversalError(
            f"Refusing {what} '{pattern}': it contains a '..' path segment."
        )
    try:
        resolved = os.path.normpath(os.path.realpath(os.path.abspath(fixed or ".")))
    except (OSError, ValueError) as e:
        raise InvalidInputError(f"Invalid glob pattern {pattern!r}: {e}")

    roots = media_roots(base_dir)
    if not any(_within(resolved, root) for root in roots):
        raise PathTraversalError(
            f"Refusing {what} '{pattern}': it expands outside every "
            f"directory this workflow may read (its own directory, the asset "
            f"libraries and the output root). Glob inside the "
            f"asset library, or pass --trust-workflows if you trust this "
            f"workflow's source."
        )
    return absolute


def contained_matches(paths, base_dir=None, what="a glob argument"):
    """The matches of an allowed glob that are themselves inside a root.

    A pattern can be contained and still match outside its own tree through
    a symlink, so every match is re-checked on its real path. A match that
    escapes is dropped with a warning rather than failing the run: the
    pattern was legitimate, one entry under it was not.
    """
    if workflows_are_trusted():
        return list(paths)

    roots = media_roots(base_dir)
    kept = []
    for path in paths:
        try:
            resolved = os.path.normpath(os.path.realpath(os.path.abspath(path)))
        except (OSError, ValueError):
            continue
        if any(_within(resolved, root) for root in roots):
            kept.append(path)
        else:
            logger.warning(
                f"Skipping {what} match '{path}': it resolves to {resolved}, "
                f"outside every directory this workflow may read"
            )
    return kept


# Hosts a workflow may not send the server to: its own loopback, the
# link-local range cloud metadata services answer on, and the private ranges
# that make up whatever network the box sits in. This is the SSRF boundary -
# an internal address is exactly the thing a caller cannot otherwise reach,
# which is why naming one is the attack rather than a mistake. `is_global`
# closes what the named ranges leave open: 100.64.0.0/10 is neither private
# nor reserved to `ipaddress`, and it is both Tailscale's tailnet and the
# range Alibaba's metadata service answers on (#407)
def _is_internal(address):
    return (
        not address.is_global
        or address.is_loopback
        or address.is_link_local
        or address.is_private
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )


def _resolved_addresses(host):
    """Every IP a hostname answers on, as ip_address objects.

    A literal is returned as itself without a lookup. A name that does not
    resolve yields nothing, and the policy decides what that means.
    """
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, OSError):
        logger.debug(f"Could not resolve {host!r} for the host policy")
        return []
    addresses = []
    for info in infos:
        try:
            addresses.append(ipaddress.ip_address(info[4][0]))
        except ValueError:
            continue
    return addresses


def _dial_host(url):
    """The host urllib3 will connect to for `url`, as it will spell it.

    urllib.parse leaves `127%2e0%2e0%2e1` encoded, so no lookup answers it
    and the policy once passed it; urllib3 percent-decodes and IDNA-encodes
    the same host and dials 127.0.0.1. The policy reads the dialing parser's
    answer, so the name it checks is the name that is dialed.
    """
    from urllib3.exceptions import LocationParseError
    from urllib3.util import parse_url

    try:
        host = parse_url(str(url)).host or ""
    except LocationParseError as e:
        raise InvalidInputError(f"Invalid URL '{url}': {e}") from e
    return host.strip("[]")


def validate_media_url(url, what="a media argument", *, addresses=None):
    """The validated URL, refused if it names a host inside the deployment.

    Args:
        url: The http(s) URL the workflow supplied
        what: Short phrase naming the argument, for the error message
        addresses: A list the checked addresses are appended to, so a fetch
            dials one of them instead of resolving the name a second time
            (which may answer differently). Left empty under
            --trust-workflows, where nothing is checked

    Returns:
        The URL, unchanged

    Raises:
        InvalidInputError: If the scheme is not http(s), the host is
            percent-encoded or does not resolve, or it is internal to the
            deployment
    """
    validated = validate_url(url)
    if workflows_are_trusted():
        return validated

    host = _dial_host(validated)
    resolved = _resolved_addresses(host)
    internal = [address for address in resolved if _is_internal(address)]
    if internal:
        raise InvalidInputError(
            f"Refusing to fetch {what} from '{url}': {host} resolves to "
            f"{internal[0]}, an address inside this deployment (loopback, "
            f"link-local, private or otherwise not global). A workflow may not use the server to "
            f"reach its own network. Pass --trust-workflows if you trust "
            f"this workflow's source."
        )
    # After the internal check, so an IPv6 zone id (`fe80::1%25eth0`) is
    # refused for the address it names; any other '%' is a spelling the
    # policy and the client may not read alike, and no real host needs it
    if "%" in (urlsplit(validated).hostname or "") or "%" in host:
        raise InvalidInputError(
            f"Refusing to fetch {what} from '{url}': its host is "
            f"percent-encoded, which the HTTP client decodes into a different "
            f"host than the one written. Write the host plainly, or pass "
            f"--trust-workflows if you trust this workflow's source."
        )
    if not resolved:
        # Nothing to check is not the same as nothing wrong: a resolver that
        # fails here (SERVFAIL, a timeout an attacker's DNS can arrange) can
        # answer an internal address to the client a moment later
        raise InvalidInputError(
            f"Refusing to fetch {what} from '{url}': {host} did not resolve, "
            f"so there is no address to check it against. Check the host "
            f"name, or pass --trust-workflows if you trust this workflow's "
            f"source."
        )
    if addresses is not None:
        addresses.extend(resolved)
    return validated


# Hosts this machine's HuggingFace token belongs to. The token is the
# credential the box holds for the Hub; a workflow chooses
# `remote_text_encoder.url`, so attaching the token to whatever it named
# would let an untrusted document exfiltrate it with one POST (#112). An
# endpoint outside these is still reachable - it just does not get the
# credential, and an endpoint that needs one is by definition a HuggingFace
# endpoint
HF_TOKEN_HOST_SUFFIXES = (
    "huggingface.co",
    "huggingface.cloud",
    "hf.space",
)


def token_host_allowed(host):
    """Whether the HuggingFace token may be attached to a request to `host`."""
    host = (host or "").lower()
    return any(
        host == suffix or host.endswith("." + suffix)
        for suffix in HF_TOKEN_HOST_SUFFIXES
    )


def validate_remote_encoder_url(
    url, what="the remote text encoder url", *, addresses=None
):
    """The validated remote text-encoder URL, or a refusal saying why.

    https only, and no address inside this deployment: the workflow file is
    untrusted input, and this field sends a request - with a credential - to
    an address it chooses. `--trust-workflows` lifts both, for an operator
    running their own endpoint on the box or over plain http on a LAN.
    Takes the same arguments as validate_media_url, so either one is a
    `validate` for `_safe_request`.

    Raises:
        InvalidInputError: On a non-https scheme or an internal host
    """
    if not workflows_are_trusted():
        scheme = urlparse(str(url)).scheme
        if scheme != "https":
            raise InvalidInputError(
                f"Refusing the remote text encoder at '{url}': its scheme is "
                f"'{scheme or 'none'}', and an untrusted workflow may only "
                f"reach an https endpoint - the request carries this "
                f"machine's HuggingFace token. Pass --trust-workflows if you "
                f"trust this workflow's source."
            )
    return validate_media_url(url, what, addresses=addresses)


def validate_model_name(name, base_dir=None):
    """A model identifier: a Hub repo id, or a path inside the media roots.

    `download_model` has always refused a path-shaped `repo_id`; the same
    name reached `from_pretrained_arguments.model_name` unchecked, so a
    workflow could name an absolute path and let diffusers decide (#117).
    A local model directory stays supported - inside a root, like any other
    location.

    Raises:
        PathTraversalError, InvalidInputError: If it is neither
    """
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(str(name))
        return str(name)
    except HFValidationError as e:
        # A URL is neither a repo id nor a path, but joined onto the workflow
        # directory it resolves inside a root and so passed the containment
        # check below - the one shape of the four `download_model` refuses
        # that got through here (#117). `from_pretrained` would refuse it
        # downstream; the point of this check is not to rely on that
        if "://" in str(name):
            raise InvalidInputError(
                f"Refusing a model_name of '{name}': it is a URL, not a Hub "
                f"repo id or a local model directory ({e})."
            )
        # Not a URL either, so it is checked as a path next. Every refusal
        # below is nested onto this same HF message (#529) - a caller who
        # only reads the leaf ("Repo id must be in the form...") sees the one
        # rule `download_model` states for a repo id, whichever shape of it
        # tripped; the outer sentence still says *why this particular value*
        # was refused (a '..' segment, or a directory outside every root).
        try:
            return validate_media_path(
                str(name), base_dir, "a model_name", require_exists=False
            )
        except PathTraversalError as path_error:
            raise PathTraversalError(f"{path_error} ({e}).")
        except InvalidInputError as path_error:
            raise InvalidInputError(f"{path_error} ({e}).")


# The key a Hub file inside a model repo is named by - a lora's, an IP
# adapter's, a task's weights. It names a file *within* a repo, so it is a
# relative path and nothing else
WEIGHT_NAME_KEY = "weight_name"

# Tasks that read their weights with safetensors and nothing else, from a file
# named bare (no subfolder: the task knows its default repo's layout). A
# pickle format is refused by name rather than left to fail in the loader:
# the refusal is the documented contract, not an accident of which loader runs
SAFETENSORS_ONLY_COMMANDS = ("upscale_h3_latents", "remove_object")
SAFETENSORS_SUFFIX = ".safetensors"


# ------------------------------------------------------------- validation


def is_media_argument(key, command=None):
    """Whether an argument names media: named like its media (MEDIA_KEY_NAMES,
    a MEDIA_KEY_SUFFIXES ending, PIPELINE_MEDIA_ARGUMENTS), or declared by
    `command`'s `media_arguments` (TASK_MEDIA_ARGUMENTS). The one rule the
    location check and the declared-rate probe (dw/plan_pricing.py) share."""
    return isinstance(key, str) and (
        key in MEDIA_KEY_NAMES
        or key in PIPELINE_MEDIA_ARGUMENTS
        or key.endswith(MEDIA_KEY_SUFFIXES)
        or (command is not None and key in TASK_MEDIA_ARGUMENTS.get(command, ()))
    )


def _deferred(value):
    """Whether a location is resolved later rather than being one now."""
    return references.is_ref(references.DEFERRED, value)


def _check(value, base_dir, what):
    """The policy message for one literal location, or None if it is fine."""
    if not isinstance(value, str) or not value or _deferred(value):
        return None
    try:
        if is_http_url(value):
            validate_media_url(value, what)
        elif "://" in value:
            _refuse_other_url(value, what)
            validate_media_url(value, what)
        elif os.path.isabs(value):
            validate_media_path(value, base_dir, what, require_exists=False)
        elif ".." not in value.replace("\\", "/").split("/"):
            # A bare relative name resolves against the workflow directory and
            # is refused at run time when that lands outside every root (a
            # manifest file name from get_job is the usual case)
            resolved = validate_media_path(value, base_dir, what, require_exists=False)
            if not os.path.exists(resolved):
                # Contained under the workflow directory is not found there:
                # a task reading the raw string resolves it against the
                # server's working directory and refuses it, a pipeline
                # argument finds nothing. Either way the run fails, so it is
                # refused now, with the output: hint when it names an own
                # output (#951, #952)
                raise InvalidInputError(
                    f"Refusing to read {what} at '{value}': a bare name "
                    f"is not looked up in the output root, and no file "
                    f"by that name is beside the workflow, so the run "
                    f"would refuse it." + _own_output_hint(value)
                )
        else:
            # A relative path is under base_dir by construction unless it
            # climbs out, and validate_path refuses '..' - but only when the
            # loader reaches it, which is a queued job and three seconds in
            # rather than a validation answer. Checked on the segments here
            # the way validate_media_glob checks a pattern's, so the two
            # spellings of "read outside the roots" are refused at the same
            # moment (#124)
            raise PathTraversalError(
                f"Refusing to read {what} at '{value}': it contains a '..' "
                f"path segment, so it does not resolve inside any directory "
                f"this workflow may read. Put the file in the asset library "
                f"and name it with an 'asset:' reference."
            )
    except (PathTraversalError, InvalidInputError) as e:
        return str(e)
    except Exception:
        # A path that simply does not exist is not this check's business -
        # the loader will say so, with the run's own error
        logger.debug(f"Location check skipped for {value!r}", exc_info=True)
    return None


def location_errors(definition, source_indices=None, base_dir=None):
    """Every media location in the definition that policy refuses.

    Reported as [{path, message}] like the other validation passes, so a
    caller learns before `run_workflow` that the workflow will not be
    allowed to read what it names - rather than after a pipeline load.

    Args:
        definition: The expanded, substituted workflow definition
        source_indices: Step index -> index in the file the author wrote
        base_dir: The workflow file's directory
    """
    errors = []
    for _, step, _, source, _ in references.iter_steps(
        definition.get("steps"), source_indices
    ):
        _walk(step, f"steps[{source}]", base_dir, errors, _weight_rules(step))
        _task_media_errors(step, f"steps[{source}]", base_dir, errors)
    return errors


def refuse_url_for_local_file(value, what):
    """Refuse an http(s) URL where only a file on the server is read.

    Containment would refuse it too, but as a path "outside every directory",
    which misnames the problem; this names it.
    """
    if is_http_url(value):
        raise InvalidInputError(
            f"Refusing to read {what} at '{value}': it is read from a file on "
            f"the server, never fetched from a URL. Upload it with "
            f"upload_asset and name it with an 'asset:' reference."
        )


def _task_media_errors(step, path, base_dir, errors):
    """The TASK_MEDIA_ARGUMENTS of a step's task, checked like a media key.
    A `{"location": ...}` value is already the walk's, through its key."""
    task = step.get("task")
    if not isinstance(task, dict):
        return
    arguments = task.get("arguments")
    if not isinstance(arguments, dict):
        return
    command = task.get("command")
    for key in TASK_WEIGHT_FILE_ARGUMENTS.get(command, ()):
        value = arguments.get(key)
        if isinstance(value, str) and not _deferred(value):
            message = _refusal(validate_weight_name, value, None, f"'{key}'")
            if message:
                errors.append(
                    {"path": f"{path}.task.arguments.{key}", "message": message}
                )
    local_only = LOCAL_ONLY_TASK_ARGUMENTS.get(command, ())
    for key in TASK_MEDIA_ARGUMENTS.get(command, ()):
        here = f"{path}.task.arguments.{key}"
        for sub_path, item in _each(arguments.get(key), here):
            message = None
            if key in local_only:
                message = _refusal(refuse_url_for_local_file, item, f"'{key}'")
            message = message or _check(item, base_dir, f"'{key}'")
            if message:
                # 'arial.ttf' reads as a system font: say what one is (#2305)
                if key == "font":
                    message = f"{message} {FONT_RULE}."
                errors.append({"path": sub_path, "message": message})


def _weight_rules(step):
    """validate_weight_name's (suffixes, subfolders) for a step's task, and
    whether its model_name must be a Hub repo id (a task that downloads its
    weights reads no local directory, so one is refused here, not at run)."""
    task = step.get("task")
    command = task.get("command") if isinstance(task, dict) else None
    if command in SAFETENSORS_ONLY_COMMANDS:
        return (SAFETENSORS_SUFFIX,), False, True
    return None, True, False


def _lora_weight_rules(weight_rules):
    """A `loras` entry's weight file is safetensors whatever its shape: diffusers'
    load_lora_weights reads any other ending as a pickle, so a subfolder (or a
    bare name) does not move it past the suffix (SE-F066)."""
    _, subfolders, hub_only = weight_rules
    return (SAFETENSORS_SUFFIX,), subfolders, hub_only


def _walk(node, path, base_dir, errors, weight_rules=(None, True, False)):
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}"
            if _named_value_errors(key, value, here, base_dir, errors, weight_rules):
                continue
            _media_value_errors(key, value, here, base_dir, errors)
            rules = _lora_weight_rules(weight_rules) if key == "loras" else weight_rules
            _walk(value, here, base_dir, errors, rules)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _walk(item, f"{path}[{index}]", base_dir, errors, weight_rules)


MODEL_OVERRIDE_KEY = "pretrained_model_name_or_path"


def _names_a_model(key):
    return isinstance(key, str) and (
        key == MODEL_OVERRIDE_KEY or key.endswith("_model_name")
    )


def _named_value_errors(key, value, here, base_dir, errors, weight_rules):
    """Check a key whose value is one name - a model, a weight file, a remote
    encoder's URL or a glob - and say whether it was one, which ends the walk
    down it."""
    if key == "model_name" and isinstance(value, str):
        message = _model_name_message(value, base_dir, weight_rules[2])
        if message:
            errors.append({"path": here, "message": message})
        return True
    if _names_a_model(key):
        # A second model a step names under its own key - track_people's
        # sam_model_name, a modular load_components' repo override (one name,
        # or one per component) - is a model name like the first
        named = (
            [(f"{here}.{k}", v) for k, v in value.items()]
            if isinstance(value, dict)
            else _each(value, here)
        )
        for sub_path, name in named:
            if isinstance(name, str):
                message = _model_name_message(name, base_dir, weight_rules[2])
                if message:
                    errors.append({"path": sub_path, "message": message})
        return True
    if key == WEIGHT_NAME_KEY and isinstance(value, str):
        if not _deferred(value):
            suffixes, subfolders, _ = weight_rules
            message = _refusal(
                validate_weight_name,
                value,
                suffixes,
                WEIGHT_NAME_KEY,
                subfolders,
            )
            if message:
                errors.append({"path": here, "message": message})
        return True
    if key == "remote_text_encoder" and isinstance(value, dict):
        url = value.get("url")
        if isinstance(url, str) and not _deferred(url):
            message = _refusal(validate_remote_encoder_url, url)
            if message:
                errors.append({"path": f"{here}.url", "message": message})
        return True
    if key == GLOB_ARGUMENT and isinstance(value, str):
        message = _glob_message(value, base_dir)
        if message:
            errors.append({"path": here, "message": message})
        return True
    return False


def _media_value_errors(key, value, here, base_dir, errors):
    """Check the media a key's value names: a media key's, a voice map's
    references, and a `urls` list's."""
    if is_media_argument(key):
        for sub_path, item in _each(value, here):
            message = _check(item, base_dir, f"'{key}'")
            if message:
                errors.append({"path": sub_path, "message": message})
    if key == "voices" and isinstance(value, dict):
        # attribute_voices maps a voice's name to its reference, and
        # a string reference is a clip it reads - the key is the
        # voice's name, not a media key, so it is checked here or
        # only when the run reaches it (#494)
        for name, item in value.items():
            message = _check(item, base_dir, f"voice '{name}'")
            if message:
                errors.append({"path": f"{here}.{name}", "message": message})
    if key == "urls" and isinstance(value, list):
        for sub_path, item in _each(value, here):
            message = _check(item, base_dir, f"'{key}'")
            if message:
                errors.append({"path": sub_path, "message": message})


def _each(value, path):
    if isinstance(value, list):
        return [(f"{path}[{i}]", item) for i, item in enumerate(value)]
    return [(path, value)]


def _glob_message(pattern, base_dir):
    if _deferred(pattern):
        return None
    return _refusal(validate_media_glob, pattern, base_dir)


def _model_name_message(name, base_dir, hub_only=False):
    if _deferred(name):
        return None
    if hub_only:
        return _refusal(validate_hub_repo_id, name)
    return _refusal(validate_model_name, name, base_dir)


def validate_hub_repo_id(name, what="model_name"):
    """A Hugging Face repo id and nothing else - for a task that downloads.

    Raises:
        InvalidInputError: On a path, a URL, or any other non-repo-id
    """
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(str(name))
    except HFValidationError:
        raise InvalidInputError(
            f"Refusing a {what} of '{name}': this task downloads its weights, "
            f"so it takes a Hugging Face repo id ('owner/name'), not a path."
        ) from None
    return str(name)


def _refusal(check, *args):
    """The message `check` refused its argument with, or None if it allowed it."""
    try:
        check(*args)
    except (PathTraversalError, InvalidInputError) as e:
        return str(e)
    except Exception:
        logger.debug(f"Location check skipped for {args[0]!r}", exc_info=True)
    return None
