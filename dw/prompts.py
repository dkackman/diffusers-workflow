"""The prompt library: stored prompts a workflow references by name.

A prompt is one JSON file under the prompt directory - its text plus the
metadata the library pages show (description, intended model, tags). A
workflow argument written as 'prompt:name' or 'prompt:folder/name' loads
the file's text at run time, so the prompt is shared by reference rather
than copied into every workflow that uses it.
"""

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict

from . import references
from .schema import load_schema, validate_data
from .library import (
    PROMPT_DIR_ENV_VAR,
    PROMPTS_KIND,
    library_path_from_env,
)
from .security import SecurityError, failure_reason, validate_prompt_reference
from .workspace import PROMPTS_SUBDIR, discover_library

logger = logging.getLogger("dw")


def get_prompt_dir(base_dir=None):
    """The directory stored prompts are rooted at.

    DW_PROMPT_DIR names it explicitly - the server sets it from --prompt-dir,
    and the spawned worker inherits it. Below that, see
    workspace.discover_library for the shared precedence (a named workspace,
    then ./prompts, then a walk up from base_dir, then the workspace's
    prompts/ as the fallback).

    Read at call time, not import time, so a test or worker sees the current
    value.

    Args:
        base_dir: The workflow file's directory, when one anchors the search
    """
    return discover_library(PROMPTS_SUBDIR, PROMPT_DIR_ENV_VAR, base_dir)


def prompt_library(prompt_dir=None, base_dir=None):
    """The prompt library as a `LibraryPath`: the library a save would write
    to first, then the read-only ones an entry point put on the path (the
    prompts a --examples-dir tree brings with it). A name found earlier
    shadows the same name later, the way it does on the workflow search path.

    Args:
        prompt_dir: The first directory; defaults to get_prompt_dir()
        base_dir: The workflow file's directory, anchoring discovery when no
            prompt directory is configured
    """
    primary = prompt_dir or get_prompt_dir(base_dir)
    return library_path_from_env(PROMPTS_KIND, primary)


def resolve_prompt_reference(reference, prompt_dir=None, base_dir=None, library=None):
    """Resolve a 'prompt:' reference to the file it names.

    Args:
        reference: The 'prompt:name' or 'prompt:folder/name' string
        prompt_dir: Directory the name is rooted at; defaults to get_prompt_dir()
        base_dir: The workflow file's directory, anchoring discovery when no
            prompt directory is configured
        library: The `LibraryPath` to resolve over, for a caller that holds
            the search path itself (the server's); it replaces `prompt_dir`,
            `base_dir`, which are ignored
            when it is given

    Returns:
        The validated absolute path of the prompt file

    Raises:
        InvalidInputError: If the name is not a valid prompt name
        ValueError: If no prompt file exists under that name in any directory
            on the search path
    """
    name = references.ref_name(references.PROMPT, reference)
    if name is None:
        # A bare name resolves as written: callers guard with is_prompt_reference,
        # a direct caller need not
        name = reference
    name = validate_prompt_reference(name.strip())
    library = library or prompt_library(prompt_dir, base_dir)
    found = library.find(name, refuse=True)
    if found:
        return found[0]
    # Named by origin, not directory, as an asset's miss is
    searched = ", ".join(dict.fromkeys(root.origin for root in library.roots()))
    raise ValueError(
        f"No prompt named '{name}' in the prompt library ({searched}) - a prompt reference names "
        f"a .json file under the prompt directory, without the extension"
    )


def load_prompt(path):
    """Read and validate one prompt file.

    Args:
        path: Path of the prompt file, already validated

    Returns:
        The prompt as a dict

    Raises:
        ValueError: If the file is not JSON or does not match the prompt
            schema. It says what is wrong, not which file: the caller names it
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error

    status, message = validate_data(data, load_schema("prompt"))
    if not status:
        raise ValueError(f"not a valid prompt: {message}")

    return data


def fetch_prompt(reference, prompt_dir=None, base_dir=None):
    """Read the text a 'prompt:' reference names.

    Args:
        reference: The 'prompt:name' or 'prompt:folder/name' string
        prompt_dir: Directory the name is rooted at; defaults to get_prompt_dir()
        base_dir: The workflow file's directory, anchoring discovery when no
            prompt directory is configured

    Returns:
        The prompt file's text field

    Raises:
        ValueError: If the prompt is missing, invalid, or its text is itself
            a reference
    """
    path = resolve_prompt_reference(reference, prompt_dir, base_dir)
    try:
        text = load_prompt(path)["text"]
    except (OSError, ValueError) as error:
        logger.warning("Cannot use prompt %s from %s: %s", reference, path, error)
        # A failed job reports this message and its traceback to clients, and
        # an OSError's own text holds the path - so it is not chained
        raise ValueError(
            f"Prompt '{reference}' cannot be used: {failure_reason(error)}"
        ) from None

    # Arguments are realized more than once, and iteration expansion scans the
    # realized template - text that begins like a reference would be treated
    # as one on the next pass, so it is data that may not masquerade as syntax
    # (resolved text is substituted where the reference stood, so text that
    # itself looks like one would be resolved again)
    if references.is_ref(references.RESERVED_TEXT, text):
        raise ValueError(
            f"Prompt '{reference}' has text beginning with a reference prefix "
            f"({', '.join(references.RESERVED_TEXT)}) - a prompt's text may not "
            f"itself be a reference"
        )

    logger.info(f"Loaded prompt {reference} from {path}")
    return text


def prompt_text_digest(text):
    """sha256 of a prompt's text: the one form the run manifest records for
    each prompt it inlined (dw/realize.py) and the request ledger's views
    compare against (dw/ledger_views.py). Only the text counts - a prompt's
    description or tags changing leaves its digest as it was."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Digests of prompt files, by (path, mtime_ns, size): a file read once is
# not read again until it changes, across views. Bounded, oldest out
_DIGESTS_KEPT = 1024
_digests = OrderedDict()
_digests_lock = threading.Lock()


class PromptDigests:
    """`name -> sha256 of that prompt's text now`, or None when the name no
    longer resolves (deleted, invalid, unreadable). One per view: a name is
    resolved once however many items reference it, and a file's digest is
    read once per (path, mtime) - a request with prompt references costs a
    stat per distinct prompt, not a read per item.

    Args:
        library: The `LibraryPath` to resolve names over (the server's)
    """

    def __init__(self, library):
        self.library = library
        self._names = {}

    def __call__(self, name):
        if name not in self._names:
            self._names[name] = self._digest(name)
        return self._names[name]

    def _digest(self, name):
        try:
            path = resolve_prompt_reference(name, library=self.library)
            stat = os.stat(path)
        except (SecurityError, OSError, ValueError):
            return None
        key = (path, stat.st_mtime_ns, stat.st_size)
        with _digests_lock:
            if key in _digests:
                _digests.move_to_end(key)
                return _digests[key]
        try:
            digest = prompt_text_digest(load_prompt(path)["text"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
        with _digests_lock:
            _digests[key] = digest
            while len(_digests) > _DIGESTS_KEPT:
                _digests.popitem(last=False)
        return digest
