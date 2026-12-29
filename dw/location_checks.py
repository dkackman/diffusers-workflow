"""Finding the locations in a workflow and putting each to the policy.

`dw/locations.py` says whether one path, URL or name is allowed. This module
says which strings are one, and asks at three moments:

- `location_errors`, at validation, over the document. `validate_workflow`
  refuses before a model load is spent.
- `refuse_computed_names`, as a workflow's steps begin, over names only: a
  parent workflow may have computed one for its child, and a `prompt:`
  reference has become its text.
- `refuse_computed_arguments` (and `refuse_constructor_paths`), over the
  arguments an earlier step's result has just filled, before anything is
  called with them.

A location is found by its key where the key is known to name one. The keyword
arguments of a loader, a constructor or a pipeline call are judged by the shape
of the value instead, since the library decides which of them it opens.
"""

import logging
import os
import re

from . import references
from .locations import (
    GLOB_ARGUMENT,
    LOCAL_ONLY_TASK_ARGUMENTS,
    SAFETENSORS_ONLY_COMMANDS,
    SAFETENSORS_SUFFIX,
    TASK_MEDIA_ARGUMENTS,
    TASK_WEIGHT_FILE_ARGUMENTS,
    WEIGHT_NAME_KEY,
    elsewhere_message,
    is_http_url,
    is_media_argument,
    opened_outside,
    own_output_hint,
    refuse_other_url,
    refuse_url_for_local_file,
    validate_hub_repo_id,
    validate_media_glob,
    validate_media_path,
    validate_media_url,
    validate_model_name,
    validate_remote_encoder_url,
)
from .security import (
    FONT_RULE,
    InvalidInputError,
    PathTraversalError,
    validate_weight_name,
)
from .trust import (
    LOADER_ARGUMENT_BLOCKS,
    LOADER_REDIRECT_ARGUMENTS,
    ORIGINAL_CONFIG_ARGUMENTS,
    PIPELINE_STEP_KEYS,
    workflows_are_trusted,
)

logger = logging.getLogger("dw")

# `_walk`'s `media` for resolved arguments: what is still a string there was
# not loaded by dw, so a library opens it, or a task only passes it on
COMPUTED = "computed"

# The blocks handed to a loader or a constructor as keyword arguments. Many of
# those keywords open a file (`vocab_file`, `gguf_file`, `tokenizer_file`,
# `config`, a `subfolder` that climbs), so the values are judged by their
# shape, not by a list of names. So are the arguments a pipeline is called
# with: a processor opens any string it is given as an image
LOADER_PATH_BLOCKS = (*LOADER_ARGUMENT_BLOCKS, "ip_adapter", "quantization_config")
_TASK_ARGUMENTS = ".task.arguments"
_PIPELINE_BLOCKS = tuple(f".{key}" for key in PIPELINE_STEP_KEYS)

# Task arguments handed to a transformers pipeline as they are: a `voice_preset`
# may be a .npz file
_TASK_LIBRARY_ARGUMENTS = ("voice_preset", "forward_params")

# Joined onto a model's folder, or the Hub cache's, wherever they are written
_FOLDER_KEYS = ("subfolder", "revision")

# Arguments that are written text, which may well start with a '/'. A prompt
# named for media (`audio_prompt`) is a file in some models
_TEXT_ARGUMENT = re.compile(
    r"(?!.*(image|video|audio|voice|mask))(\w+_)?(prompts?|instructions?)(_\d+)?"
    r"|text|lyrics|caption|description|style|tags|transcription|stop_strings"
)

# 'file:/x' as well as 'file://x', in any case. Two letters, or it is a drive
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]+:/")

# Keywords a library never opens from the process's directory: the first four
# are joined onto a repo's files, the last is a format's name
_NOT_OPENED = (
    "subfolder",
    "image_encoder_folder",
    "revision",
    "variant",
    "output_type",
)

# A pipeline's or component's whole checkpoint: a Hub file's URL, which
# diffusers downloads, or a file on the server
SINGLE_FILE_KEY = "from_single_file"

# diffusers' own names for that argument. A model class reads the first over
# the positional one, so either would replace the checkpoint checked here
SINGLE_FILE_ALIASES = (
    "pretrained_model_link_or_path",
    "pretrained_model_link_or_path_or_dict",
)

_HUB_FILE_URL = re.compile(r"https://huggingface\.co/([^/]+/[^/]+)/(.+)")

MODEL_OVERRIDE_KEY = "pretrained_model_name_or_path"

# Keys whose whole value another check reads: the walk's own, or the trust
# gate, which refuses the last two sets whatever they hold (dw/trust.py)
_CHECKED_WHOLE = frozenset(
    {
        "model_name",
        WEIGHT_NAME_KEY,
        GLOB_ARGUMENT,
        *_FOLDER_KEYS,
        SINGLE_FILE_KEY,
        *LOADER_PATH_BLOCKS,
        *LOADER_REDIRECT_ARGUMENTS,
        *ORIGINAL_CONFIG_ARGUMENTS,
    }
)


def _deferred(value):
    """Whether a location is resolved later rather than being one now."""
    return references.is_ref(references.DEFERRED, value)


def _check(value, base_dir, what, written=True):
    """The policy message for one location, or None if it is fine. `written` is
    whether it is in the document, rather than left over once a run has loaded
    what dw loads."""
    if not isinstance(value, str) or not value or _deferred(value):
        return None
    try:
        if is_http_url(value):
            validate_media_url(value, what)
        elif "://" in value or _URL_SCHEME.match(value):
            refuse_other_url(value, what)
            validate_media_url(value, what)
        elif os.path.isabs(value):
            validate_media_path(value, base_dir, what, require_exists=False)
        elif ".." not in value.replace("\\", "/").split("/"):
            # A bare relative name resolves against the workflow directory and
            # is refused at run time when that lands outside every root (a
            # manifest file name from get_job is the usual case)
            resolved = validate_media_path(value, base_dir, what, require_exists=False)
            if not written:
                # dw has loaded what it loads itself, so whatever reads this
                # string opens it from the process's directory. One that names
                # nothing there may be text a task only passes on
                if opened_outside(value, base_dir):
                    raise PathTraversalError(elsewhere_message(what, value))
            elif not os.path.exists(resolved):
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
                    f"would refuse it." + own_output_hint(value)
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


def refuse_computed_names(step, base_dir=None):
    """Refuse a step whose model, weight file, glob, remote encoder or loader
    path is outside what a workflow may read, now that the run knows the names.

    A model name goes to `from_pretrained` or a weights loader as it is, and
    `location_errors` never sees one a parent workflow or an earlier step
    computed. A reference no step has resolved yet is left for
    `refuse_computed_arguments`, which comes after it.

    Raises:
        PathTraversalError: Naming the first name refused
    """
    _refuse_first(step, base_dir, media=False)


def refuse_computed_arguments(action, base_dir=None):
    """`refuse_computed_names` on an action's resolved arguments, and their
    media too: a string an earlier step wrote reaches some models as it is,
    and transformers opens the path or URL itself.

    Args:
        action: {"task": {...}} or {"pipeline": {...}} holding the arguments
        base_dir: The workflow file's directory
    """
    _refuse_first(action, base_dir, media=COMPUTED)


def refuse_constructor_paths(arguments, base_dir=None):
    """Refuse a constructor's arguments that name a model, media or path a
    workflow may not read."""
    _refuse_first({references.FROM_ARGUMENTS_KEY: arguments}, base_dir, media=COMPUTED)


def _refuse_first(step, base_dir, media):
    if workflows_are_trusted():
        return
    errors = []
    _walk(step, "", base_dir, errors, _weight_rules(step), media)
    if media:
        _task_media_errors(step, "", base_dir, errors, written=False)
    if errors:
        raise PathTraversalError(errors[0]["message"])


def _task_media_errors(step, path, base_dir, errors, written=True):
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
            message = message or _check(item, base_dir, f"'{key}'", written)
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


def _walk(node, path, base_dir, errors, weight_rules=(None, True, False), media=True):
    """Collect the refusals of every location under `node`: the names, and
    with `media` the media keys too. `media` is COMPUTED for arguments a run
    has resolved."""
    if isinstance(node, dict):
        if SINGLE_FILE_KEY in node and not workflows_are_trusted():
            _single_file_errors(node, path, base_dir, errors)
        for key, value in node.items():
            here = f"{path}.{key}"
            if _named_value_errors(key, value, here, base_dir, errors, weight_rules):
                continue
            if media:
                _media_value_errors(
                    key, value, here, base_dir, errors, media is not COMPUTED
                )
            if (
                key in LOADER_PATH_BLOCKS
                or (key in _FOLDER_KEYS and not path.endswith(".result"))
                or (key == "arguments" and path.endswith(_PIPELINE_BLOCKS))
                or (key in _TASK_LIBRARY_ARGUMENTS and path.endswith(_TASK_ARGUMENTS))
            ):
                _loader_path_errors(key, value, here, base_dir, errors)
            rules = _lora_weight_rules(weight_rules) if key == "loras" else weight_rules
            _walk(value, here, base_dir, errors, rules, media)
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _walk(item, f"{path}[{index}]", base_dir, errors, weight_rules, media)


def _path_shaped(value):
    """Whether a string can only be a path that leaves where it starts:
    absolute, a home directory, a drive, or with a '..' segment."""
    return isinstance(value, str) and (
        os.path.isabs(value)
        or value.startswith(("~", "\\"))
        or value[1:3] in (":\\", ":/")
        or ".." in value.replace("\\", "/").split("/")
    )


def _loader_path_errors(key, value, here, base_dir, errors, named=False):
    """Refuse a string under a loader block that is a path outside the roots or
    a URL, whatever its key. A `named` one has a check of its own, which reads
    strings only: an object under its key is judged here. So is a URL under an
    audio name, which dw fetches for a task but not for a pipeline."""
    if isinstance(value, dict):
        for name, item in value.items():
            if name not in _CHECKED_WHOLE and not _names_a_model(name):
                _loader_path_errors(
                    name,
                    item,
                    f"{here}.{name}",
                    base_dir,
                    errors,
                    is_media_argument(name),
                )
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _loader_path_errors(key, item, f"{here}[{index}]", base_dir, errors, named)
    elif not isinstance(value, str) or _deferred(value):
        return
    elif not named or (_library_audio(key) and _URL_SCHEME.match(value)):
        message = _loader_path_message(key, value, base_dir)
        if message:
            errors.append({"path": here, "message": message})


def _library_audio(key):
    """Whether a pipeline's argument is audio dw does not load. It does load
    `hold_audio` (pipeline_processors/h3_hold.py)."""
    return key != "hold_audio" and (key == "audio" or key.endswith("_audio"))


def _loader_path_message(key, value, base_dir):
    if workflows_are_trusted() or _TEXT_ARGUMENT.fullmatch(str(key)):
        return None
    if _URL_SCHEME.match(value):
        if not value.lower().startswith(("http://", "https://")):
            return _refusal(validate_media_url, value, f"'{key}'")
        return (
            f"Refusing '{key}' at '{value}': the library would fetch it itself, "
            f"and follow a redirect to any host. Upload the file and name it "
            f"with an 'asset:' reference, or write an image or a video as "
            f'{{"media_type": "image", "location": "https://..."}}, which this '
            f"server fetches. A URL an earlier step wrote is fetched here only "
            f"under an 'image' or 'video' name. Pass --trust-workflows if you "
            f"trust this workflow's source."
        )
    if _path_shaped(value) and (
        value.startswith("~")
        or _refusal(validate_media_path, value, base_dir, "", False)
    ):
        return (
            f"Refusing '{key}' at '{value}': a path a library opens must be "
            f"inside a directory this workflow may read (its own directory, the "
            f"asset libraries and the output root), with no '..' in it. "
            f"Pass --trust-workflows if you trust this workflow's source."
        )
    if key in _NOT_OPENED:
        return None
    # Bark's processor adds the ending to a preset written without it
    opened = (value, f"{value}.npz") if key == "voice_preset" else (value,)
    if any(opened_outside(name, base_dir) for name in opened):
        return elsewhere_message(f"a '{key}'", value)
    return None


def _is_hub_file_url(name, base_dir):
    """Whether a string is a Hub file's URL that diffusers can only download.

    diffusers strips the host and tries what is left as a local folder and
    file first, so `https://huggingface.co/../../x` is a path on this machine.
    The host names are refused in what is left because it strips every one,
    which is also why it cannot load an `https://hf.co/` link.
    """
    match = _HUB_FILE_URL.fullmatch(name)
    if match is None:
        return False
    repo, filename = match.groups()
    if any(host in f"{repo}/{filename}" for host in ("hf.co/", "huggingface.co/")):
        return False
    # The repo is tried as a folder in the process's directory
    if opened_outside(repo, base_dir):
        return False
    return (
        _refusal(validate_hub_repo_id, repo) is None
        and _refusal(validate_weight_name, filename) is None
    )


def _single_file_errors(block, path, base_dir, errors):
    """Check the checkpoint a loader block names, and the `config` beside it
    (a Hub repo id or a local model directory, like a model_name)."""
    name = block[SINGLE_FILE_KEY]
    if isinstance(name, str) and not _deferred(name):
        if not _is_hub_file_url(name, base_dir) and not _single_file_allowed(
            name, base_dir
        ):
            message = (
                f"Refusing to read '{SINGLE_FILE_KEY}' at '{name}': it is not a "
                f"Hub file's URL (https://huggingface.co/owner/name/blob/main/"
                f"file), and it resolves outside every directory this workflow "
                f"may read. Move the file into the asset library and name it "
                f"with an 'asset:' reference (or into the workflow's own "
                f"directory, named by its full path), or pass --trust-workflows "
                f"if you trust this workflow's source."
            )
            errors.append({"path": f"{path}.{SINGLE_FILE_KEY}", "message": message})
    for key in SINGLE_FILE_ALIASES:
        if block.get(key) is not None:
            message = f"Refusing '{key}': name the checkpoint with '{SINGLE_FILE_KEY}'."
            errors.append({"path": f"{path}.{key}", "message": message})
    config = block.get("config")
    # A path is refused with the block's other keywords
    if isinstance(config, str) and not _loader_path_message("config", config, base_dir):
        message = _model_name_message(config, base_dir)
        if message:
            errors.append({"path": f"{path}.config", "message": message})


def _single_file_allowed(name, base_dir):
    """Whether the file diffusers would open is inside a root. It opens a
    relative name against the process's directory, not the workflow's, so that
    is the path checked."""
    if "://" in name or ".." in name.replace("\\", "/").split("/"):
        return False
    opened = os.path.abspath(name)
    return _refusal(validate_media_path, opened, base_dir, "", False) is None


def _names_a_model(key):
    return isinstance(key, str) and (
        key == MODEL_OVERRIDE_KEY or key.endswith("_model_name")
    )


def _named_value_errors(key, value, here, base_dir, errors, weight_rules):
    """Check a key whose value is one name - a model, a weight file, a remote
    encoder's URL or a glob - and say whether it was one, which ends the walk
    down it."""
    if key == "model_name" or _names_a_model(key):
        # A second model a step names under its own key - track_people's
        # sam_model_name, a modular load_components' repo override (one name,
        # or one per component) - is a model name like the first
        for sub_path, name in _strings(value, here):
            message = _model_name_message(name, base_dir, weight_rules[2])
            if message:
                errors.append({"path": sub_path, "message": message})
        return True
    if key == WEIGHT_NAME_KEY:
        suffixes, subfolders, _ = weight_rules
        for sub_path, name in _strings(value, here):
            if _deferred(name):
                continue
            message = _refusal(
                validate_weight_name, name, suffixes, WEIGHT_NAME_KEY, subfolders
            )
            if message:
                errors.append({"path": sub_path, "message": message})
        return True
    if key == "remote_text_encoder" and isinstance(value, dict):
        url = value.get("url")
        if isinstance(url, str) and not _deferred(url):
            message = _refusal(validate_remote_encoder_url, url)
            if message:
                errors.append({"path": f"{here}.url", "message": message})
        return True
    if key == GLOB_ARGUMENT:
        for sub_path, pattern in _strings(value, here):
            message = _glob_message(pattern, base_dir)
            if message:
                errors.append({"path": sub_path, "message": message})
        return True
    return False


def _media_value_errors(key, value, here, base_dir, errors, written=True):
    """Check the media a key's value names: a media key's, a voice map's
    references, and a `urls` list's."""
    if is_media_argument(key):
        for sub_path, item in _each(value, here):
            message = _check(item, base_dir, f"'{key}'", written)
            if message:
                errors.append({"path": sub_path, "message": message})
    if key == "voices" and isinstance(value, dict):
        # attribute_voices maps a voice's name to its reference, and
        # a string reference is a clip it reads - the key is the
        # voice's name, not a media key, so it is checked here or
        # only when the run reaches it (#494)
        for name, item in value.items():
            message = _check(item, base_dir, f"voice '{name}'", written)
            if message:
                errors.append({"path": f"{here}.{name}", "message": message})
    if key == "urls" and isinstance(value, list):
        for sub_path, item in _each(value, here):
            message = _check(item, base_dir, f"'{key}'", written)
            if message:
                errors.append({"path": sub_path, "message": message})


def _each(value, path):
    """Each value with its path, through lists at any depth: OmniGen's
    `input_images` is a list per prompt."""
    if not isinstance(value, (list, tuple)):
        return [(path, value)]
    return [
        found
        for index, item in enumerate(value)
        for found in _each(item, f"{path}[{index}]")
    ]


def _strings(value, path):
    """Every string at any depth under `value`, with its path: a loader takes
    some names one per component, or as a list."""
    if isinstance(value, dict):
        entries = [(f"{path}.{key}", item) for key, item in value.items()]
    elif isinstance(value, (list, tuple)):
        entries = [(f"{path}[{index}]", item) for index, item in enumerate(value)]
    else:
        return [(path, value)] if isinstance(value, str) else []
    return [found for here, item in entries for found in _strings(item, here)]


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


def _refusal(check, *args):
    """The message `check` refused its argument with, or None if it allowed it."""
    try:
        check(*args)
    except (PathTraversalError, InvalidInputError) as e:
        return str(e)
    except Exception:
        logger.debug(f"Location check skipped for {args[0]!r}", exc_info=True)
    return None
