"""Finding the locations in a workflow and putting each to the policy in
dw/locations.py, at validation (`location_errors`)."""

import logging
import os

from . import references
from .locations import (
    GLOB_ARGUMENT,
    LOCAL_ONLY_TASK_ARGUMENTS,
    SAFETENSORS_ONLY_COMMANDS,
    SAFETENSORS_SUFFIX,
    TASK_MEDIA_ARGUMENTS,
    TASK_WEIGHT_FILE_ARGUMENTS,
    WEIGHT_NAME_KEY,
    is_http_url,
    is_media_argument,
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

logger = logging.getLogger("dw")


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
            refuse_other_url(value, what)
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


def _refusal(check, *args):
    """The message `check` refused its argument with, or None if it allowed it."""
    try:
        check(*args)
    except (PathTraversalError, InvalidInputError) as e:
        return str(e)
    except Exception:
        logger.debug(f"Location check skipped for {args[0]!r}", exc_info=True)
    return None
