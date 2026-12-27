"""A task argument given the other kind of media, refused at validation with
the command that takes that kind (#2052).

A command declares the media kind an argument refuses, and the command to
use instead, as `media_alternatives` on `register_command` or
`register_processor_rules` (dw/tasks/registry.py): `remove_background`'s
`image` refuses a video (use `matte_video`), and `matte_video`'s `video`
refuses a still (use `remove_background`). An alternative that is another
argument of the same table is that argument, not a command: `composite_video`
takes a still as `background` and a clip as `background_clip`.

This module finds every such
argument whose kind is knowable before the run:

- a literal path, `asset:` or `output:` name, by its extension;
- an explicit `{"media_type": ..., "location": ...}` reference, by its type;
- `previous_result:<step>` of an earlier step, by that step's declared
  `result.content_type`, else by the kind its task command hands on
  (`TASK_RESULT_KINDS`: `video_frames`' frames are a clip, so they are not a
  still for `remove_background` either).

Its refusal replaces the generic one `dw/video_extensions.py` gives the same
argument (`media_extension_errors` drops that one), since this one names
the command that fits.
"""

from . import references
from .argument_media import is_media_reference
from .for_each import cross_entry_key, render_path
from .locations import TASK_MEDIA_ALTERNATIVES, TASK_RESULT_KINDS
from .security import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
)

_ARTICLE = {"image": "a still image", "video": "a video"}


def knowable_extension(value):
    """The lower-cased extension (".png") a string names, when it is knowable
    before the run, else None: None for a non-string, a URL (`fetch_video`
    never gates a URL's extension), a reference not yet resolved to a file,
    and a string with no extension. The one gate every validate-time
    media-kind check reads (`dw/video_extensions.py` too)."""
    if not isinstance(value, str):
        return None
    if value.startswith(("http://", "https://")):
        return None
    if references.is_ref(references.UNRESOLVED, value) or references.is_ref(
        (references.CONSTANT, references.PROMPT), value
    ):
        return None
    parts = value.rsplit(".", 1)
    if len(parts) != 2 or not parts[1] or "/" in parts[1]:
        return None
    return f".{parts[1].lower()}"


def extension_kind(value):
    """ "image", "video" or "audio" for a string naming such a file, else
    None - also None whenever `knowable_extension` is."""
    ext = knowable_extension(value)
    if ext in ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    if ext in ALLOWED_AUDIO_EXTENSIONS:
        return "audio"
    return None


def _value_kind(value, step_kinds, step_name):
    """The media kind of an argument's value when it is knowable now."""
    if is_media_reference(value):
        kind = value.get("media_type")
        return kind if kind in _ARTICLE else None
    # A location that names no `media_type` is read by its extension
    if isinstance(value, dict) and "media_type" not in value:
        value = value.get("location")
    if not isinstance(value, str):
        return None
    if references.is_ref(references.PREVIOUS_RESULT, value):
        name = references.ref_name(references.PREVIOUS_RESULT, value)
        # Another entry of a member's own list is cross_entry_reference_errors'
        if cross_entry_key(name, step_name) is not None:
            return None
        return step_kinds.get(name)
    return extension_kind(value)


def result_kind(step):
    """ "image" or "video" as a step's declared `result.content_type` says,
    else None - the one reader of that declaration for validate-time
    media-kind checks (`video_into_image_errors` too)."""
    result = step.get("result") if isinstance(step, dict) else None
    content_type = result.get("content_type") if isinstance(result, dict) else None
    if not isinstance(content_type, str):
        return None
    kind = content_type.split("/", 1)[0]
    return kind if kind in _ARTICLE else None


def handed_on_kind(step):
    """ "image" or "video" as an earlier step hands its result on: its
    declared `result.content_type` (`result_kind`), else the kind its task
    command declares (`TASK_RESULT_KINDS`), else None.

    `video_into_image_errors` reads the declaration alone: a pipeline's
    image-like argument may take a frame array on purpose (LTX-2's keyframe
    conditions), which only a task's `media_alternatives` refuses."""
    kind = result_kind(step)
    if kind is not None:
        return kind
    task = step.get("task") if isinstance(step, dict) else None
    command = task.get("command") if isinstance(task, dict) else None
    return TASK_RESULT_KINDS.get(command) if isinstance(command, str) else None


def other_argument(command, argument, kind):
    """The end of a refusal for a kind that `command` takes in another of its
    arguments ("... - pass it as 'background_clip' instead"), else None."""
    alternatives = TASK_MEDIA_ALTERNATIVES.get(command) or {}
    other = alternatives.get(argument, {}).get(kind)
    if other not in alternatives:
        return None
    return f"it is {_ARTICLE[kind]} - pass it as '{other}' instead"


def _message(command, argument, value, kind, alternative, variable=None):
    fed = (
        f"'{value}' was passed to variable '{variable}', which feeds "
        if variable
        else f"'{value}' goes to "
    )
    other = other_argument(command, argument, kind)
    if other is not None:
        return f"{fed}{command}'s '{argument}', and {other}"
    return (
        f"{fed}{command}'s '{argument}', and it is {_ARTICLE[kind]} that "
        f"{command} does not take - use {alternative} for {_ARTICLE[kind]}"
    )


def media_alternative_errors(workflow_definition, source_indices=None, written=None):
    """Every task argument given the media kind its command refuses, as
    [{path, message}] naming the command to use instead (with `variable`
    when a variable fed it). Same walk and path convention as
    `dw/video_extensions.py`."""
    errors = []
    step_kinds = {}
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        if not isinstance(step, dict):
            continue
        task = step.get("task")
        command = task.get("command") if isinstance(task, dict) else None
        arguments = task.get("arguments") if isinstance(task, dict) else None
        alternatives = TASK_MEDIA_ALTERNATIVES.get(command) if command else None
        if alternatives and isinstance(arguments, dict):
            for argument, refused in alternatives.items():
                value = arguments.get(argument)
                kind = _value_kind(value, step_kinds, step.get("name"))
                if kind not in refused:
                    continue
                path = ("task", "arguments", argument)
                variable = references.fed_variable(written, source, path)
                entry = {
                    "path": render_path(("steps", source) + path),
                    "message": _message(
                        command, argument, value, kind, refused[kind], variable
                    )
                    + where,
                }
                if variable is not None:
                    entry["variable"] = variable
                errors.append(entry)
        kind = handed_on_kind(step)
        if kind is not None and isinstance(step.get("name"), str):
            step_kinds[step["name"]] = kind
    return errors


__all__ = [
    "extension_kind",
    "handed_on_kind",
    "knowable_extension",
    "media_alternative_errors",
    "other_argument",
    "result_kind",
]
