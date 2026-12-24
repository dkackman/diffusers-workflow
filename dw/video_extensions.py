"""The extension of a `video` argument, checked before the run when it can be.

`fetch_video` (`dw/argument_media.py`) loads every argument named `video` or
`*_video`, and every `{"media_type": "video", "location": ...}` reference
whatever it is named, as a video file - and refuses one whose extension is
not `ALLOWED_VIDEO_EXTENSIONS` there, at run time. A still image handed to
one of those arguments (`"video": "asset:sheet.png"`) validated clean and
then failed the job in seconds with "Video file extension not allowed:
.png", after `get_task("loop_frames")` had described the same argument as
taking "a still image, or frames in any shape a result carries" (#347).

Moved here, into `validation_errors`, for exactly the cases whose extension
is knowable without running anything: a literal file path, or an
`asset:`/`output:` reference whose name carries one - `resolve_path_references`
turns either into a real path before `fetch_video` ever sees it, and the
extension survives that unchanged. A `previous_result:` (or any reference
`expand_for_each` left unresolved) names no file yet and is left to the
existing run-time check, and a URL is left alone too - `fetch_video` never
gates a URL's extension, so refusing one here would refuse something the run
itself accepts.

`video_into_image_errors` is the neighbouring check (#813, after #509): a
pipeline's or composed workflow's `image` / `last_image` argument fed
`previous_result:<step>` where that earlier step declares a `video/*` result.
It resolves to a video at run time and the pipeline refuses it - after the
earlier members of a `for_each` have spent their GPU time. Only that literal,
fully static shape is checked; tasks take a video per frame and are left alone.

`reference_file_errors` does the same for a typed reference's `from_file`
(#2164): the class `reference_type` names declares its media `kind`, and a
file of a kind its from_file() cannot read failed only after the load. An
audio reference takes a video too (its soundtrack is read).
"""

from . import references
from .argument_media import is_media_reference
from .locations import TASK_STILL_ARGUMENTS
from .media_alternatives import (
    extension_kind,
    knowable_extension,
    media_alternative_errors,
    result_kind,
)
from .reference_limits import reference_kind
from .security import ALLOWED_AUDIO_EXTENSIONS
from .for_each import cross_entry_key, render_path


def _is_video_key(key):
    return isinstance(key, str) and (key == "video" or key.endswith("_video"))


def _extension_problem(value):
    """Why this string's extension is not one `fetch_video` will accept, or
    None - including None for anything whose extension is not yet knowable
    (`knowable_extension`: a URL, an unresolved reference)."""
    ext = knowable_extension(value)
    if ext is None:
        return None
    kind = extension_kind(value)
    if kind == "video":
        return None
    if kind == "image":
        return (
            f"'{value}' is a still image, and a video argument loads video "
            f"files - pass it as "
            f'{{"media_type": "image", "location": "{value}"}} to load it as '
            f"a still, or reference a prior image step with 'previous_result:'"
        )
    return f"Video file extension not allowed: {ext}"


def video_extension_problem(value):
    """Why a file argument that is read as a video (whatever it is named)
    cannot be one, or None when it can, or when that is not yet knowable."""
    return _extension_problem(value)


def _video_key_values(value, path):
    """Strings a video-named key hands to `fetch_video` - itself, or each
    element of a list of them. A dict here is a `media_type` reference and
    is walked by `_video_values` instead, same as `fetch_video` handles it."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _video_key_values(item, path + (index,))
    elif isinstance(value, dict):
        yield from _video_values(value, path)


def _video_values(value, path):
    """Every string this walk can attribute to a location `fetch_video`
    will load, paired with the path it sits at."""
    if isinstance(value, dict):
        if is_media_reference(value) and value.get("media_type") == "video":
            location = value.get("location")
            if isinstance(location, str):
                yield path + ("location",), location
            return
        for key, item in value.items():
            if _is_video_key(key):
                yield from _video_key_values(item, path + (key,))
            else:
                yield from _video_values(item, path + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _video_values(item, path + (index,))


def _video_fed_message(value, variable):
    """The refusal for a file a variable hands to a video argument."""
    what = "a still image" if extension_kind(value) == "image" else "not a video file"
    return (
        f"'{value}' was passed to variable '{variable}', which feeds a video "
        f"argument, and it is {what} - pass a video to '{variable}'"
    )


def _image_fed_message(value, variable):
    """The refusal for a video file a variable hands to an image argument."""
    return (
        f"'{value}' was passed to variable '{variable}', which feeds an image "
        f"argument, and it is a video - pass a still image to '{variable}'"
    )


def _error(source, path, where, problem, value, written, fed_message):
    """One {path, message} refusal, worded for the variable that fed it
    when there is one (with a `variable` key), and for the step otherwise."""
    entry = {"path": render_path(("steps", source) + path)}
    variable = references.fed_variable(written, source, path)
    if variable is None:
        entry["message"] = f"{problem}{where}"
    else:
        entry["message"] = f"{fed_message(value, variable)}{where}"
        entry["variable"] = variable
    return entry


def video_extension_errors(workflow_definition, source_indices=None, written=None):
    """Every video argument whose extension `fetch_video` will refuse, for
    every case that extension is knowable before the run, as
    [{path, message}].

    Walks the substituted, expanded definition, the same convention
    `reference_name_errors` and `task_argument_errors` follow: `source_indices`
    maps an expanded step back to the one the author wrote, and a path inside
    a `for_each` member names the member. `written`, the definition before
    substitution, names the variable a refused value was passed through
    (`references.fed_variable`).
    """
    errors = []
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        for path, value in _video_values(step, ()):
            problem = _extension_problem(value)
            if problem is None:
                continue
            errors.append(
                _error(source, path, where, problem, value, written, _video_fed_message)
            )
    return errors


IMAGE_KEYS = ("image", "last_image")


def _is_image_key(key, stills=()):
    return isinstance(key, str) and (
        key == "image" or key.endswith("_image") or key in stills
    )


def _video_in_image_problem(value):
    """Why this string cannot go to an image argument because it names a
    video file, or None - also None whenever its extension is not knowable."""
    if extension_kind(value) != "video":
        return None
    return (
        f"'{value}' is a video, and an image argument loads still images - "
        f"take a still from it with get_first_frame or get_last_frame "
        f"(save: false) and reference that"
    )


def _image_values(value, path, stills=()):
    if isinstance(value, dict):
        if is_media_reference(value):
            return
        for key, item in value.items():
            if _is_image_key(key, stills):
                yield from _image_key_values(item, path + (key,))
            else:
                yield from _image_values(item, path + (key,), stills)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _image_values(item, path + (index,), stills)


def _image_key_values(value, path):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _image_key_values(item, path + (index,))


def image_extension_errors(workflow_definition, source_indices=None, written=None):
    """The reverse of `video_extension_errors`: every `image` / `*_image`
    argument, and a task's declared `still_arguments` (#1893), given a literal path or `asset:`/`output:` name with a video
    extension, which `fetch_image` refuses at run time, as [{path, message}].
    `written` names a variable that fed it, as there."""
    errors = []
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        task = step.get("task") if isinstance(step, dict) else None
        command = task.get("command") if isinstance(task, dict) else None
        stills = TASK_STILL_ARGUMENTS.get(command, ()) if command else ()
        for path, value in _image_values(step, (), stills):
            problem = _video_in_image_problem(value)
            if problem is None:
                continue
            errors.append(
                _error(source, path, where, problem, value, written, _image_fed_message)
            )
    return errors


def video_into_image_errors(workflow_definition, source_indices=None):
    """Every pipeline or workflow-step `image`/`last_image` argument fed
    `previous_result:<step>` of an earlier step whose `result.content_type` is
    `video/*`, as [{path, message}]. Same walk and path convention as
    `video_extension_errors`."""
    errors = []
    video_steps = set()
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        for block_key in ("pipeline", "workflow"):
            block = step.get(block_key)
            arguments = block.get("arguments") if isinstance(block, dict) else None
            if not isinstance(arguments, dict):
                continue
            for key in IMAGE_KEYS:
                value = arguments.get(key)
                if not references.is_ref(references.PREVIOUS_RESULT, value):
                    continue
                name = references.ref_name(references.PREVIOUS_RESULT, value)
                if name not in video_steps:
                    continue
                # Another entry of the member's own list: refused outright by
                # cross_entry_reference_errors (#1101), whose fix is the one
                # that applies - no still can be taken inside one list
                if cross_entry_key(name, step.get("name")) is not None:
                    continue
                errors.append(
                    {
                        "path": render_path(
                            ("steps", source, block_key, "arguments", key)
                        ),
                        "message": (
                            f"'{key}' is fed '{value}'{where}, but step '{name}' "
                            f"declares a video result and an image argument "
                            f"cannot load a video - take a still from it with "
                            f"get_last_frame (save: false) and reference that"
                        ),
                    }
                )
        if result_kind(step) == "video" and isinstance(step.get("name"), str):
            video_steps.add(step["name"])
    return errors


# What each reference kind's from_file() cannot read, by the kind of file
# named. Audio takes a video's soundtrack; a video reference is decoded by
# PyAV, which reads an animated .gif, so that one is left to the run
_REFUSED_BY_REFERENCE = {
    "image": ("video", "audio"),
    "audio": ("image",),
    "video": ("image", "audio"),
}
_REFERENCE_NEEDS = {
    "image": "a still image",
    "audio": "an audio file (or a video, for its soundtrack)",
    "video": "a video",
}
_FILE_IS = {"image": "a still image", "video": "a video", "audio": "an audio file"}


def _file_kind(value):
    """ "image", "video" or "audio" for a string naming such a file, else None."""
    if knowable_extension(value) in ALLOWED_AUDIO_EXTENSIONS:
        return "audio"
    return extension_kind(value)


def reference_file_errors(workflow_definition, source_indices=None, written=None):
    """Every typed reference whose `from_file` names a file of a kind its
    class cannot be built from, as [{path, message}] (with `variable` when a
    variable fed it). Only a knowable extension is judged."""
    errors = []
    for _, _, pipeline, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices, "pipeline"
    ):
        arguments = pipeline.get("arguments")
        if not isinstance(arguments, dict):
            continue
        for key, entries in arguments.items():
            if not isinstance(entries, list):
                continue
            for index, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    continue
                value = entry.get(references.FROM_FILE_KEY)
                found = _file_kind(value)
                if found is None:
                    continue
                kind = reference_kind(entry)
                if found not in _REFUSED_BY_REFERENCE.get(kind, ()):
                    continue
                if kind == "video" and knowable_extension(value) == ".gif":
                    continue
                needs = _REFERENCE_NEEDS[kind]
                path = ("pipeline", "arguments", key, index, references.FROM_FILE_KEY)
                errors.append(
                    _error(
                        source,
                        path,
                        where,
                        f"'{value}' is {_FILE_IS[found]}, and this {kind} "
                        f"reference needs {needs}",
                        value,
                        written,
                        lambda value, variable, found=found, kind=kind, needs=needs: (
                            f"'{value}' was passed to variable '{variable}', which "
                            f"feeds the {kind} reference, and it is {_FILE_IS[found]} "
                            f"- pass {needs} to '{variable}'"
                        ),
                    )
                )
    return errors


def media_extension_errors(workflow_definition, source_indices=None, written=None):
    """The four checks of this module as the one list `validation_errors`
    reports under `video_extensions`: a still in a video argument, a video
    step fed to an image argument, a video in an image argument, then a
    reference's `from_file` of the wrong kind - each
    after a task argument given the kind its command sends to another
    command (dw/media_alternatives.py, #2052), whose refusal names that
    command and so replaces the generic one at the same path."""
    named = media_alternative_errors(workflow_definition, source_indices, written)
    paths = {entry["path"] for entry in named}
    generic = (
        video_extension_errors(workflow_definition, source_indices, written)
        + video_into_image_errors(workflow_definition, source_indices)
        + image_extension_errors(workflow_definition, source_indices, written)
        + reference_file_errors(workflow_definition, source_indices, written)
    )
    return named + [entry for entry in generic if entry["path"] not in paths]


__all__ = [
    "media_extension_errors",
    "video_extension_errors",
    "video_into_image_errors",
    "image_extension_errors",
    "reference_file_errors",
]
