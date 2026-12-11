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
"""

from . import references
from .argument_media import is_media_reference
from .locations import TASK_STILL_ARGUMENTS
from .for_each import cross_entry_key, render_path
from .security import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS


def _is_video_key(key):
    return isinstance(key, str) and (key == "video" or key.endswith("_video"))


def _extension_problem(value):
    """Why this string's extension is not one `fetch_video` will accept, or
    None - including None for anything whose extension is not yet knowable."""
    if not isinstance(value, str):
        return None
    if value.startswith(("http://", "https://")):
        return None
    # Left to the run-time check: not yet resolved to anything an extension
    # can be read off, at the point validation walks the expanded definition
    if references.is_ref(references.UNRESOLVED, value):
        return None
    if references.is_ref((references.CONSTANT, references.PROMPT), value):
        return None
    ext = value.rsplit(".", 1)
    if len(ext) != 2 or not ext[1] or "/" in ext[1]:
        return None
    ext = f".{ext[1].lower()}"
    if ext in ALLOWED_VIDEO_EXTENSIONS:
        return None
    if ext in ALLOWED_IMAGE_EXTENSIONS:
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


def _fed_variable(written, source, path):
    """The declared variable the value at `path` in written step `source`
    came through (`"video": "variable:segment"`), or None - None too when
    the written step cannot be walked to it (a for_each member, whose
    written form is its template).

    The checks here walk the substituted definition, where a template's
    `variable:segment` already reads as the caller's file, so advice to
    edit the step is advice a template caller cannot take (#1896). Naming
    the variable lets the message say what to pass instead, and the error
    carries a `variable` key as a null-variable task argument does (#364).
    """
    if not isinstance(written, dict) or not isinstance(source, int):
        return None
    steps = written.get("steps")
    declared = written.get("variables")
    if not isinstance(steps, list) or not isinstance(declared, dict):
        return None
    if not 0 <= source < len(steps):
        return None
    value = steps[source]
    for part in path + (None,):
        name = references.ref_name(references.VARIABLE, value)
        if name is not None:
            return name if name in declared else None
        if part is None:
            return None
        if isinstance(part, int) and isinstance(value, list) and part < len(value):
            value = value[part]
        elif isinstance(part, str) and isinstance(value, dict):
            value = value.get(part)
        else:
            return None
    return None


def _video_fed_message(value, variable):
    """The refusal for a file a variable hands to a video argument."""
    ext = f".{value.rsplit('.', 1)[-1].lower()}"
    what = "a still image" if ext in ALLOWED_IMAGE_EXTENSIONS else "not a video file"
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
    variable = _fed_variable(written, source, path)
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
    (`_fed_variable`).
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
    if not isinstance(value, str) or value.startswith(("http://", "https://")):
        return None
    if references.is_ref(references.UNRESOLVED, value) or references.is_ref(
        (references.CONSTANT, references.PROMPT), value
    ):
        return None
    parts = value.rsplit(".", 1)
    if len(parts) != 2 or not parts[1] or "/" in parts[1]:
        return None
    if f".{parts[1].lower()}" not in ALLOWED_VIDEO_EXTENSIONS:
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
        result = step.get("result")
        content_type = result.get("content_type") if isinstance(result, dict) else None
        if (
            isinstance(content_type, str)
            and content_type.startswith("video/")
            and isinstance(step.get("name"), str)
        ):
            video_steps.add(step["name"])
    return errors


__all__ = [
    "video_extension_errors",
    "video_into_image_errors",
    "image_extension_errors",
]
