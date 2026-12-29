"""Reading a task's clips off their files' headers at validation, and reporting
the ones that do not fit each other.

Shared by `dw/composite_video_errors.py` (#2268) and `dw/face_paste_errors.py`
(#2287): each says which clips to compare and by which rule; how a header is
read and how a refusal is placed in the workflow is here.
"""

from .for_each import render_path
from .media_alternatives import extension_kind
from .probe_paths import resolve_probe_path
from .references import fed_variable, iter_steps


def is_still_file(value, base_dir):
    """Whether this argument names a readable image file."""
    path = resolve_probe_path(value, base_dir, "a video argument")
    return path is not None and extension_kind(path) == "image"


def video_header(value, base_dir, probe):
    """(frame count, (width, height), fps) of a video argument's file, each
    None when it cannot be known yet. A still's header reads as a one-frame
    clip, so it is not read: the still itself is the refusal."""
    path = resolve_probe_path(value, base_dir, "a video argument")
    readable = path is not None and not is_still_file(value, base_dir)
    info = probe(path) if readable else None
    if not info or info.get("kind") != "video":
        return None, None, None
    size = (info.get("width"), info.get("height"))
    return info.get("frame_count"), size if all(size) else None, info.get("fps")


def clip_fit_errors(workflow_definition, command, find, source_indices, written):
    """Every refusal `find(arguments)` - {argument: [sentence]} - makes of the
    workflow's `command` steps, as [{path, message}] (with `variable` when one
    fed the refused clip)."""
    errors = []
    for _, _, task, source, where in iter_steps(
        workflow_definition.get("steps"), source_indices, "task"
    ):
        arguments = task.get("arguments")
        if task.get("command") != command or not isinstance(arguments, dict):
            continue
        for argument, problems in find(arguments).items():
            path = ("task", "arguments", argument)
            variable = fed_variable(written, source, path) if problems else None
            for problem in problems:
                entry = {
                    "path": render_path(("steps", source) + path),
                    "message": f"{problem}{where}",
                }
                if variable is not None:
                    entry["variable"] = variable
                errors.append(entry)
    return errors


__all__ = ["clip_fit_errors", "is_still_file", "video_header"]
