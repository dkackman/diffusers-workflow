"""`composite_video` clips that do not fit each other, refused before the run
when they are files whose headers can be read (#2268).

The rules are `dw/composite_video_rules.py`'s; the task asks the same ones of
clips an earlier step makes, which have no length until that step has run.
"""

from .composite_video_rules import (
    COMMAND,
    background_clip_problems,
    matte_problems,
    still_problem,
)
from .for_each import render_path
from .media import probe_metadata
from .media_alternatives import extension_kind
from .probe_paths import resolve_probe_path
from .references import fed_variable, iter_steps


def _is_still(value, base_dir):
    path = resolve_probe_path(value, base_dir, "a video argument")
    return path is not None and extension_kind(path) == "image"


def _header(value, base_dir, probe):
    """(frame count, (width, height), fps) of a video argument's file, each
    None when it cannot be known yet. A still's header reads as a one-frame
    clip, so it is not read: the still itself is the refusal."""
    path = resolve_probe_path(value, base_dir, "a video argument")
    readable = path is not None and not _is_still(value, base_dir)
    info = probe(path) if readable else None
    if not info or info.get("kind") != "video":
        return None, None, None
    size = (info.get("width"), info.get("height"))
    return info.get("frame_count"), size if all(size) else None, info.get("fps")


def composite_video_errors(
    workflow_definition,
    source_indices=None,
    base_dir=None,
    *,
    probe=probe_metadata,
    written=None,
):
    """Every `composite_video` step whose matte or background clip does not
    fit its foreground, as [{path, message}] (with `variable` when one fed
    the refused clip)."""
    errors = []
    for _, _, task, source, where in iter_steps(
        workflow_definition.get("steps"), source_indices, "task"
    ):
        arguments = task.get("arguments")
        if task.get("command") != COMMAND or not isinstance(arguments, dict):
            continue
        count, size, fps = _header(arguments.get("foreground"), base_dir, probe)
        matte_count, matte_size, _ = _header(arguments.get("matte"), base_dir, probe)
        clip_count, _, clip_fps = _header(
            arguments.get("background_clip"), base_dir, probe
        )
        # A still background_clip is the media alternatives check's to refuse
        stills = {
            name: [still_problem(name)]
            if _is_still(arguments.get(name), base_dir)
            else []
            for name in ("foreground", "matte")
        }
        found = {
            "foreground": stills["foreground"],
            "matte": stills["matte"]
            + matte_problems(count, size, matte_count, matte_size),
            "background_clip": background_clip_problems(
                count, fps, clip_count, clip_fps
            ),
        }
        for argument, problems in found.items():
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


__all__ = ["composite_video_errors"]
