"""`composite_video` clips that do not fit each other, refused before the run
when they are files whose headers can be read (#2268).

The rules are `dw/composite_video_rules.py`'s; the task asks the same ones of
clips an earlier step makes, which have no length until that step has run.
"""

from .clip_fit_errors import clip_fit_errors, is_still_file, video_header
from .composite_video_rules import (
    COMMAND,
    background_clip_problems,
    matte_problems,
    still_problem,
)
from .media import probe_metadata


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

    def find(arguments):
        count, size, fps = video_header(arguments.get("foreground"), base_dir, probe)
        matte_count, matte_size, _ = video_header(
            arguments.get("matte"), base_dir, probe
        )
        clip_count, _, clip_fps = video_header(
            arguments.get("background_clip"), base_dir, probe
        )
        # A still background_clip is the media alternatives check's to refuse
        stills = {
            name: [still_problem(name)]
            if is_still_file(arguments.get(name), base_dir)
            else []
            for name in ("foreground", "matte")
        }
        return {
            "foreground": stills["foreground"],
            "matte": stills["matte"]
            + matte_problems(count, size, matte_count, matte_size),
            "background_clip": background_clip_problems(
                count, fps, clip_count, clip_fps
            ),
        }

    return clip_fit_errors(workflow_definition, COMMAND, find, source_indices, written)


__all__ = ["composite_video_errors"]
