"""`paste_face_track` mattes that do not fit their crops, refused before the run
when the files can be read (#2287).

The rules are `dw/face_paste_rules.py`'s; the task asks the same ones of clips
an earlier step makes. The crops `source_matte` was made from are not an
argument, so their count and size are read off the track record.
"""

from .clip_fit_errors import clip_fit_errors, is_still_file, video_header
from .composite_video_rules import still_problem
from .face_paste_rules import (
    COMMAND,
    MATTES,
    REPAIRED_MATTE,
    SOURCE_MATTE,
    matte_fit_problems,
    tracked_crops,
)
from .locations import load_json_record
from .media import probe_metadata
from .probe_paths import resolve_probe_path


def _track_file(value, base_dir):
    """The record in a track argument's file, or None when it is not there
    yet; one the run would refuse is the run's to refuse."""
    path = resolve_probe_path(value, base_dir, "a track argument")
    if path is None:
        return None
    try:
        return load_json_record(path, base_dir, "a track argument")
    except (OSError, ValueError):
        return None


def face_paste_errors(
    workflow_definition,
    source_indices=None,
    base_dir=None,
    *,
    probe=probe_metadata,
    written=None,
):
    """Every `paste_face_track` step with a matte whose frame count or size is
    not its crops', as [{path, message}] (with `variable` when one fed it)."""

    def find(arguments):
        if all(arguments.get(name) is None for name in MATTES):
            return {}
        crops = {
            SOURCE_MATTE: tracked_crops(_track_file(arguments.get("track"), base_dir)),
            REPAIRED_MATTE: video_header(arguments.get("repaired"), base_dir, probe)[
                :2
            ],
        }
        found = {}
        for name in MATTES:
            value = arguments.get(name)
            if is_still_file(value, base_dir):
                found[name] = [still_problem(name, COMMAND)]
                continue
            matte = video_header(value, base_dir, probe)[:2]
            found[name] = matte_fit_problems(name, *crops[name], *matte)
        return found

    return clip_fit_errors(workflow_definition, COMMAND, find, source_indices, written)


__all__ = ["face_paste_errors"]
