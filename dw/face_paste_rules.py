"""What `paste_face_track` refuses about its arguments, as sentences (#2287).

One place for each rule, read twice: at validation (the command's
`static_check`, and `dw/face_paste_errors.py` for the files whose headers it can
probe) and by `dw/tasks/face_track.py` / `dw/tasks/person_mask.py` before a
frame is pasted. The ranges of `feather`, `grow` and `soften` from zero up are
the registration's `domains`. How a matte must fit its clip is
`composite_video_rules.matte_problems`, asked here of each matte's own crops.
"""

from .composite_video_rules import matte_problems
from .references import DEFERRED, is_ref
from .task_domains import as_number, source_fps_problems

COMMAND = "paste_face_track"
SOURCE_MATTE = "source_matte"
REPAIRED_MATTE = "repaired_matte"
MATTES = (SOURCE_MATTE, REPAIRED_MATTE)
# Pixels of the crop, not of the frame, so they scale with the face as the crop
# does
DEFAULT_GROW = 8
DEFAULT_SOFTEN = 6


def paste_feather_problems(feather=None):
    """[(argument, message)] when the feather is past 1 - the fraction of the
    mask's radius that fades, so more than all of it is none."""
    number = as_number(feather)
    if number is not None and number > 1:
        return [
            (
                "feather",
                f"{COMMAND} needs 'feather' from 0 to 1 (the fraction "
                f"of the paste's radius that fades out), got {feather!r}",
            )
        ]
    return []


def paste_matte_problems(arguments):
    """[(argument, message)] unless both mattes are given or neither is, and
    for a `grow` or `soften` with no mask to act on. Null counts as not given."""
    given = [name for name in MATTES if arguments.get(name) is not None]
    if len(given) == 1:
        missing = next(name for name in MATTES if name not in given)
        return [
            (
                given[0],
                f"{COMMAND} was given '{given[0]}' without '{missing}' - the "
                "mask joins the person in the original crops and in the redrawn "
                "ones, so give both mattes or neither",
            )
        ]
    if given:
        return []
    return [
        (
            name,
            f"{COMMAND} was given '{name}' without mattes - it shapes the "
            f"person mask, so give '{SOURCE_MATTE}' and '{REPAIRED_MATTE}' too, "
            f"or leave '{name}' out",
        )
        for name in ("grow", "soften")
        if arguments.get(name) is not None
    ]


def paste_face_track_errors(arguments):
    """[(argument, message)] for the paste_face_track rules a literal workflow
    can break before it runs: a feather past 1, an `fps` that is neither
    "source" nor a positive number, and the matte arguments' pairing."""
    feather = arguments.get("feather")
    return (
        ([] if is_ref(DEFERRED, feather) else paste_feather_problems(feather))
        + source_fps_problems(arguments, COMMAND)
        + paste_matte_problems(arguments)
    )


def tracked_crops(track):
    """(frame count, (side, side)) of the crops a track record was cut with,
    each None when the record does not say."""
    if not isinstance(track, dict):
        return None, None
    count, side = track.get("crop_frames"), track.get("crop_size")
    return (
        count if isinstance(count, int) else None,
        (side, side) if isinstance(side, int) else None,
    )


def matte_fit_problems(argument, count, size, matte_count, matte_size):
    """Why this matte does not fit the crops it was made from, as sentences;
    None is a number not known yet. `source_matte` answers to the crops
    crop_face_track cut, `repaired_matte` to the redrawn ones."""
    return matte_problems(
        count,
        size,
        matte_count,
        matte_size,
        command=COMMAND,
        argument=argument,
        subject=("the track's crop clip" if argument == SOURCE_MATTE else "'repaired'"),
        remedy=(
            "make the matte from the clip of crops crop_face_track returned"
            if argument == SOURCE_MATTE
            else "make the matte from the clip given as 'repaired'"
        ),
    )


__all__ = [
    "COMMAND",
    "DEFAULT_GROW",
    "DEFAULT_SOFTEN",
    "MATTES",
    "REPAIRED_MATTE",
    "SOURCE_MATTE",
    "matte_fit_problems",
    "paste_face_track_errors",
    "paste_feather_problems",
    "paste_matte_problems",
    "tracked_crops",
]
