"""What `composite_video` refuses about its clips, as sentences (#2268).

One place for each rule, read twice: `dw/composite_video_errors.py` asks them
at validation of the files whose headers it can probe, and
`dw/tasks/composite_video.py` asks them before it composites, of everything
else. A number that is not known yet is None and refuses nothing. Which kind of
media goes in which background argument is `dw/media_alternatives.py`'s.
"""

COMMAND = "composite_video"
# Two rates this close play in step: 23.976 written as a decimal and as
# 24000/1001 are the same rate
FPS_TOLERANCE = 0.01


def background_choice_problems(arguments):
    """[(argument, message)] unless exactly one background is given; null
    counts as not given. The command's `static_check`."""
    still = arguments.get("background") is not None
    clip = arguments.get("background_clip") is not None
    if still and clip:
        return [
            (
                "background_clip",
                f"{COMMAND} takes one background, and was given both "
                "'background' and 'background_clip' - leave one out",
            )
        ]
    if not still and not clip:
        return [
            (
                "background",
                f"{COMMAND} needs a background - give a still as 'background' "
                "or a clip as 'background_clip'",
            )
        ]
    return []


def still_problem(argument, command=COMMAND):
    """The refusal of a still given as the foreground or a matte."""
    return f"{command} needs '{argument}' as a video, not a still"


def _size(size):
    return f"{size[0]}x{size[1]}"


def matte_problems(
    count,
    size,
    matte_count,
    matte_size,
    *,
    command=COMMAND,
    argument="matte",
    subject="'foreground'",
    remedy="make the matte from this foreground (matte_video)",
):
    """Why this matte does not fit the clip it masks, as sentences: the
    foreground, unless another command names its own clip as `subject`."""
    problems = []
    if None not in (count, matte_count) and count != matte_count:
        problems.append(
            f"{command}: '{argument}' has {matte_count} frames and {subject} has "
            f"{count} - {remedy}"
        )
    if None not in (size, matte_size) and tuple(size) != tuple(matte_size):
        problems.append(
            f"{command}: '{argument}' is {_size(matte_size)} and {subject} is "
            f"{_size(size)} - {remedy}"
        )
    return problems


def background_clip_problems(count, fps, clip_count, clip_fps):
    """Why this background clip cannot run under the foreground."""
    problems = []
    if None not in (fps, clip_fps) and abs(fps - clip_fps) > FPS_TOLERANCE:
        problems.append(
            f"{COMMAND}: 'background_clip' plays at {clip_fps:g} fps and "
            f"'foreground' at {fps:g} fps - use a background clip at {fps:g} fps"
        )
    if None not in (count, clip_count) and clip_count < count:
        problems.append(
            f"{COMMAND}: 'background_clip' has {clip_count} frames and "
            f"'foreground' has {count} - use a background clip of at least "
            f"{count} frames, or trim the foreground and its matte"
        )
    return problems


NO_FRAME_RATE = (
    f"{COMMAND}: 'foreground' carries no frame rate, so the result's speed is "
    "unknown - save that step's clip with its own `result.fps` and pass the "
    "file (`output:`), or pass a step that hands on a clip with its rate"
)

SOUND_LEFT_BEHIND = (
    f"{COMMAND}: 'foreground' is bare frames that left their clip's sound "
    "behind, as video_frames does, so the result would be silent - pass the "
    "clip itself, or put the sound back on the frames with pair_audio"
)


def not_a_video(argument, value):
    """The refusal of a value that holds no frames, naming the clip inside it
    when a step returned several results."""
    message = f"{COMMAND} needs '{argument}' as a video, not {type(value).__name__}"
    if isinstance(value, dict) and "video" in value:
        message += (
            " - that step returned several results; pass its clip as "
            "`previous_result:<step>.video`"
        )
    return message


__all__ = [
    "COMMAND",
    "FPS_TOLERANCE",
    "NO_FRAME_RATE",
    "SOUND_LEFT_BEHIND",
    "background_choice_problems",
    "background_clip_problems",
    "matte_problems",
    "not_a_video",
    "still_problem",
]
