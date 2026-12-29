"""The person mask `paste_face_track` cuts its round paste down to (#1320).

A face redraw changes the background of its crop too, and a round paste carries
that background back. Given a person matte of the original crops and one of the
redrawn crops, the mask of each frame is their union, averaged over three
frames, grown and softened; `face_track.paste_crop` multiplies it into the round
fade. Matting is another step's: this module only reads mattes.

The sizes are the crop's own pixels, so they scale with the face as the crop
does. What the mattes must fit is `dw/face_paste_rules.py`'s.
"""

import numpy as np

from ..composite_video_rules import still_problem
from ..events import emit_warning
from ..face_paste_rules import (
    COMMAND,
    DEFAULT_GROW,
    DEFAULT_SOFTEN,
    REPAIRED_MATTE,
    SOURCE_MATTE,
    matte_fit_problems,
    tracked_crops,
)
from ..media_alternatives import extension_kind
from .composite_video import refine_matte
from .video_utils import frames_as_pil_list, load_audio_video

# A pixel is the person's from half white up
PERSON_LEVEL = 128


def is_empty(mask):
    """No pixel is at least half person."""
    return not (mask >= PERSON_LEVEL).any()


def average_three(masks, starts):
    """Each frame's mask averaged with its neighbours', as float32 0-255.

    `starts` are the frames a cut or a tracking reset begins at: a neighbour on
    the far side of one is left out. So is an empty neighbour, which is a
    detector miss and would thin a good mask. An empty frame stays empty.
    """
    run = np.cumsum([index in starts for index in range(len(masks))])
    empty = [is_empty(mask) for mask in masks]
    out = []
    for index, mask in enumerate(masks):
        if empty[index]:
            out.append(np.zeros(mask.shape, np.float32))
            continue
        near = [
            masks[i]
            for i in range(max(0, index - 1), min(len(masks), index + 2))
            if run[i] == run[index] and not empty[i]
        ]
        out.append(np.mean(near, axis=0, dtype=np.float32))
    return out


def person_masks(original, redrawn, starts, grow, soften):
    """The crop-sized 0-255 mask of each frame, from both crops' person masks:
    widened by `grow` px, then blurred by a gaussian of radius `soften` px."""
    joined = [np.maximum(a, b) for a, b in zip(original, redrawn)]
    return [
        refine_matte(np.rint(mask).astype(np.uint8), -grow, soften)
        for mask in average_three(joined, starts)
    ]


def track_starts(track):
    """The frames the track started again at: a cut, a shot or a lost face."""
    return {int(reset["frame"]) for reset in track.get("resets") or []}


def _matte_frames(matte, argument, count, size):
    """The matte's frames as grey images, refused unless they are its crops'
    in number and size."""
    if isinstance(matte, str):
        if extension_kind(matte) == "image":
            raise ValueError(still_problem(argument, COMMAND))
        matte = load_audio_video(matte)
    frames = [frame.convert("L") for frame in frames_as_pil_list(matte)]
    problems = matte_fit_problems(
        argument, count, size, len(frames), frames[0].size if frames else None
    )
    if problems:
        raise ValueError("; ".join(problems))
    return frames


def paste_masks(source_matte, repaired_matte, crops, track, grow, soften):
    """One mask for each frame of the tracked clip, the pad frames dropped.

    Args:
        source_matte: Person matte of the crops crop_face_track cut
        repaired_matte: Person matte of the redrawn crops
        crops: The redrawn crops, as PIL images
        track: The track record both came from
        grow, soften: The mask's edge, in pixels of the original crop; None is
            the default
    """
    count, size = tracked_crops(track)
    original = _matte_frames(source_matte, SOURCE_MATTE, count, size)
    redrawn = _matte_frames(repaired_matte, REPAIRED_MATTE, len(crops), crops[0].size)
    before = int(track["pad_before"])
    window = slice(before, before + len(track["frames"]))
    # A redraw may come back at another size; the original crop's is the one
    # `grow` and `soften` are measured on
    side = original[0].size
    return person_masks(
        [np.asarray(frame) for frame in original[window]],
        [
            np.asarray(frame if frame.size == side else frame.resize(side))
            for frame in redrawn[window]
        ],
        track_starts(track),
        DEFAULT_GROW if grow is None else grow,
        DEFAULT_SOFTEN if soften is None else soften,
    )


def warn_unmasked(unmasked, wanted):
    """Say how many of the `wanted` frames kept the source because neither
    matte showed a person in them."""
    emit_warning(
        f"{COMMAND}: neither matte shows a person in {unmasked} of the {wanted} "
        "frames to paste, so those keep the source frame"
        + (" and the result is the source picture" if unmasked == wanted else "")
        + " - check that the mattes found the person",
        kind="empty_person_matte",
        command=COMMAND,
        frames=unmasked,
    )
