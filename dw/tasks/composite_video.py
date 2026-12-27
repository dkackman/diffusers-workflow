"""`composite_video`: a matted clip laid over a new background (#2268).

The other half of `matte_video`: `matte` says how much of each `foreground`
pixel stays, and the rest is `background` (a still, held) or
`background_clip` (a clip, from its start). Two arguments because the catalog
gives an argument one kind of media. No model runs, and nothing relights the
actor.

Clips named as files are read `_CHUNK` frames at a time, so the only whole
clip in memory is the finished one: a list of RGB images, since the steps
that read a result index into its frames.

The rules about how the clips fit each other are
`dw/composite_video_rules.py`'s, shared with validation.
"""

import logging
from itertools import islice

import numpy
from PIL import Image, ImageFilter

from ..composite_video_rules import (
    COMMAND,
    NO_FRAME_RATE,
    SOUND_LEFT_BEHIND,
    background_choice_problems,
    background_clip_problems,
    matte_problems,
    not_a_video,
    still_problem,
)
from ..events import emit_log, emit_warning
from ..media_alternatives import extension_kind, other_argument
from ..media_types import AudioVideo, fit_codec_padding
from ..shots import carried_shots
from ..task_domains import NON_NEGATIVE, check_arguments, real_number, whole_number
from .fit import cut_box, fill_crop, resize_frames
from .registry import register_command
from .video_utils import (
    VideoFileReference,
    frames_as_pil_list,
    frames_of,
    is_video,
    is_video_location,
    local_path_or_video,
)

logger = logging.getLogger("dw")

DEFAULT_SHRINK = 2
DEFAULT_FEATHER = 1
_CHUNK = 16


def _kind(value):
    """ "image" or "video" as an argument's value shows it, else None."""
    if isinstance(value, VideoFileReference) or is_video(value):
        return "video"
    if is_video_location(value):
        return extension_kind(value["location"] if isinstance(value, dict) else value)
    return "image"


def _image(frame):
    """One frame, however the step that made it holds it, as a PIL image."""
    return frames_as_pil_list([frame])[0]


class _Clip:
    """One input clip, its header read and its frames not yet. A file's
    shots are the ones its own run recorded beside it."""

    def __init__(self, value, name):
        if _kind(value) == "image" and is_video_location(value):
            raise ValueError(still_problem(name))
        try:
            self.path, self.video = local_path_or_video(value)
            self._frames = None if self.path else frames_of(self.video)
        except TypeError:
            raise ValueError(not_a_video(name, value))
        self.name = name
        if self.path is None:
            self.count = len(self._frames)
            self.fps = getattr(self.video, "fps", None)
            self.size = _image(self._frames[0]).size if self.count else None
            self.shots = getattr(self.video, "shots", None)
        else:
            from ..media import probe_metadata
            from ..runs import shots_beside

            info = probe_metadata(self.path) or {}
            if info.get("kind") != "video":
                raise ValueError(f"{COMMAND} needs '{name}' as a video, not a sound")
            self.count, self.fps = info["frame_count"], info["fps"]
            self.size = (info["width"], info["height"])
            self.shots = shots_beside(self.path)
        if not self.count:
            raise ValueError(f"{COMMAND}: '{name}' has no frames")
        self.fps = float(self.fps) if self.fps else None

    def frames(self, mode):
        """Its frames in order, as uint8 arrays in a PIL mode."""
        if self.path is None:
            images = (_image(frame) for frame in self._frames)
        else:
            from ..media import iter_rgb_frames

            images = (Image.fromarray(frame) for frame in iter_rgb_frames(self.path))
        return (numpy.asarray(image.convert(mode)) for image in images)

    def sound(self):
        """(waveform, sample rate), or (None, None) for a silent clip."""
        if self.path is None:
            audio = getattr(self.video, "audio", None)
            rate = getattr(self.video, "sample_rate", None)
            return (audio, rate) if audio is not None else (None, None)
        from ..media import NoSoundtrack, decode_soundtrack

        try:
            audio, rate = decode_soundtrack(self.path)
        except NoSoundtrack:
            return None, None
        return fit_codec_padding(audio, self.count, self.fps, rate), rate


def _check_kind(argument, value):
    """Refuse a clip given as the still, or a still given as the clip."""
    other = other_argument(COMMAND, argument, _kind(value))
    if other is not None:
        raise ValueError(f"{COMMAND} was given a '{argument}', and {other}")


def _still(background):
    """The still as a one-frame (1, h, w, 3) uint8 array."""
    from ..argument_media import fetch_image

    if is_video_location(background):
        background = fetch_image(background)
    return numpy.asarray(_image(background).convert("RGB"))[numpy.newaxis]


def _filling(frames, size):
    """uint8 frames scaled to fill `size` and centre-cropped; frames already
    that size are untouched."""
    height, width = frames.shape[1:3]
    if (width, height) == size:
        return frames
    cut = cut_box(frames, fill_crop(width, height, *size))
    scaled = resize_frames(cut.astype(numpy.float32) / 255.0, *size)
    return (scaled * 255.0).round().astype(numpy.uint8)


def refine_matte(matte, shrink, feather):
    """A grey matte pulled in by `shrink` pixels - or grown by them when it is
    negative - then blurred by `feather`; 0 and 0 hand it back as it came."""
    image = Image.fromarray(matte)
    move = ImageFilter.MinFilter if shrink > 0 else ImageFilter.MaxFilter
    # Two 3 px minimums are one 5 px minimum, and the filter's own cost grows
    # with its area. Past the frame's longer side there is nothing left to move
    left = min(abs(shrink), max(image.size))
    while left:
        step = min(left, 2)
        image = image.filter(move(2 * step + 1))
        left -= step
    if feather:
        image = image.filter(ImageFilter.GaussianBlur(feather))
    return numpy.asarray(image)


def _composited(foreground, matte, background, clip, shrink, feather):
    """(the finished frames, whether any of the matte was above black)."""
    actors, mattes = foreground.frames("RGB"), matte.frames("L")
    behind = clip.frames("RGB") if clip else None
    out, visible = [], False
    while True:
        kept = list(islice(actors, _CHUNK))
        weights = list(islice(mattes, _CHUNK))
        if not kept and not weights:
            return out, visible
        # A header can promise more frames than the file decodes to
        problems = matte_problems(
            len(out) + len(kept), None, len(out) + len(weights), None
        )
        if behind:
            under = list(islice(behind, len(kept)))
            problems += background_clip_problems(
                len(out) + len(kept), None, len(out) + len(under), None
            )
        if problems:
            raise ValueError("; ".join(problems))
        if behind:
            background = _filling(numpy.stack(under), foreground.size)
        weights = [refine_matte(weight, shrink, feather) for weight in weights]
        weight = numpy.stack(weights)[..., numpy.newaxis]
        visible = visible or bool(weight.any())
        base = background.astype(numpy.float32)
        blend = base + (numpy.stack(kept) - base) * (weight / numpy.float32(255))
        finished = blend.round().astype(numpy.uint8)
        out.extend(Image.fromarray(frame) for frame in finished)


def composite_video(
    foreground,
    matte,
    background=None,
    background_clip=None,
    shrink=DEFAULT_SHRINK,
    feather=DEFAULT_FEATHER,
):
    """Lay a matted clip over a new background, keeping its pixels and sound.

    Give exactly one of `background` and `background_clip`. The result has
    the foreground's size, frame count, fps and sound. No model runs, and the
    actor keeps the light they were filmed in.

    Args:
        foreground: The actor's clip - a file, or an earlier step's video
        matte: The actor's grey matte, from matte_video: white keeps the
            foreground, black shows the background. It needs the foreground's
            frame count and size
        background: A still to put behind the actor, held for the whole clip.
            Exactly one of background and background_clip is needed. Another
            size is scaled to fill and centre-cropped
        background_clip: A clip to put behind the actor, used from its start:
            the foreground's fps, and at least as long. Exactly one of
            background and background_clip is needed. Another size is scaled
            to fill and centre-cropped
        shrink: Whole pixels to pull the matte's edge in by, which removes
            the old backdrop's rim (0 leaves it)
        feather: Pixels to blur the matte's edge by, after the shrink (0
            leaves it)

    Returns:
        An AudioVideo with the foreground's frame count, size, fps, shots and
        sound; a silent foreground stays silent. Saving re-encodes the sound
        and fits it to the picture's length, as for every clip
    """
    check_arguments(COMMAND, shrink=shrink, feather=feather)
    shrink = whole_number(shrink, "shrink", COMMAND, required=True)
    feather = real_number(feather, "feather", COMMAND, required=True)
    chosen = background_choice_problems(
        {"background": background, "background_clip": background_clip}
    )
    if chosen:
        raise ValueError(chosen[0][1])
    if background is not None:
        _check_kind("background", background)
    else:
        _check_kind("background_clip", background_clip)

    actor = _Clip(foreground, "foreground")
    if actor.fps is None:
        raise ValueError(NO_FRAME_RATE)
    if getattr(actor.video, "sound_left_behind", False):
        raise ValueError(SOUND_LEFT_BEHIND)
    mask = _Clip(matte, "matte")
    problems = matte_problems(actor.count, actor.size, mask.count, mask.size)
    clip = still = None
    if background is not None:
        still = _filling(_still(background), actor.size)
    else:
        clip = _Clip(background_clip, "background_clip")
        problems += background_clip_problems(
            actor.count, actor.fps, clip.count, clip.fps
        )
    if problems:
        raise ValueError("; ".join(problems))

    frames, visible = _composited(actor, mask, still, clip, shrink, feather)
    if not visible:
        emit_warning(
            f"{COMMAND}: the matte is black in every frame after shrink "
            f"{shrink}, so the result is the background alone - check the "
            "matte found the actor, or lower 'shrink'"
        )
    audio, sample_rate = actor.sound()
    emit_log(
        f"{COMMAND}: {len(frames)} frames at {actor.size[0]}x{actor.size[1]} "
        f"over a {'clip' if clip else 'still'}, shrink {shrink}, feather {feather:g}"
    )
    return AudioVideo(
        frames,
        audio,
        sample_rate,
        fps=actor.fps,
        shots=carried_shots(actor),
    )


@register_command(
    COMMAND,
    implementation="dw.tasks.composite_video.composite_video",
    domains={"shrink": NON_NEGATIVE, "feather": NON_NEGATIVE},
    whole_numbers=("shrink",),
    static_check=background_choice_problems,
    media_arguments=("foreground", "matte", "background", "background_clip"),
    still_arguments=("background",),
    media_alternatives={
        "background": {"video": "background_clip"},
        "background_clip": {"image": "background"},
    },
    result_content_type="video/mp4",
    # An estimate from the record's CPU timings (bench/records/composite-video.md):
    # 21 ms a frame at 960x544 and 24 fps, and as much again to decode and encode
    cost={"fixed_seconds": 2, "per_input_second": 1},
)
def _handle_composite_video(task, arguments, previous_pipelines):
    return composite_video(**arguments)
