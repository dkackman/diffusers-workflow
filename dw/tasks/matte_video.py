"""`matte_video`: BEN3's grey matte of a clip, one frame at a time (#2052).

`remove_background` cuts the subject out of one still (`background_remover`).
A clip is a different product: the matte itself, white subject on black, as
an "L" `video/mp4` at the source's size, frame count and fps - the shape
`ltx2/alpha-matte` and `track_people`'s masks already write, so it needs no
new content type or writer. `composite_video` lays the source over a new
background with it, and an editor reads it as the source's luma matte.

It reuses Stage A's BEN3 session and preprocessing (`ben3_session`,
`ben3_alpha`) one frame at a time. A file source is streamed
(`iter_rgb_frames`), so a long clip holds its L mattes - a third of the RGB
frames, never every RGBA cutout. An earlier step's clip arrives in memory
already and is walked frame by frame the same way.

BEN3 only, with no `model_name`: RMBG-2.0 is non-commercial and the record
(`bench/records/matting.md`) measured BEN3 as the better matte on a clip.
"""

import logging

from PIL import Image

from ..media_types import AudioVideo
from . import background_remover
from .registry import register_command
from .video_utils import VideoFileReference, frames_as_pil_list, is_video

logger = logging.getLogger("dw")

COMMAND = "matte_video"


def required_weights(arguments):
    """BEN3's one ONNX file, for the plan (dw/tasks/weights.py)."""
    return background_remover.required_weights({"model_name": background_remover.BEN3})


def license_terms(arguments=None):
    """BEN3's terms, for `plan.licenses`."""
    return background_remover.BEN3_LICENSE


def _frames_and_fps(video):
    """(an iterable of PIL frames, fps) for a file or an earlier step's
    clip. A file is decoded a frame at a time."""
    if isinstance(video, VideoFileReference):
        # Validated and confined by dw/arguments.py, which built it
        from ..media import container_fps, iter_rgb_frames

        frames = iter_rgb_frames(video.path)
        return (Image.fromarray(frame) for frame in frames), container_fps(video.path)
    if not is_video(video):
        raise ValueError(
            f"{COMMAND} takes a video, and was given "
            f"{type(video).__name__} - use remove_background for a still"
        )
    fps = getattr(video, "fps", None)
    return frames_as_pil_list(video), fps


def matte_video(video, device=None):
    """Task command: BEN3's grey matte of every frame of a clip.

    Args:
        video: The clip - a path, an asset:/output: reference, or an earlier
            step's video
        device: The accelerator BEN3 runs on (onnxruntime: CUDA, else CPU)

    Returns:
        An AudioVideo of "L" frames at the source's size, frame count and
        fps, with no soundtrack: white is the subject, black the background
    """
    frames, fps = _frames_and_fps(video)
    session = background_remover.ben3_session(device, COMMAND)
    background_remover.report_provider(session, device, COMMAND)
    mattes = [background_remover.ben3_alpha(session, frame) for frame in frames]
    if not mattes:
        raise ValueError(f"{COMMAND}: the clip has no frames")
    logger.debug(f"{COMMAND}: {len(mattes)} frames at {fps} fps")
    return AudioVideo(mattes, None, None, fps=fps)


@register_command(
    COMMAND,
    implementation="dw.tasks.matte_video.matte_video",
    consumes_device=True,
    required_weights="dw.tasks.matte_video.required_weights",
    license_terms="dw.tasks.matte_video.license_terms",
    result_content_type="video/mp4",
    media_alternatives={"video": {"image": "remove_background"}},
)
def _handle_matte_video(task, arguments, previous_pipelines):
    device = task.device_for(arguments)
    return matte_video(arguments.pop("video"), device=device)
