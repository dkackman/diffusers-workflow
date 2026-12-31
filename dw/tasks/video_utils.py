"""Frame access for videos in any of the shapes results carry them.

A video artifact can be a list of PIL images, a numpy array of frames
(frames, height, width, channels), a torch tensor (frames first, channels
first or last), or an AudioVideo pairing frames with their generated
soundtrack. extract_frame gives tasks and the segment-chaining loop one way
to pull a single frame out of any of them, always as a PIL image.
"""

import logging
import os
import re

import numpy
import torch
from PIL import Image

from ..media import decode_audio_video
from ..media_frames import (
    compose_grid,
    default_columns,
    evenly_spaced_indices,
    frames_at,
    grid_tile,
)

# FrameList lives beside AudioVideo; re-exported here, where it was first
# defined, so `from dw.tasks.video_utils import FrameList` keeps working
from ..media_types import (  # noqa: F401
    AudioVideo,
    FittedVideo,
    FrameList,
    fit_codec_padding,
)
from ..shots import shot_record
from ..task_domains import (
    check_arguments,
    frame_size_error,
    frames_to_samples,
    real_number,
    whole_number,
)
from ..task_problems import (  # noqa: F401
    MAX_STILLS_FPS,
    MAX_STILLS_SECONDS,
    stills_frame_counts,
    stills_aspect_problem,
    stills_memory_problem,
    stills_mixed_size_problem,
    stills_size_problems,
    stills_to_video_problems,
)

logger = logging.getLogger("dw")

# The rate of stills_to_video's silent track. A track of zeros rather than
# none, so the clip scores like a generated shot: the world-audio path of
# assemble-and-score (resample_audio on the joined cut) refuses a video that
# carries no track at all. Mono, which concat_videos tiles up to a stereo
# neighbour's channels
STILLS_SAMPLE_RATE = 48000

# A location that names a scheme is a URL, whatever the scheme
_URL_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


def process_video(video, processor, device, kwargs):
    processor = processor.lower()

    if processor == "get_frame":
        return get_frame(video, kwargs.get("frame_index", 0))

    if processor == "get_last_frame":
        return get_frame(video, -1)

    if processor == "get_first_frame":
        return get_frame(video, 0)

    raise Exception(f"Unknown video processor type: {processor}")


class VideoFileReference:
    """A 'video' argument realized to a file on disk rather than an in-memory
    clip - built by dw/arguments.py's _realize_lazy_frame_arguments so
    get_frame can seek to the one frame it needs instead of decoding the
    whole file (#367), and so an assessment probe streams the file, soundtrack
    and all (#387), and so window_video reads its source a range of frames
    at a time, with the soundtrack decoded on its own (#601, #695). Not a
    public shape: only _realize_lazy_frame_arguments builds one, for a
    task's 'video' argument, and the tasks that take a file-based 'video' -
    get_frame and its kin, the probes, trim_video, find_loop_bed and
    window_video - read it.

    Equal by path and the file's size and modification time as they were when
    it was built, which is what the step cache compares: identity equality made
    every step reading a video file a miss on an unchanged rerun (#2353), and
    the path alone would serve a stale hit for a file replaced under its name."""

    __slots__ = ("path", "stamp")

    def __init__(self, path):
        self.path = path
        try:
            status = os.stat(path)
            self.stamp = (status.st_size, status.st_mtime_ns)
        except OSError:
            self.stamp = None

    def __eq__(self, other):
        if not isinstance(other, VideoFileReference):
            return NotImplemented
        return (self.path, self.stamp) == (other.path, other.stamp)

    def __hash__(self):
        return hash((self.path, self.stamp))


def get_frame(video, frame_index=0):
    """Pull one frame out of a video as a PIL image.

    Args:
        video: List of PIL images, numpy array or torch tensor of frames, an
            AudioVideo, a one-video batch wrapping any of those, or a
            VideoFileReference naming a file this call reads by seeking
            rather than decoding in full
        frame_index: Frame to extract, 0-based; negative indexes count from
            the end (-1 is the last frame). Past either end of the clip
            raises an error naming the clip's frame count

    Returns:
        The frame as a PIL image
    """
    if isinstance(video, VideoFileReference):
        return frames_at(video.path, [f"frame:{frame_index}"])[0]["image"]
    return extract_frame(video, frame_index)


def extract_frame(video, index):
    """Pull one frame out of a video, whatever the video's in-memory shape.

    Args:
        video: List of PIL images, numpy array or torch tensor of frames,
            an AudioVideo, or a one-video batch wrapping any of those
        index: Frame to extract; negative indexes count from the end

    Returns:
        The frame as a PIL image. Frames that already are PIL images are
        returned as-is, not copied.
    """
    return _to_pil(frames_of(video)[index])


def frame_count(video):
    """Number of frames in a video of any supported shape."""
    return len(frames_of(video))


def check_same_frame_size(clips, task_name):
    """Refuse to join clips whose frames disagree in size.

    Args:
        clips: The clips about to be joined, each a PIL frame list or a
            (frames, height, width, channels) array
        task_name: Named in the error

    Joining is frame-by-frame concatenation, which either fails deep in numpy
    or, for a PIL list, produces a film that changes size mid-cut. Naming
    every mismatched size, against the first known one by its real index,
    points at each shot that was rendered differently rather than at the
    join - the same sentence validate gives for sizes it can already probe
    (dw/video_size_errors.py).
    """
    sizes = {}
    for index, clip in enumerate(clips):
        if isinstance(clip, numpy.ndarray):
            sizes[index] = (int(clip.shape[2]), int(clip.shape[1]))
        elif len(clip):
            sizes[index] = tuple(clip[0].size)
    error = frame_size_error(task_name, sizes)
    if error is not None:
        raise ValueError(error)


def frames_as_pil_list(video):
    """The video's frames as a list of PIL images.

    Frames that already are PIL images are carried over by identity; array and
    tensor frames are converted the way extract_frame converts them.
    """
    return [_to_pil(frame) for frame in frames_of(video)]


def frames_as_array(video):
    """The video's frames as one (frames, height, width, channels) uint8 array.

    The shape an argument that takes frames rather than a video wants - LTX-2's
    keyframe conditions and IC-LoRA references, which the workflow hands what an
    earlier step generated. One array is also one artifact, where a list of frames
    would become one artifact per frame and multiply the step that consumed it.

    Frames that already are a channels-last RGB array are converted in a single
    operation; anything else goes through the same per-frame conversion
    extract_frame uses.
    """
    frames = frames_of(video)
    # The source's own rate rides on the array: a bare array carries none, and
    # a later pair_audio or the writer would fall back to 8 fps (#673). The
    # source's shots do not survive - an array has nowhere to hold them
    fps = getattr(video, "fps", None)

    if isinstance(frames, numpy.ndarray) and frames.ndim == 4 and frames.shape[-1] == 3:
        if frames.dtype == numpy.uint8:
            array = frames
        else:
            # Float frames are [0, 1] - diffusers' np output convention
            array = (numpy.clip(frames, 0.0, 1.0) * 255).round().astype(numpy.uint8)
    else:
        array = numpy.stack(
            [numpy.asarray(_to_pil(frame).convert("RGB")) for frame in frames]
        )
    if not fps:
        return array
    return FittedVideo(
        array,
        fps=fps,
        dtype=numpy.uint8,
        # Nor does its sound, which the array says it had. A file's frames
        # arrive already parted from theirs, and say so themselves
        sound_left_behind=getattr(video, "audio", None) is not None
        or getattr(video, "sound_left_behind", False),
    )


def loop_frames(video, num_frames):
    """Task command: a run of exactly `num_frames` frames, made by repeating
    what it is given.

    The video analogue of `loop_audio`, and it exists for the same reason: a
    conditioning input has a length its model was trained to read, and the
    material to hand is usually shorter. LTX-2.5's Ingredients IC-LoRA is
    the live case - the reference is a single still sheet, and the model
    wants it as a static video of at least 121 frames at the output's own
    length, because a shorter reference misses the 121-frame read bucket it
    was trained on.

    A still is repeated; a run of frames laps round from its first frame.
    No crossfade, unlike the audio version: these frames are read as
    reference latents rather than watched, so a visible cut at the lap is
    not a defect and blending two frames of a reference sheet would be.

    Args:
        video: Frames in any shape a result carries, or a still image - but
            the `video` argument loads *video files* by convention (#347), so
            a still on disk has to be passed as
            `{"media_type": "image", "location": "asset:x.png"}` rather than
            a bare path or `asset:`/`output:` reference; a still made earlier
            in the same workflow is `previous_result:<image step>`
        num_frames: How many frames to hand back, one or more

    Returns:
        A (num_frames, height, width, channels) float32 array scaled to
        [0, 1] - diffusers' own np frame convention, and what
        `LTX2ReferenceCondition.frames` and its kin need: a raw ndarray
        reaches `VaeImageProcessor.preprocess` untouched, with no /255
        rescaling applied along the way, so a uint8 [0, 255] array read as
        already-scaled data is 255x too bright (#444). Not for a
        keyframe (`LTX2VideoCondition`): its ndarray path expects uint8
        [0, 255] and refuses a float frame when `crf` is set -
        `frames_as_array` is the shape for that
    """
    num_frames = whole_number(num_frames, "num_frames", "loop_frames", required=True)
    if num_frames < 1:
        raise ValueError(
            f"loop_frames needs 'num_frames' of at least 1, got {num_frames}"
        )

    # A lone still is the Ingredients case, and `frames_of` does not take
    # one - a reference sheet is an image, not a one-frame video
    frames = frames_as_array([video] if _is_frame(video) else video)
    if len(frames) == 0:
        raise ValueError("loop_frames was given no frames to repeat")
    laps = -(-num_frames // len(frames))  # ceiling, so the last lap is trimmed
    looped = numpy.concatenate([frames] * laps, axis=0)[:num_frames]
    return (looped.astype(numpy.float32) / 255.0).clip(0.0, 1.0)


def _stills_durations(durations):
    """`durations` with a numpy array as a list, and an empty list refused"""
    if isinstance(durations, numpy.ndarray):
        durations = durations.tolist()
    if isinstance(durations, (list, tuple)) and not durations:
        raise ValueError(
            "stills_to_video needs 'durations' as a number or a non-empty list"
        )
    return durations


def _stills_seconds(durations, count):
    if isinstance(durations, (list, tuple)):
        return list(durations)
    return [durations] * count


def _stills_target(stills, width, height):
    """The clip's (width, height): the stated size, with every still's aspect
    checked against it, or else the stills' one shared size."""
    width = whole_number(width, "width", "stills_to_video")
    height = whole_number(height, "height", "stills_to_video")
    check_arguments("stills_to_video", width=width, height=height)
    problems = stills_size_problems(width, height)
    if problems:
        raise ValueError(problems[0][1])
    if width is not None:
        for index, still in enumerate(stills, start=1):
            problem = stills_aspect_problem(index, still.size, (width, height))
            if problem:
                raise ValueError(problem)
        return width, height
    problem = stills_mixed_size_problem([still.size for still in stills])
    if problem:
        raise ValueError(problem)
    return stills[0].size


def stills_to_video(images, durations, fps=24, width=None, height=None):
    """Task command: storyboard stills held on screen for a duration each, as
    one silent clip - an animatic.

    The clip carries a silent mono track at STILLS_SAMPLE_RATE, its own
    length, so it joins and scores like any generated shot: `concat_videos`
    and the audio commands that read a video's track (`resample_audio` in
    assemble-and-score) take it, and `pair_audio` lays a score in its place.

    Args:
        images: The stills, in order - PIL images or arrays. As a task
            argument they may also be `{"media_type": "image", "location":
            "asset:x.png"}` dicts or references, read the way
            `ingredients_grid` reads its images. Without a `width` and
            `height` every still must be the same size
        durations: Seconds each still is held - one number for all of them, or
            one per still. Each still gets `max(1, round(seconds * fps))`
            frames, so a duration shorter than a frame still shows
        fps: Frame rate of the clip, up to 120. The clip is at most 600
            seconds long in total
        width: The clip's frame width, given with `height` or not at all,
            even. Given, every still is resized to `width`x`height` with
            Lanczos (stills of different sizes are then fine), and a still
            whose aspect differs from it by more than 1% is refused rather
            than stretched or cropped; the in-memory budget is judged at this
            size. Left out, the clip is the stills' own size
        height: The clip's frame height, given with `width` or not at all,
            even. Given, every still is resized to `width`x`height` with
            Lanczos; see `width`

    Returns:
        An AudioVideo of uint8 (frames, height, width, 3) frames at `fps`,
        with a silent track and one shot record per still
    """
    if isinstance(images, numpy.ndarray) and images.ndim == 4:
        images = list(images)
    elif isinstance(images, (numpy.ndarray, Image.Image)):
        images = [images]
    # Locations and dicts are read by the handler (argument_media imports this
    # module, so it cannot import that back); what arrives here is in memory
    stills = [
        _to_pil(image).convert("RGB") if not isinstance(image, Image.Image) else image
        for image in images or []
    ]
    if not stills:
        raise ValueError("stills_to_video was given no 'images' to hold")
    fps = real_number(fps, "fps", "stills_to_video", required=True)
    durations = _stills_durations(durations)
    problems = stills_to_video_problems(durations, fps, len(stills))
    if durations is None:
        problems.append(("durations", "stills_to_video needs 'durations'"))
    if problems:
        raise ValueError(problems[0][1])
    seconds = _stills_seconds(durations, len(stills))
    width, height = _stills_target(stills, width, height)
    counts = stills_frame_counts(seconds, fps)
    # The rule validate applies when the stills are files (#1199), at the
    # clip's size rather than the stills' own when a size is given (#2065)
    too_big = stills_memory_problem(seconds, fps, width, height)
    if too_big:
        raise ValueError(too_big)
    frames = numpy.empty((sum(counts), height, width, 3), dtype=numpy.uint8)
    shots, start = [], 0
    for index, (still, count) in enumerate(zip(stills, counts), start=1):
        if still.size != (width, height):
            still = still.resize((width, height), Image.LANCZOS)
        frames[start : start + count] = numpy.asarray(still.convert("RGB"))
        shots.append(shot_record(f"still_{index}", start, count, silent_by_design=True))
        start += count
    silence = numpy.zeros(
        (1, frames_to_samples(len(frames), fps, STILLS_SAMPLE_RATE)),
        dtype=numpy.float32,
    )
    clip = AudioVideo(frames, silence, STILLS_SAMPLE_RATE, fps=fps, shots=shots)
    # The zeros are the design (#1161): no near-silent or mono-duplication
    # warning at save time, and the shot records say so for the gallery
    clip.silent_by_design = True
    return clip


def frame_grid(video, count=12, columns=None, tile_width=320, label=True):
    """Task command: tile evenly sampled frames of a video into one contact
    sheet - a preview of a clip's shape without authoring a frames-extraction
    workflow (#245).

    Args:
        video: Frames in any shape a result carries
        count: How many frames to sample, spaced evenly across the clip's
            full duration (including its first and last frame). Clamped to
            the clip's own frame count when the clip is shorter
        columns: Tiles per row. Defaults to a grid biased wide - clips are
            usually landscape - with the last row left-justified when
            `count` is not a perfect multiple of it
        tile_width: Width in pixels of each tile; height follows the source
            frame's aspect ratio
        label: Burn the sampled timestamp (or frame index, when the video
            carries no frame rate) into each tile's corner

    Returns:
        One PIL image, the tiled contact sheet
    """
    count = _positive_int(count, "frame_grid", "count")
    if columns is not None:
        columns = _positive_int(columns, "frame_grid", "columns")
    tile_width = _positive_int(tile_width, "frame_grid", "tile_width")
    if not isinstance(label, bool):
        raise ValueError(f"frame_grid needs 'label' as true or false, got {label!r}")

    total = frame_count(video)
    if total == 0:
        raise ValueError("frame_grid was given a video with no frames")
    count = min(count, total)
    fps = getattr(video, "fps", None)

    indices = evenly_spaced_indices(total, count)
    tiles = [
        grid_tile(extract_frame(video, index), index, fps, tile_width, label)
        for index in indices
    ]

    if columns is None:
        columns = default_columns(len(tiles))
    return compose_grid(tiles, columns)


def _positive_int(value, command, name):
    value = whole_number(value, name, command, required=True)
    if value < 1:
        raise ValueError(f"{command} needs '{name}' of at least 1, got {value}")
    return value


def is_video(value):
    """Whether a value is a run of frames rather than one image.

    An AudioVideo, a 4-dim frame array or tensor, or a list of frames. A
    single PIL image, a 3-dim array (one frame) and anything else is not.
    """
    if isinstance(value, AudioVideo):
        return True
    if isinstance(value, list):
        return len(value) > 0 and all(_is_frame(item) for item in value)
    if isinstance(value, numpy.ndarray) or torch.is_tensor(value):
        return value.ndim == 4 or (value.ndim == 5 and value.shape[0] == 1)
    return False


def frames_of(video):
    """Unwrap containers until an indexable run of frames remains."""
    if isinstance(video, AudioVideo):
        return frames_of(video.frames)

    # A bare still - e.g. a {"media_type": "image", ...} reference fetch_video
    # now loads as a plain PIL image (#443) - is a one-frame video, the same
    # accommodation loop_frames already made for itself with _is_frame
    if isinstance(video, Image.Image):
        return [video]

    if isinstance(video, list):
        # A one-video batch - [[frame, ...]] or [ndarray] - unwraps to the video;
        # a single-frame video - [frame] - is already the frames
        if len(video) == 1 and not _is_frame(video[0]):
            return frames_of(video[0])
        return video

    if isinstance(video, numpy.ndarray):
        if video.ndim == 3:  # a lone frame
            return video[numpy.newaxis, ...]
        if video.ndim == 5 and video.shape[0] == 1:  # a one-video batch
            return video[0]
        return video

    if torch.is_tensor(video):
        tensor = video.detach().cpu()
        if tensor.ndim == 5 and tensor.shape[0] == 1:  # a one-video batch
            tensor = tensor[0]
        if tensor.ndim == 3:  # a lone frame
            tensor = tensor.unsqueeze(0)
        return tensor

    raise TypeError(f"Cannot extract frames from a {type(video).__name__}")


def _is_frame(item):
    """A single image: PIL, or a 3-dim array/tensor (height, width, channels)."""
    if isinstance(item, Image.Image):
        return True
    if isinstance(item, numpy.ndarray) or torch.is_tensor(item):
        return item.ndim == 3
    return False


def _to_pil(frame):
    """Convert one frame to a PIL image; PIL frames pass through untouched."""
    if isinstance(frame, Image.Image):
        return frame

    if torch.is_tensor(frame):
        frame = frame.detach().cpu().float().numpy()

    if isinstance(frame, numpy.ndarray):
        if frame.ndim != 3:
            raise ValueError(f"A frame must have 3 dimensions, got {frame.ndim}")

        # Channels-first (C, H, W) -> channels-last, the layout PIL expects
        if frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
            frame = numpy.moveaxis(frame, 0, -1)

        if frame.dtype != numpy.uint8:
            # Float frames are [0, 1] - diffusers' np output convention
            frame = (numpy.clip(frame, 0.0, 1.0) * 255).round().astype(numpy.uint8)

        if frame.shape[-1] == 1:  # grayscale
            frame = frame[..., 0]

        return Image.fromarray(frame)

    raise TypeError(f"Cannot convert a {type(frame).__name__} to an image")


def load_audio_video(location, base_dir=None):
    """Load a video file - frames and the audio muxed with them - as an AudioVideo.

    `load_video` reads frames only, so a file written by an earlier run comes
    back silent. Reading both streams here is what lets a step join videos that
    are already on disk - the shots of an earlier run picked back up by name -
    without dropping the audio those runs generated alongside them.

    Args:
        location: Local path, or an http(s) URL, of a video file, or a
            {"location": ...} dict wrapping either - the same idiom
            `get_last_frame(video=...)` and a pipeline's `image` argument
            already accept (#510)
        base_dir: Directory a relative path is resolved against

    Returns:
        An AudioVideo holding the frames as PIL images and, when the file
        carries an audio stream, its waveform as a (channels, samples) float32
        array with the stream's sample rate. A local file also carries the
        shots its own run manifest recorded for it (`shots_beside`), so a
        join of a file that is itself an earlier join's output can see the
        seams inside it (#399); a URL carries none.
    """
    from ..outbound import safe_get

    if isinstance(location, dict):
        location = location["location"]

    if _URL_SCHEME.match(location):
        import io

        # Any other scheme - ftp:, file:, data: - is refused here rather than
        # falling through to be read as a relative path that happens to
        # contain a colon. An http(s) one still has to name a host outside
        # this deployment (dw/locations.py), and so does every redirect
        logger.debug(f"Downloading video from {location}")
        response = safe_get(location, "a video argument", timeout=300)
        handle = io.BytesIO(response.content)
        return _decode_audio_video(handle)

    validated_path = local_video_path(location, base_dir)
    logger.debug(f"Reading video from {validated_path}")
    video = _decode_audio_video(validated_path)
    from ..runs import shots_beside

    video.shots = shots_beside(validated_path)
    return video


def local_video_path(location, base_dir=None):
    """The validated local path a video location names, or None for a URL -
    the check `load_audio_video` makes before it reads a file, for a caller
    that reads the file some other way (join_windows' source, #695)."""
    from ..security import ALLOWED_VIDEO_EXTENSIONS, validate_file_extension
    from ..locations import validate_media_path

    if isinstance(location, dict):
        location = location["location"]
    if _URL_SCHEME.match(location):
        return None
    validated_path = validate_media_path(location, base_dir, "a video argument")
    validate_file_extension(validated_path, ALLOWED_VIDEO_EXTENSIONS)
    return validated_path


def local_path_or_video(source):
    """`(path, source)` for a take a caller reads its own way: the local file
    a VideoFileReference or a local video location names, with `source` as
    given, or None and the video loaded (`load_audio_video`) for a URL, or
    None and `source` as given for frames already in memory (join_windows'
    source and encode_h3_latents' take, #695)."""
    if isinstance(source, VideoFileReference):
        return source.path, source
    if is_video_location(source):
        path = local_video_path(source)
        if path is None:
            return None, load_audio_video(source)
        return path, source
    return None, source


def is_video_location(value):
    """Whether value is something load_audio_video can load: a path/URL
    string, or a {"location": ...} dict wrapping one - the form validation
    lets through unresolved inside a list argument (#510), since arguments.py's
    key conventions only fire for a scalar 'video' argument, never a list entry."""
    return isinstance(value, str) or (isinstance(value, dict) and "location" in value)


def _decode_audio_video(handle):
    """Decode a path or file object's video and audio streams in one pass."""
    frames, audio, sample_rate, frame_rate = decode_audio_video(handle)
    if audio is not None and frame_rate:
        audio = fit_codec_padding(audio, len(frames), frame_rate, sample_rate)
    logger.debug(
        f"Decoded {len(frames)} frames and "
        f"{audio.shape[1] if audio is not None else 0} audio samples"
    )
    # The file's own rate travels with it: a step that joins videos read
    # from disk knows what to write them back at without being told (#84).
    # A file carries no shots - the manifest that recorded them is the run's,
    # not the file's
    return AudioVideo(
        frames, audio, sample_rate if audio is not None else None, fps=frame_rate
    )
