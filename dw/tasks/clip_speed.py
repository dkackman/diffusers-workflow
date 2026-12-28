"""Play a clip faster, slower or backwards, its soundtrack with it.

`change_speed` keeps the clip's frame rate and changes how many frames it has:
output frame i shows the source frame playing at `i * speed`, so the picture
and the track, stretched by the same factor, stay in step. Slowing down repeats
source frames (or blends neighbours, `in_between: "blend"`); motion that must
look smooth wants `interpolate_frames` first, and `fps` here brings its faster
clip back to the film's rate.

The track keeps its pitch by default (ffmpeg's `atempo`, through PyAV); with
`keep_pitch: false` it drops or rises the way a tape does. Either way it is
fitted to the new picture's length to the sample.

`reverse_video` plays the frames, and by default the track, from the end.
"""

import logging
import math
from fractions import Fraction

import numpy as np
from PIL import Image

from ..dsp import as_channels_samples, layout_name, resample_waveform
from ..media_types import AudioVideo
from ..shots import is_cut_shot, retimed_shots, reversed_shots
from ..task_domains import POSITIVE, check_arguments, frames_to_samples, real_number
from .registry import register_command
from .video_utils import frames_as_pil_list, load_audio_video

logger = logging.getLogger("dw")

SPEED = "change_speed"
REVERSE = "reverse_video"

# Past these the result is not a slow or fast clip any more: a tenth of the
# speed holds each frame for ten, ten times drops nine in ten
SLOWEST, FASTEST = 0.1, 10.0
IN_BETWEEN = ("repeat", "blend")
SOUND = ("reverse", "keep")

# The most one atempo pass changes the speed by, either way; more is chained
# passes. A single pass at 7x aborts the process inside ffmpeg
_ATEMPO_STEP = 2
_CHUNK = 8192
# A track shorter than this is a click: atempo and the resampler both fail on it
_SHORTEST_TRACK = 256


def _read(clip):
    """The clip with its track: a path or URL is read, anything else is as is."""
    return load_audio_video(clip) if isinstance(clip, (str, dict)) else clip


def _track(clip, command):
    """(waveform or None, sample rate) of a clip, refusing a track that cannot
    be placed against its frames."""
    audio = getattr(clip, "audio", None)
    sample_rate = getattr(clip, "sample_rate", None)
    if audio is None or 0 in audio.shape:
        return None, None
    if not sample_rate:
        raise ValueError(f"{command}: the clip has audio with no sample rate")
    return as_channels_samples(audio), sample_rate


def _fitted(waveform, length):
    """The waveform cut, or run on in silence, to `length` samples."""
    waveform = waveform[:, :length]
    return np.pad(waveform, ((0, 0), (0, length - waveform.shape[1])))


def speed_problem(speed):
    """Why a speed is out of range, or None."""
    if SLOWEST <= speed <= FASTEST:
        return None
    return (
        f"{SPEED}: speed {speed} is outside {SLOWEST} to {FASTEST} - 0.5 is half "
        "speed, 2 is double"
    )


def change_speed_errors(arguments):
    """[(argument, message)] for a literal speed out of range."""
    speed = arguments.get("speed")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or speed <= 0:
        return []  # a reference, or the domain's to refuse
    problem = speed_problem(speed)
    return [("speed", problem)] if problem else []


def stretch_keeping_pitch(waveform, sample_rate, speed):
    """The waveform played `speed` times as fast at its own pitch, about
    `samples / speed` long."""
    import av
    from av.filter import Graph

    layout = layout_name(waveform.shape[0])
    graph = Graph()
    chain = [
        graph.add_abuffer(
            format="fltp",
            sample_rate=sample_rate,
            layout=layout,
            time_base=Fraction(1, sample_rate),
        )
    ]
    passes = max(1, math.ceil(abs(math.log(speed, _ATEMPO_STEP)) - 1e-9))
    for _ in range(passes):
        chain.append(graph.add("atempo", f"{speed ** (1 / passes):.9f}"))
    chain.append(graph.add("aformat", "sample_fmts=fltp"))
    chain.append(graph.add("abuffersink"))
    for before, after in zip(chain, chain[1:]):
        before.link_to(after)
    graph.configure()

    source, sink, out = chain[0], chain[-1], []

    def drain():
        while True:
            try:
                out.append(sink.pull().to_ndarray())
            except (av.error.BlockingIOError, av.error.EOFError):
                return

    for start in range(0, waveform.shape[1], _CHUNK):
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(waveform[:, start : start + _CHUNK]),
            format="fltp",
            layout=layout,
        )
        frame.sample_rate = sample_rate
        frame.pts = start
        frame.time_base = Fraction(1, sample_rate)
        source.push(frame)
        drain()
    source.push(None)
    drain()
    if not out:
        return waveform[:, :0]
    return np.concatenate(out, axis=1).astype(np.float32)


def _retimed_track(waveform, sample_rate, speed, keep_pitch, length):
    if speed == 1:
        stretched = waveform
    elif waveform.shape[1] < _SHORTEST_TRACK:
        stretched = waveform[:, :0]
    elif keep_pitch:
        # atempo gives back its last window short, which at a tenth of the speed
        # was 0.2 s of silence at the end: mirror the tail on for it to spend
        tail = min(sample_rate // 10, waveform.shape[1] - 1)
        padded = np.pad(waveform, ((0, 0), (0, tail)), mode="reflect")
        stretched = stretch_keeping_pitch(padded, sample_rate, speed)
    else:
        stretched = resample_waveform(
            waveform, max(1, int(round(sample_rate * speed))), sample_rate
        )
    return _fitted(stretched, length)


def _positions(count, step):
    """Where in the source each output frame falls, in source frames. The nudge
    keeps a position float error left just under a whole frame on that frame."""
    total = max(1, int(round(count / step)))
    return np.minimum(np.arange(total) * step + 1e-6, count - 1)


def change_speed(clip, speed, keep_pitch=True, in_between="repeat", fps=None):
    """Task command: play a clip faster or slower, its soundtrack with it.

    Args:
        clip: The video - a path, URL, asset:/output: reference (read with its
            audio), or an earlier step's video
        speed: How many times as fast: 0.5 is half speed (a clip twice as
            long), 2 is double. From 0.1 to 10
        keep_pitch: Whether voices and music keep their pitch. false lowers it
            with a slow clip and raises it with a fast one, like a tape
        in_between: What a slowed clip shows between two source frames:
            "repeat" holds the earlier one, "blend" mixes the two (never
            across a cut the clip records). For smooth slow motion run
            interpolate_frames first instead, and set fps
        fps: The result's frame rate. Defaults to the clip's own. Give the
            film's rate to bring an interpolated clip back to it

    Returns:
        The clip at its new length as one AudioVideo, its track fitted to the
        same length and its recorded shots moved to match
    """
    speed = real_number(speed, "speed", SPEED, required=True)
    fps = real_number(fps, "fps", SPEED)
    check_arguments(SPEED, speed=speed, fps=fps)
    problem = speed_problem(speed)
    if problem:
        raise ValueError(problem)
    if in_between not in IN_BETWEEN:
        raise ValueError(
            f"{SPEED}: in_between must be one of {IN_BETWEEN}, got {in_between!r}"
        )

    clip = _read(clip)
    frames = frames_as_pil_list(clip)
    if not frames:
        raise ValueError(f"{SPEED}: the clip has no frames")
    source_fps = getattr(clip, "fps", None)
    waveform, sample_rate = _track(clip, SPEED)
    if waveform is not None and not source_fps:
        raise ValueError(f"{SPEED}: the clip has audio and no frame rate to hold it to")
    if fps and not source_fps:
        raise ValueError(f"{SPEED}: 'fps' needs a clip that carries its own frame rate")
    out_fps = fps or source_fps

    step = speed * (source_fps / out_fps if out_fps else 1)
    positions = _positions(len(frames), step)
    indices = positions.astype(int)
    shots = getattr(clip, "shots", None)
    kept = [frames[index] for index in indices]
    if in_between == "blend":
        cuts = {shot["start_frame"] for shot in shots or [] if is_cut_shot(shot)}
        for place, (index, position) in enumerate(zip(indices, positions)):
            part = position - index
            if part < 0.01 or index + 1 >= len(frames) or index + 1 in cuts:
                continue
            kept[place] = Image.blend(frames[index], frames[index + 1], float(part))
    logger.info(f"{SPEED}: {len(frames)} frames at {speed}x is {len(kept)} frames")

    if waveform is not None:
        waveform = _retimed_track(
            waveform,
            sample_rate,
            speed,
            keep_pitch,
            frames_to_samples(len(kept), out_fps, sample_rate),
        )
    return _like(
        clip,
        AudioVideo(
            kept,
            waveform,
            sample_rate,
            fps=out_fps,
            shots=retimed_shots(
                shots, indices, out_fps, sample_rate, _length(waveform)
            ),
        ),
    )


def reverse_video(clip, sound="reverse"):
    """Task command: play a clip backwards.

    Args:
        clip: The video - a path, URL, asset:/output: reference (read with its
            audio), or an earlier step's video
        sound: "reverse" plays the track backwards with the picture, "keep"
            leaves it running forwards under it

    Returns:
        The clip backwards as one AudioVideo, the same length. Its recorded
        shots are in the new order
    """
    if sound not in SOUND:
        raise ValueError(f"{REVERSE}: sound must be one of {SOUND}, got {sound!r}")
    clip = _read(clip)
    frames = frames_as_pil_list(clip)[::-1]
    fps = getattr(clip, "fps", None)
    waveform, sample_rate = _track(clip, REVERSE)
    if waveform is not None and sound == "reverse":
        if fps:
            # The track's end is the picture's end: a track a little longer or
            # shorter than its frames would otherwise start out of step
            length = frames_to_samples(len(frames), fps, sample_rate)
            waveform = _fitted(waveform, length)
        waveform = np.ascontiguousarray(waveform[:, ::-1])
    return _like(
        clip,
        AudioVideo(
            frames,
            waveform,
            sample_rate,
            fps=fps,
            shots=reversed_shots(
                getattr(clip, "shots", None), fps, sample_rate, _length(waveform)
            ),
        ),
    )


def _length(waveform):
    return None if waveform is None else waveform.shape[1]


def _like(clip, result):
    """A clip silent on purpose is still silent on purpose."""
    if getattr(clip, "silent_by_design", False) is True:
        result.silent_by_design = True
    return result


@register_command(
    SPEED,
    cost={"fixed_seconds": 1, "per_input_second": 1.5},
    implementation="dw.tasks.clip_speed.change_speed",
    domains={"speed": POSITIVE, "fps": POSITIVE},
    choices={"in_between": IN_BETWEEN},
    static_check=change_speed_errors,
    media_arguments=("clip",),
)
def _handle_change_speed(task, arguments, previous_pipelines):
    """Play a clip faster or slower, its soundtrack with it"""
    logger.debug("Changing a clip's speed")
    return change_speed(**arguments)


@register_command(
    REVERSE,
    cost={"fixed_seconds": 1, "per_input_second": 0.5},
    implementation="dw.tasks.clip_speed.reverse_video",
    choices={"sound": SOUND},
    media_arguments=("clip",),
)
def _handle_reverse_video(task, arguments, previous_pipelines):
    """Play a clip backwards"""
    logger.debug("Reversing a clip")
    return reverse_video(**arguments)
