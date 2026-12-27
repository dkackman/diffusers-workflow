"""Move the framing of a finished clip: a punch-in and a camera shake.

Both cut a window out of each frame and resize it to the frame's own size, so
the clip's size, length, sound and shots stay as they were. The window is
placed in fractions of a pixel (Pillow's `resize(box=...)`), so a slow push
does not step.

`punch_in` holds a tighter framing, or travels to one over `ramp_frames`.
`shake_video` jitters the framing, for the whole clip or as a decaying jolt at
each frame `hits` names, and zooms in by just the shake's reach at that moment
so no edge shows.
"""

import logging
import math

import numpy as np
from PIL import Image

from ..events import emit_log
from ..task_domains import (
    AT_LEAST_ONE,
    NON_NEGATIVE,
    POSITIVE,
    SEED,
    UNIT,
    as_number,
    check_arguments,
    number_problem,
    real_number,
    whole_number,
)
from .image_ops import per_frame
from .registry import register_command
from .video_utils import frame_count, is_video, load_audio_video

logger = logging.getLogger("dw")

PUNCH = "punch_in"
SHAKE = "shake_video"

# A shake that moves the picture by more than this share of its width needs a
# window under 60% of the frame, which is a zoom and not a shake
MOST_SHAKE = 0.2
# How many waves of different rates a shake sums, so it does not read as a wobble
_WAVES = 5


def _read(clip, command):
    clip = load_audio_video(clip) if isinstance(clip, (str, dict)) else clip
    if not is_video(clip):
        raise ValueError(
            f"{command} needs 'clip' as a video, got {type(clip).__name__}"
        )
    return clip


def _window(frame, zoom, center_x, center_y):
    """`frame` seen through a window 1/zoom its size centred at a fraction of
    the picture, moved inside the picture where it would leave it."""
    if zoom <= 1:
        return frame
    width, height = frame.size
    wide, tall = width / zoom, height / zoom
    left = min(max(center_x * width - wide / 2, 0), width - wide)
    top = min(max(center_y * height - tall / 2, 0), height - tall)
    box = (left, top, min(left + wide, width), min(top + tall, height))
    return frame.resize((width, height), Image.LANCZOS, box=box)


def _framing(zoom, center_x, center_y):
    """(zoom, x, y) with the centre as near as a window that size can get, so
    a move between two framings travels only through places it can show."""
    reach = 0.5 / zoom
    centres = np.clip([center_x, center_y], reach, 1 - reach)
    return np.array([zoom, *centres], dtype=float)


def _eased(share):
    """A 0..1 share of a move, slow at both ends."""
    return share * share * (3 - 2 * share)


def punch_in(
    clip,
    zoom,
    center_x=0.5,
    center_y=0.5,
    start_frame=0,
    num_frames=None,
    ramp_frames=0,
    from_zoom=1.0,
    from_center_x=None,
    from_center_y=None,
):
    """Task command: punch in on part of a clip, or push in to it.

    Args:
        clip: The video - a path, URL, asset:/output: reference (read with its
            audio), or an earlier step's video
        zoom: How much closer: 1.8 shows 1/1.8 (56%) of the picture's width
            and height, at the clip's own size. 1 is the whole frame
        center_x: Where the framing is centred across the picture, 0 (left)
            to 1 (right). A window that would leave the picture is moved
            inside it
        center_y: The same down the picture, 0 (top) to 1 (bottom)
        start_frame: The first frame it applies to, from 0
        num_frames: How many frames it lasts, the move included; the clip then
            goes back to its own framing. Omitted, it runs to the clip's end
        ramp_frames: Frames the move takes to arrive. 0 is a hard punch-in,
            already there on start_frame. A ramp the length of the clip is a
            slow push
        from_zoom: The zoom a ramp starts from, 1 (the whole frame) by
            default. Larger than zoom pulls out
        from_center_x: Where a ramp starts across the picture. Defaults to
            center_x, as near as from_zoom lets the framing get to it
        from_center_y: The same down the picture

    Returns:
        The clip reframed, at its own size and length, its sound and recorded
        shots untouched
    """
    given = {
        "zoom": real_number(zoom, "zoom", PUNCH, required=True),
        "center_x": real_number(center_x, "center_x", PUNCH, required=True),
        "center_y": real_number(center_y, "center_y", PUNCH, required=True),
        "start_frame": whole_number(start_frame, "start_frame", PUNCH, required=True),
        "num_frames": whole_number(num_frames, "num_frames", PUNCH),
        "ramp_frames": whole_number(ramp_frames, "ramp_frames", PUNCH, required=True),
        "from_zoom": real_number(from_zoom, "from_zoom", PUNCH, required=True),
        "from_center_x": real_number(from_center_x, "from_center_x", PUNCH),
        "from_center_y": real_number(from_center_y, "from_center_y", PUNCH),
    }
    check_arguments(PUNCH, **given)
    first, ramp = given["start_frame"], given["ramp_frames"]
    clip = _read(clip, PUNCH)
    total = frame_count(clip)
    if first >= total:
        raise ValueError(
            f"{PUNCH}: start_frame {first} is past the clip's {total} frames"
        )
    last = total if given["num_frames"] is None else first + given["num_frames"]
    there = _framing(given["zoom"], given["center_x"], given["center_y"])
    begin = _framing(
        given["from_zoom"],
        given["center_x"] if from_center_x is None else given["from_center_x"],
        given["center_y"] if from_center_y is None else given["from_center_y"],
    )

    def reframe(frame, index):
        if not first <= index < last:
            return frame
        # The ramp's last frame is the arrival, so a ramp the clip's length ends there
        share = 1.0 if ramp <= 1 else min(1.0, (index - first) / (ramp - 1))
        framing = begin + (there - begin) * _eased(share)
        return _window(frame, *(float(value) for value in framing))

    logger.info(f"{PUNCH}: {zoom}x over frames {first}..{min(last, total) - 1}")
    return per_frame(clip, reframe, indexed=True)


def _wander(rng, count, rate, fps):
    """(count, 2) offsets in -1..1: a few waves about `rate` a second, with
    their own phases, so x and y never move together."""
    seconds = np.arange(count) / fps
    offsets = np.zeros((count, 2))
    for axis in (0, 1):
        for speed, phase in zip(
            rng.uniform(0.5, 1.5, _WAVES) * rate, rng.uniform(0, 2 * np.pi, _WAVES)
        ):
            offsets[:, axis] += np.sin(2 * np.pi * speed * seconds + phase)
    return offsets / _WAVES


def _strength(count, hits, decay_frames):
    """How hard each frame shakes, 0..1: always 1 with no hits, else a jolt at
    each hit that has died away `decay_frames` later."""
    if not hits:
        return np.ones(count)
    frames = np.arange(count)
    strength = np.zeros(count)
    for hit in hits:
        since = (frames - hit) / decay_frames
        jolt = np.where((since >= 0) & (since < 1), (1 - since) ** 2, 0.0)
        strength = np.maximum(strength, jolt)
    return strength


def _hits_problem(hits):
    """Why a hits list is not a list of frame numbers, or None. A numeric
    string is one, as every task number is ("41,77" on a command line), and a
    reference in the list is resolved before the run."""
    if isinstance(hits, (list, tuple)) and all(
        hit is not None
        and number_problem(hit, "hits", SHAKE, whole=True) is None
        and (as_number(hit) is None or as_number(hit) >= 0)
        for hit in hits
    ):
        return None
    return f"{SHAKE}: hits must be a list of frame numbers from 0, got {hits!r}"


def shake_problem(amount):
    """Why a shake is too large, or None."""
    if amount <= MOST_SHAKE:
        return None
    return (
        f"{SHAKE}: amount {amount} is over {MOST_SHAKE} - it is a share of the "
        "picture's size, and 0.01 to 0.04 already reads as a jolt"
    )


def shake_video_errors(arguments):
    """[(argument, message)] for a literal amount or hits list a run refuses."""
    errors = []
    amount, hits = arguments.get("amount"), arguments.get("hits")
    if isinstance(amount, (int, float)) and not isinstance(amount, bool):
        problem = shake_problem(amount)
        if problem:
            errors.append(("amount", problem))
    if isinstance(hits, list):
        problem = _hits_problem(hits)
        if problem:
            errors.append(("hits", problem))
    return errors


def shake_video(
    clip, amount=0.02, hits=None, decay_frames=12, rate=8.0, fps=None, seed=None
):
    """Task command: shake the camera on a finished clip, throughout or at impacts.

    Args:
        clip: The video - a path, URL, asset:/output: reference (read with its
            audio), or an earlier step's video
        amount: How far the picture moves at most, as a share of its width and
            height: 0.005 is a handheld feel, 0.02 a jolt, 0.04 a heavy blow.
            Up to 0.2. The clip is zoomed in by the same reach while it shakes,
            so no edge shows
        hits: The frames an impact lands on, from 0. Each jolts at full
            amount and dies away; between them the clip is untouched.
            Omitted, the whole clip shakes
        decay_frames: How many frames each hit takes to die away
        rate: About how many times a second the picture swings
        fps: The clip's frame rate, for `rate`. Defaults to the one the clip
            carries
        seed: The shake's seed. The same seed repeats the same shake

    Returns:
        The clip shaken, at its own size and length, its sound and recorded
        shots untouched
    """
    amount = real_number(amount, "amount", SHAKE, required=True)
    decay_frames = whole_number(decay_frames, "decay_frames", SHAKE, required=True)
    rate = real_number(rate, "rate", SHAKE, required=True)
    fps = real_number(fps, "fps", SHAKE)
    check_arguments(
        SHAKE, amount=amount, decay_frames=decay_frames, rate=rate, fps=fps, seed=seed
    )
    hits = [] if hits is None else hits
    problem = shake_problem(amount) or _hits_problem(hits)
    if problem:
        raise ValueError(problem)
    hits = [whole_number(hit, "hits", SHAKE, required=True) for hit in hits]
    clip = _read(clip, SHAKE)
    fps = fps or getattr(clip, "fps", None)
    if not fps:
        raise ValueError(f"{SHAKE} needs 'fps' - the clip carries no frame rate")
    total = frame_count(clip)
    late = [hit for hit in hits if hit >= total]
    if late:
        raise ValueError(f"{SHAKE}: hits {late} are past the clip's {total} frames")

    rng = np.random.default_rng(None if seed is None else int(seed))
    strength = _strength(total, hits, decay_frames) * amount
    offsets = _wander(rng, total, rate, fps) * strength[:, np.newaxis]
    for hit in hits:
        # The impact itself is the largest move, whatever the waves were doing
        push = rng.uniform(0, 2 * math.pi)
        offsets[hit] = np.array([math.cos(push), math.sin(push)]) * strength[hit]

    def jolt(frame, index):
        zoom = 1 / (1 - 2 * strength[index])
        x, y = offsets[index]
        return _window(frame, float(zoom), 0.5 + float(x), 0.5 + float(y))

    return per_frame(clip, jolt, indexed=True)


@register_command(
    PUNCH,
    cost={"fixed_seconds": 1, "per_input_second": 0.7},
    implementation="dw.tasks.clip_moves.punch_in",
    domains={
        "zoom": AT_LEAST_ONE,
        "center_x": UNIT,
        "center_y": UNIT,
        "start_frame": NON_NEGATIVE,
        "num_frames": POSITIVE,
        "ramp_frames": NON_NEGATIVE,
        "from_zoom": AT_LEAST_ONE,
        "from_center_x": UNIT,
        "from_center_y": UNIT,
    },
    whole_numbers=("start_frame", "num_frames", "ramp_frames"),
    media_arguments=("clip",),
)
def _handle_punch_in(task, arguments, previous_pipelines):
    """Punch in on part of a clip, or push in to it"""
    logger.debug("Punching in on a clip")
    return punch_in(**arguments)


@register_command(
    SHAKE,
    cost={"fixed_seconds": 1, "per_input_second": 0.7},
    implementation="dw.tasks.clip_moves.shake_video",
    domains={
        "amount": NON_NEGATIVE,
        "decay_frames": POSITIVE,
        "rate": POSITIVE,
        "fps": POSITIVE,
        "seed": SEED,
    },
    whole_numbers=("decay_frames",),
    static_check=shake_video_errors,
    parameter_descriptions={
        "seed": (
            "The shake's seed. Defaults to the workflow's or step's seed, "
            "which a run always has (a random one when the workflow names "
            "none, recorded in the manifest), so a rerun repeats the shake."
        ),
    },
    media_arguments=("clip",),
)
def _handle_shake_video(task, arguments, previous_pipelines):
    """Shake the camera on a finished clip, reproducibly from a seed"""
    logger.debug("Shaking a clip")
    seed = task.seed_for(arguments)
    emit_log(f"{SHAKE}: seed {seed}", command=SHAKE, seed=seed)
    return shake_video(seed=seed, **arguments)
