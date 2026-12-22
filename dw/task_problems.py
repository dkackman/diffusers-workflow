"""The cross-argument rules of the task families that need more than a domain.

A domain (dw/task_domains.py) is one number against one range. What lives here
is everything a single range cannot say: crop_face_track's crop size on the
video model's frame grid, gate_zero above gate_full; analyze_beats' tempo range
and anchors that are one kind and in time order; plan_cuts' transcript shape
and render grid; analyze_face_drift's threshold and sample count;
analyze_phrases' `centre` as a real boolean; apply_lut's one-of-two source and its palette; check_script's
`lines` and `shots`; ingredients_grid's choices and image count; export_timeline's
stored-file arguments. Each family's
`*_problems` function is the rule, and both sides call it - its `*_errors`
static check (registered as the command's `static_check`, run by
`task_argument_errors` at validate) for the literal values a workflow carries,
and the task itself at run time for the values it was actually handed - so a
value is refused at both or at neither, in the same words (#692).

They were split out of task_domains.py when it passed the architecture
ratchet's size ceiling (#790). The direction is one way: these rules read the
generic helpers there (`as_number`, `choice_errors`), and task_domains never
imports this module - `task_argument_errors` reaches a rule only through the
registry's `static_check` table - so the `import_cycles` ratchet stays at 0.
The media-timing rules (window, slice, fit, dissolve, frame size, select) stay
in task_domains.py, beside the comment that explains why they have one home.
"""

import re

from .references import DEFERRED, GATHER, PREVIOUS_RESULT, is_ref
from .script_lines import parse_lines, parse_shots, shot_names_error
from .task_domains import (
    as_number,
    choice_errors,
    fit_record_problem,
    number_problem,
    source_fps_problems,
    whole_box,
)

# ingredients_grid's literal choices, read by its registration and by
# ingredients_grid_errors below, and its default image cap
INGREDIENTS_LAYOUTS = ("auto", "rows", "panels")
INGREDIENTS_FITS = ("contain", "cover")
INGREDIENTS_DEFAULT_MAX_IMAGES = 12


def ingredients_background(background):
    """The RGB tuple for an ingredients_grid `background`, or ValueError worded
    as the command's refusal. The one parse, shared by the static check and
    the run."""
    from PIL import ImageColor

    try:
        return ImageColor.getrgb(background)
    except (ValueError, AttributeError):
        raise ValueError(
            "ingredients_grid needs 'background' as a colour name or "
            f"#hex, got {background!r}"
        )


def ingredients_grid_errors(arguments):
    """[(argument, message)] for the ingredients_grid rules a literal
    workflow can break before it runs: a bad `layout`/`fit`/`background`, and
    a literal `images` list longer than a literal `max_images`."""
    errors = choice_errors("ingredients_grid", arguments)
    background = arguments.get("background")
    if isinstance(background, str) and not is_ref(DEFERRED, background):
        try:
            ingredients_background(background)
        except ValueError as error:
            errors.append(("background", str(error)))
    images = arguments.get("images")
    limit = arguments.get("max_images", INGREDIENTS_DEFAULT_MAX_IMAGES)
    if isinstance(images, list) and not any(is_ref(GATHER, item) for item in images):
        number = as_number(limit)
        if number is not None and number > 0 and len(images) > number:
            errors.append(
                (
                    "images",
                    f"ingredients_grid was given {len(images)} images but "
                    f"'max_images' is {limit} - raise it, or pass fewer images",
                )
            )
    return errors


# stills_to_video's ceilings, read by the command and by its static check. The
# seconds and frame caps bound the length of the clip; they do not bound its
# memory, which also depends on the stills' size. The clip is held as uint8
# frames, so a clip over MAX_STILLS_BYTES is refused before it allocates -
# by the command, and at validate when every still is a file whose header
# gives its size (stills_memory_problem, dw/video_size_errors.py)
MAX_STILLS_FPS = 120
MAX_STILLS_SECONDS = 600
MAX_STILLS_FRAMES = 36000
MAX_STILLS_BYTES = 4 * 1024**3


def stills_frame_counts(seconds, fps):
    """The frames each still is held for: `max(1, round(seconds * fps))`."""
    return [max(1, round(float(s) * fps)) for s in seconds]


def stills_memory_problem(seconds, fps, width, height):
    """The refusal for stills held `seconds` each at `fps` and `width`x`height`
    whose uint8 frames pass MAX_STILLS_BYTES, or None when they fit.

    Names the budget, what the clip would take, and the fix: the highest
    whole `fps` these durations fit at (a board holds still, so a low rate
    loses nothing), smaller stills, or a split into parts joined afterwards.
    """
    frame_bytes = width * height * 3
    frames = sum(stills_frame_counts(seconds, fps))
    needed = frames * frame_bytes
    if needed <= MAX_STILLS_BYTES:
        return None
    budget_frames = MAX_STILLS_BYTES // frame_bytes
    fitting = next(
        (
            rate
            for rate in range(int(fps), 0, -1)
            if sum(stills_frame_counts(seconds, rate)) <= budget_frames
        ),
        None,
    )
    lower = (
        f"lower 'fps' to {fitting} or below (a board holds still), "
        if fitting is not None and fitting < fps
        else ""
    )
    return (
        f"stills_to_video would hold {frames} frames of {width}x{height} "
        f"({needed / 1024**3:.1f} GiB), over the {MAX_STILLS_BYTES / 1024**3:g} "
        f"GiB in-memory frame budget, which holds {budget_frames} frames at "
        f"that size ({int(budget_frames // fps)} s at {fps:g} fps) - {lower}use "
        "smaller images, or split the stills into parts that fit and join the "
        "clips with concat_videos"
    )


def stills_to_video_problems(durations, fps, count=None):
    """[(argument, message)] for the stills_to_video rules past a domain: `fps`
    in 1..MAX_STILLS_FPS, every duration above zero, one duration per still
    when both are known, and a total of at most MAX_STILLS_SECONDS. Values
    that are references, or not yet known, are the run's to check."""
    problems = []
    rate = as_number(fps)
    if rate is not None and not 0 < rate <= MAX_STILLS_FPS:
        problems.append(
            (
                "fps",
                f"stills_to_video needs 'fps' above 0 and at most "
                f"{MAX_STILLS_FPS}, got {fps}",
            )
        )
    if durations is None or is_ref(DEFERRED, durations):
        return problems
    many = isinstance(durations, (list, tuple))
    items = list(durations) if many else [durations]
    if any(is_ref(DEFERRED, item) or is_ref(GATHER, item) for item in items):
        return problems
    numbers = []
    for item in items:
        number = as_number(item)
        if number is None or number <= 0:
            problems.append(
                (
                    "durations",
                    f"stills_to_video needs every one of 'durations' as a "
                    f"number of seconds above 0, got {item!r}",
                )
            )
            return problems
        numbers.append(number)
    if many and count is not None and len(numbers) != count:
        problems.append(
            (
                "durations",
                f"stills_to_video was given {count} images but {len(numbers)} "
                "'durations' - give one duration per image, or a single number "
                "for all of them",
            )
        )
        return problems
    total = sum(numbers) * (count if not many and count else 1)
    if total > MAX_STILLS_SECONDS:
        problems.append(
            (
                "durations",
                f"stills_to_video makes a clip of {total:g} seconds, over the "
                f"{MAX_STILLS_SECONDS} second limit - shorten the durations",
            )
        )
    rate = as_number(fps)
    if rate is not None and 0 < rate <= MAX_STILLS_FPS:
        frames = sum(max(1, round(n * rate)) for n in numbers)
        if not many and count:
            frames *= count
        if frames > MAX_STILLS_FRAMES:
            problems.append(
                (
                    "durations",
                    f"stills_to_video makes {frames} frames, over the "
                    f"{MAX_STILLS_FRAMES} frame limit - shorten the "
                    "'durations' or lower 'fps' (each still takes at least "
                    "one frame)",
                )
            )
    return problems


def stills_size_problems(width, height):
    """[(argument, message)] for stills_to_video's optional target size:
    `width` and `height` both or neither, and each even (H.264 needs a frame
    of even sides). A reference counts as given; its value is the run's to
    check. Whole and positive are the registered domain's."""
    given = {
        name: value is not None
        for name, value in (("width", width), ("height", height))
    }
    if given["width"] != given["height"]:
        missing = "height" if given["width"] else "width"
        other = "width" if given["width"] else "height"
        return [
            (
                missing,
                f"stills_to_video needs 'width' and 'height' together, got "
                f"'{other}' without '{missing}' - give both to resize the "
                "stills, or neither to keep their own size",
            )
        ]
    problems = []
    for name, value in (("width", width), ("height", height)):
        number = as_number(value)
        if number is not None and number.is_integer() and int(number) % 2:
            problems.append(
                (
                    name,
                    f"stills_to_video needs an even '{name}' (H.264 frames have "
                    f"even sides), got {value!r}",
                )
            )
    return problems


# How far a still's aspect may sit from the target size's before
# stills_to_video refuses it rather than resize it: 1% covers multiple-of-32
# rounding (1920x1088 against 1920x1080 is 0.7%), and anything further would
# be a silent stretch of the board's framing (#2065, Q3)
STILLS_ASPECT_TOLERANCE = 0.01


def stills_aspect_problem(index, size, target):
    """The refusal for still `index` (1-based) of `size` (width, height) whose
    aspect differs from `target`'s by more than STILLS_ASPECT_TOLERANCE, or
    None when a resize to `target` keeps its framing."""
    (width, height), (target_width, target_height) = size, target
    ratio = (width / height) / (target_width / target_height)
    if abs(ratio - 1) <= STILLS_ASPECT_TOLERANCE:
        return None
    return (
        f"stills_to_video: image {index} is {width}x{height}, whose aspect "
        f"differs from the target {target_width}x{target_height} by more than "
        f"{STILLS_ASPECT_TOLERANCE:.0%} - a resize would stretch the board, so "
        "crop it to the target's aspect first, or give a 'width' and 'height' "
        "of its own aspect"
    )


def stills_mixed_size_problem(sizes):
    """The refusal for stills of more than one (width, height) in `sizes` when
    no target size is given, or None when they share one."""
    first = sizes[0]
    other = next((size for size in sizes if size != first), None)
    if other is None:
        return None
    return (
        f"stills_to_video: 'images' must all be one size: got "
        f"{first[0]}x{first[1]} and {other[0]}x{other[1]} - give a "
        "'width' and 'height' to resize them to one, or resize them to "
        "match first"
    )


def stills_to_video_errors(arguments):
    """The stills_to_video rules a literal workflow can break before it runs"""
    images = arguments.get("images")
    count = None
    if isinstance(images, list) and not any(is_ref(GATHER, item) for item in images):
        count = len(images)
    return stills_to_video_problems(
        arguments.get("durations"), arguments.get("fps", 24), count
    ) + stills_size_problems(arguments.get("width"), arguments.get("height"))


# analyze_face_drift's two settings: a cosine similarity is -1..1, and the
# frames read from each shot are a whole number up to FACE_DRIFT_MAX_SAMPLES
FACE_DRIFT_MAX_SAMPLES = 64


def face_drift_problems(threshold=None, samples_per_shot=None):
    """[(argument, message)] for the analyze_face_drift rules these values
    break. A value that is None, a reference or not a number is skipped - the
    domain check owns that complaint."""
    problems = []
    cosine = as_number(threshold)
    if cosine is not None and not -1.0 <= cosine <= 1.0:
        problems.append(
            (
                "threshold",
                "analyze_face_drift: threshold must be a cosine similarity "
                f"from -1 to 1, not {threshold}",
            )
        )
    samples = as_number(samples_per_shot)
    if samples is not None and (
        samples != int(samples) or not 1 <= samples <= FACE_DRIFT_MAX_SAMPLES
    ):
        problems.append(
            (
                "samples_per_shot",
                "analyze_face_drift: samples_per_shot must be a whole number "
                f"from 1 to {FACE_DRIFT_MAX_SAMPLES}, not {samples_per_shot}",
            )
        )
    return problems


def face_drift_errors(arguments):
    """The analyze_face_drift rules a literal workflow can break before it
    runs"""
    return face_drift_problems(
        arguments.get("threshold"), arguments.get("samples_per_shot")
    )


# crop_face_track's rules past a plain domain. The crop feeds a video model
# whose frame size and count move on a grid the workflow declares (modulus,
# remainder and multiple; the defaults are LTX's 8n+1 and 32 pixels), the
# padding is a multiple of the face's own size added on each side, and the gate
# is a ramp from gate_full to gate_zero, so the two must be in that order, as
# must the min_frames/max_frames window the padded crop count must fall in.
# Owned here so the static pass and the command's run-time refusal read one rule
FACE_CROP_MODULUS = 8
FACE_CROP_REMAINDER = 1
FACE_CROP_MULTIPLE = 32
FACE_PADDING_MAX = 3.0
FACE_DETECTOR_SUFFIX = ".onnx"
# Which face a track starts on, at frame 0 and at each shot start or cut
# (dw/tasks/face_track.py `select_face`); the first is the default (#1348)
FACE_SELECT_CHOICES = ("largest", "centre", "left", "right", "confident")


def face_select_problem(select):
    """The refusal for a `select` outside FACE_SELECT_CHOICES, or None - the
    same words `choice_errors` gives at validate time."""
    if select is None or select in FACE_SELECT_CHOICES:
        return None
    return (
        f"crop_face_track needs 'select' as one of {list(FACE_SELECT_CHOICES)}, "
        f"got {select!r}"
    )


def face_track_problems(
    crop_size=None,
    padding=None,
    gate_full=None,
    gate_zero=None,
    min_confidence=None,
    modulus=FACE_CROP_MODULUS,
    remainder=FACE_CROP_REMAINDER,
    multiple=FACE_CROP_MULTIPLE,
    min_frames=None,
    max_frames=None,
    select=None,
):
    """[(argument, message)] for each crop_face_track rule these values break.

    A value that is None or not a number is skipped - the domain check, or
    another pass, owns that complaint. `select` is checked here for the run
    time only; the static pass reads it through `choice_errors`.
    """
    problems = []
    select_problem = face_select_problem(select)
    if select_problem is not None:
        problems.append(("select", select_problem))
    size = as_number(crop_size)
    step = as_number(multiple)
    if step is not None and (step <= 0 or step != int(step)):
        step = None
    if size is not None and size > 0 and step is not None:
        step = int(step)
        if size != int(size) or int(size) % step:
            problems.append(
                (
                    "crop_size",
                    f"crop_face_track needs 'crop_size' as a multiple of "
                    f"{step}, got {crop_size!r} - the crops feed a "
                    f"video model whose frame size moves in steps of "
                    f"{step}",
                )
            )
    mod, rem = as_number(modulus), as_number(remainder)
    if (
        mod is not None
        and rem is not None
        and mod == int(mod)
        and rem == int(rem)
        and 0 < mod <= rem
    ):
        problems.append(
            (
                "remainder",
                f"crop_face_track needs 'remainder' ({int(rem)}) below "
                f"'modulus' ({int(mod)})",
            )
        )
    pad = as_number(padding)
    if pad is not None and pad > FACE_PADDING_MAX:
        problems.append(
            (
                "padding",
                f"crop_face_track needs 'padding' from 0 to {FACE_PADDING_MAX} "
                f"(the face's size added on each side), got {padding!r}",
            )
        )
    full, zero = as_number(gate_full), as_number(gate_zero)
    for name, value, number in (
        ("gate_full", gate_full, full),
        ("gate_zero", gate_zero, zero),
    ):
        if number is not None and number > 1:
            problems.append(
                (
                    name,
                    f"crop_face_track needs '{name}' as a fraction of the frame "
                    f"width, at most 1.0, got {value!r}",
                )
            )
    if full is not None and zero is not None and zero <= full:
        problems.append(
            (
                "gate_zero",
                f"crop_face_track needs 'gate_zero' above 'gate_full' - "
                f"strength ramps from full at gate_full down to 0 at gate_zero "
                f"- got gate_full {gate_full!r} and gate_zero {gate_zero!r}",
            )
        )
    confidence = as_number(min_confidence)
    if confidence is not None and confidence >= 1:
        problems.append(
            (
                "min_confidence",
                f"crop_face_track needs 'min_confidence' below 1.0, got "
                f"{min_confidence!r}",
            )
        )
    low, high = as_number(min_frames), as_number(max_frames)
    if low is not None and high is not None and low > high:
        problems.append(
            (
                "max_frames",
                f"crop_face_track needs 'max_frames' at or above 'min_frames' "
                f"- the window the crop count must fall in - got min_frames "
                f"{min_frames!r} and max_frames {max_frames!r}",
            )
        )
    return problems


def paste_feather_problems(feather=None):
    """[(argument, message)] when paste_face_track's feather is past 1 - the
    fraction of the mask's radius that fades, so more than all of it is none."""
    number = as_number(feather)
    if number is not None and number > 1:
        return [
            (
                "feather",
                f"paste_face_track needs 'feather' from 0 to 1 (the fraction "
                f"of the paste's radius that fades out), got {feather!r}",
            )
        ]
    return []


def paste_face_track_errors(arguments):
    """[(argument, message)] for the paste_face_track rules a literal
    workflow can break before it runs: a feather past 1, and an `fps` that
    is neither "source" nor a positive number."""
    problems = source_fps_problems(arguments, "paste_face_track")
    feather = arguments.get("feather")
    if is_ref(DEFERRED, feather):
        return problems
    return paste_feather_problems(feather) + problems


_PASTE_BOX_TEXT = (
    "paste_into_box needs 'content_box' as a box {x, y, w, h} of whole pixels "
    "(x, y from 0, w, h from 1), or the fit record fit_to_model returned "
    "(previous_result:<step>.fit)"
)


def read_paste_box(value):
    """((box, source_box or None, record or None), None) from a box or a fit
    record, or (None, refusal) when it is neither. A dict carrying
    `content_box` is a fit record and is held to
    `task_domains.fit_record_problem`, the rule restore_to_source reads it by;
    anything else is held to `task_domains.whole_box`. Shared by
    paste_into_box and its validate check, so both take the same values."""
    if isinstance(value, dict) and "content_box" in value:
        problem = fit_record_problem(value)
        if problem is not None:
            return None, f"{_PASTE_BOX_TEXT}: {problem}"
        kept = value.get("source_box")
        return (
            whole_box(value["content_box"]),
            whole_box(kept) if kept else None,
            value,
        ), None
    box = whole_box(value)
    if box is None:
        return None, f"{_PASTE_BOX_TEXT}, got {value!r}"
    return (box, None, None), None


def paste_into_box_problems(feather=None, box=None, signed=True):
    """[(argument, message)] for paste_into_box's feather: a whole number from
    0, and - once the box is known - below half the box's shorter side, so the
    ramps from opposite edges never meet. 'signed' False leaves a negative
    feather to the caller: validation's shared domain check already refuses
    one, and a second message for the same value is noise (C-F1154(9))."""
    if feather is None:
        return []
    problem = number_problem(feather, "feather", "paste_into_box", whole=True)
    if problem is not None:
        return [("feather", problem)]
    number = as_number(feather)
    if number is None:
        return []
    if number < 0:
        if not signed:
            return []
        return [
            (
                "feather",
                f"paste_into_box needs 'feather' at 0 or above (pixels of "
                f"blend inside the box's edges), got {feather!r}",
            )
        ]
    if box is not None and number >= min(box["w"], box["h"]) / 2:
        return [
            (
                "feather",
                f"paste_into_box needs 'feather' below half the box's shorter "
                f"side ({min(box['w'], box['h'])} px), got {feather!r}",
            )
        ]
    return []


def paste_into_box_errors(arguments):
    """[(argument, message)] for the paste_into_box rules a literal workflow
    can break before it runs: a feather that is not a whole number from 0, a
    literal content_box that is not a box, and a feather at or past half a
    literal box's shorter side."""
    problems = []
    content_box = arguments.get("content_box")
    box = None
    if isinstance(content_box, (dict, list, tuple)):
        parts, problem = read_paste_box(content_box)
        if problem is not None:
            problems.append(("content_box", problem))
        else:
            box = parts[0]
    feather = arguments.get("feather")
    if is_ref(DEFERRED, feather):
        return problems
    # a negative feather is the NON_NEGATIVE domain's to report, once
    return problems + paste_into_box_problems(feather, box, signed=False)


def check_face_detector_source(repo, filename):
    """Refuse a detector source that is not a Hub repo id and a bare .onnx
    file name in it - before anything is downloaded."""
    from .locations import validate_hub_repo_id
    from .security import validate_weight_name

    validate_hub_repo_id(repo, what="detector_repo")
    validate_weight_name(
        filename, (FACE_DETECTOR_SUFFIX,), what="detector_file", subfolders=False
    )


def face_track_errors(arguments):
    """[(argument, message)] for the crop_face_track rules a literal workflow
    can break before it runs: the crop, padding, gate and frame-grid rules, a
    `select` that is not one of FACE_SELECT_CHOICES, and a detector source
    that is not a Hub repo and an .onnx file."""
    # `choices` alone is not enforced: a command's static check runs its own
    # choice_errors, which skips a deferred value
    errors = choice_errors("crop_face_track", arguments)
    # A deferred value is passed through, not dropped: as_number reads it as
    # no number, so its rules are skipped instead of run against a default
    literal = {
        name: arguments[name]
        for name in (
            "crop_size",
            "padding",
            "gate_full",
            "gate_zero",
            "min_confidence",
            "modulus",
            "remainder",
            "multiple",
            "min_frames",
            "max_frames",
        )
        if name in arguments
    }
    errors += face_track_problems(**literal)
    from .locations import validate_hub_repo_id
    from .security import SecurityError, validate_weight_name

    for name, check in (
        ("detector_repo", lambda v: validate_hub_repo_id(v, what=name)),
        (
            "detector_file",
            lambda v: validate_weight_name(
                v, (FACE_DETECTOR_SUFFIX,), what=name, subfolders=False
            ),
        ),
    ):
        value = arguments.get(name)
        if name not in arguments or is_ref(DEFERRED, value):
            continue
        try:
            check(value)
        except (SecurityError, ValueError) as error:
            errors.append((name, str(error).rstrip(".")))
    return errors


def beats_problems(min_bpm=None, max_bpm=None, anchors=None):
    """[(argument, message)] for each analyze_beats rule these values break:
    a tempo range that is empty, and anchors that are not one kind of mark
    in time order.

    An anchor is a time in seconds, or {beat_index, seconds} placing the
    beat at that index; a list holds one kind or the other. A value that is
    a reference, or not a number, is skipped - the domain check or the run
    owns that complaint. An anchor past the song's end is the run's to find:
    only it has the song.
    """
    problems = []
    low, high = as_number(min_bpm), as_number(max_bpm)
    if low is not None and high is not None and low >= high:
        problems.append(
            (
                "min_bpm",
                f"analyze_beats needs 'min_bpm' ({low:g}) below 'max_bpm' "
                f"({high:g}) - the range is where the tempo is searched for",
            )
        )
    if anchors is None or is_ref(DEFERRED, anchors):
        return problems
    if not isinstance(anchors, (list, tuple)):
        return problems + [
            (
                "anchors",
                "analyze_beats' 'anchors' is a list of times in seconds or of "
                f"{{beat_index, seconds}} marks, not {type(anchors).__name__}",
            )
        ]
    kinds, marks = set(), []
    for index, anchor in enumerate(anchors):
        if is_ref(DEFERRED, anchor):
            marks.append(None)
            continue
        if isinstance(anchor, dict):
            kinds.add("dict")
            beat, seconds = anchor.get("beat_index"), anchor.get("seconds")
            if (
                isinstance(beat, bool)
                or not isinstance(beat, (int, float, str))
                or as_number(beat) is None
                or as_number(beat) != int(as_number(beat))
                or as_number(beat) < 0
            ):
                if not is_ref(DEFERRED, beat):
                    problems.append(
                        (
                            "anchors",
                            f"analyze_beats' anchors[{index}] needs a whole "
                            f"'beat_index' at or above zero, not {beat!r}",
                        )
                    )
                beat = None
            else:
                beat = as_number(beat)
        else:
            kinds.add("seconds")
            beat, seconds = None, anchor
        number = as_number(seconds)
        if number is None or number < 0:
            if not is_ref(DEFERRED, seconds):
                problems.append(
                    (
                        "anchors",
                        f"analyze_beats' anchors[{index}] needs a time in "
                        f"seconds at or above zero, not {seconds!r}",
                    )
                )
            number = None
        marks.append((index, beat, number))
    if len(kinds) > 1:
        problems.append(
            (
                "anchors",
                "analyze_beats' 'anchors' mixes bare times with "
                "{beat_index, seconds} marks - give one kind or the other",
            )
        )
        return problems
    known = [mark for mark in marks if mark is not None]
    for (_, beat_a, time_a), (index, beat_b, time_b) in zip(known, known[1:]):
        if time_a is not None and time_b is not None and time_b <= time_a:
            problems.append(
                (
                    "anchors",
                    f"analyze_beats' anchors[{index}] ({time_b:g} s) is not "
                    f"after the anchor before it ({time_a:g} s) - anchors are "
                    "given in time order, each at a different time",
                )
            )
        elif beat_a is not None and beat_b is not None and beat_b <= beat_a:
            problems.append(
                (
                    "anchors",
                    f"analyze_beats' anchors[{index}] places beat {beat_b:g} "
                    f"after beat {beat_a:g} - beat indexes rise with time",
                )
            )
    return problems


def beats_errors(arguments):
    """[(argument, message)] for the analyze_beats rules a literal workflow
    can break before it runs (`beats_problems`)."""
    literal = {
        name: arguments.get(name)
        for name in ("min_bpm", "max_bpm", "anchors")
        if not is_ref(DEFERRED, arguments.get(name))
    }
    return beats_problems(**literal)


def transcript_problem(transcript):
    """Why this transcript can't be planned from, or None. A bare string is
    text without timings - the commonest mistake, so it is named."""
    if isinstance(transcript, str):
        return (
            "plan_cuts needs a timestamped transcript - {text, chunks: "
            "[{start, end, text}]}, not plain text: run transcribe_audio with "
            "'timestamps': \"segment\" (Whisper's return_timestamps), its "
            "result's content_type application/json"
        )
    if isinstance(transcript, dict):
        if "phrases" in transcript and "chunks" not in transcript:
            # analyze_phrases' result: timing only, no text (#1095)
            if not isinstance(transcript["phrases"], list):
                return (
                    "plan_cuts's 'transcript' has a 'phrases' key that is not a "
                    "list - pass analyze_phrases' result as it is"
                )
            return None
        chunks = transcript.get("chunks")
        if not isinstance(chunks, list):
            return (
                "plan_cuts's 'transcript' has no 'chunks' list - run "
                "transcribe_audio with 'timestamps' set (Whisper's "
                "return_timestamps) for the {text, chunks} shape"
            )
        return None
    if isinstance(transcript, list):
        return None
    return (
        "plan_cuts's 'transcript' is a {text, chunks} dict from "
        "transcribe_audio with 'timestamps' set (Whisper's return_timestamps), "
        f"not {type(transcript).__name__}"
    )


def cuts_problems(
    transcript=None,
    segment_by=None,
    min_scene_s=None,
    max_scene_s=None,
    beats=None,
    modulus=None,
    remainder=None,
    min_frames=None,
    max_frames=None,
):
    """[(argument, message)] for each plan_cuts rule these values break: a
    transcript that is plain text (no timings), a scene range that is empty,
    cutting by beat with no beats, and a render grid (modulus, remainder,
    min_frames, max_frames) that has a remainder with no modulus or past it, or leaves no length a shot could render at. A
    reference is skipped - only the run has its value."""
    problems = []
    if transcript is not None and not is_ref(DEFERRED, transcript):
        problem = transcript_problem(transcript)
        if problem:
            problems.append(("transcript", problem))
    low, high = as_number(min_scene_s), as_number(max_scene_s)
    if low is not None and high is not None and low > high:
        problems.append(
            (
                "min_scene_s",
                f"plan_cuts needs 'min_scene_s' ({low:g}) at or below "
                f"'max_scene_s' ({high:g}) - no shot could be both",
            )
        )
    if segment_by == "beat" and beats is None:
        problems.append(
            (
                "beats",
                "plan_cuts with 'segment_by': \"beat\" needs 'beats' - "
                "analyze_beats' result or a list of beat times",
            )
        )
    return problems + grid_problems(modulus, remainder, min_frames, max_frames)


def grid_problems(modulus, remainder, min_frames, max_frames):
    """[(argument, message)] for the plan_cuts render grid rules these values
    break. A value that is absent or not a whole number is skipped -
    `domain_violation` refuses the second."""
    problems = []
    whole = {}
    modulus_given = modulus is not None
    for name, value in (
        ("modulus", modulus),
        ("remainder", remainder),
        ("min_frames", min_frames),
        ("max_frames", max_frames),
    ):
        # A fractional value is the shared whole-number check's to report
        number = as_number(value)
        if number is not None and number == int(number):
            whole[name] = int(number)
    modulus, remainder = whole.get("modulus"), whole.get("remainder")
    low, high = whole.get("min_frames"), whole.get("max_frames")
    if remainder is not None and not modulus_given:
        problems.append(
            (
                "remainder",
                "plan_cuts needs 'modulus' with 'remainder' - a remainder is "
                "of a modulus",
            )
        )
    if modulus is not None and remainder is not None and remainder >= modulus > 0:
        problems.append(
            (
                "remainder",
                f"plan_cuts needs 'remainder' ({remainder}) below 'modulus' "
                f"({modulus})",
            )
        )
    if low is not None and high is not None and low > high:
        problems.append(
            (
                "min_frames",
                f"plan_cuts needs 'min_frames' ({low}) at or below "
                f"'max_frames' ({high}) - no shot could be both",
            )
        )
    elif (
        high is not None
        and not problems
        and (modulus is None or modulus > 0)
        and (remainder or 0) >= 0
        and (low or 1) > 0
    ):
        from .variable_constraints import aligned

        floor = max(low or 0, 1)
        smallest = aligned(floor, {"modulus": modulus, "remainder": remainder or 0})
        if smallest is None:
            smallest = floor
        if smallest > high:
            problems.append(
                (
                    "max_frames",
                    f"plan_cuts needs 'max_frames' ({high}) at or above the "
                    f"smallest render length on the grid ({smallest}) - no "
                    "shot could fit",
                )
            )
    return problems


def cuts_errors(arguments):
    """[(argument, message)] for the plan_cuts rules a literal workflow can
    break before it runs (`cuts_problems`). An absent 'beats' counts - a
    reference to one does not."""
    literal = {
        name: arguments.get(name)
        for name in ("transcript", "segment_by", "min_scene_s", "max_scene_s")
        if not is_ref(DEFERRED, arguments.get(name))
    }
    beats = arguments.get("beats")
    literal["beats"] = "deferred" if is_ref(DEFERRED, beats) else beats
    grid = ("modulus", "remainder", "min_frames", "max_frames")
    if not is_ref(DEFERRED, arguments.get("modulus")):
        # A grid with a value yet to come can't be judged; a deferred modulus
        # hides what a remainder or the frame bounds are measured against
        for name in grid:
            if not is_ref(DEFERRED, arguments.get(name)):
                literal[name] = arguments.get(name)
    return choice_errors("plan_cuts", arguments) + cuts_problems(**literal)


def phrases_problems(centre=None):
    """[(argument, message)] for each analyze_phrases rule these values break
    past a domain: `centre` given as anything but true or false. A string
    "false" would read as on; it is refused rather than guessed at."""
    if centre is None or isinstance(centre, bool):
        return []
    return [
        (
            "centre",
            "analyze_phrases needs 'centre' as true or false - true weights a "
            "stereo file to its centre, false uses the band energy of the "
            f"downmix - not {centre!r}",
        )
    ]


def phrases_errors(arguments):
    """[(argument, message)] for the analyze_phrases rules a literal workflow
    can break before it runs (`phrases_problems`). Its numeric ranges - a
    non-negative gap, a positive phrase length, a floor at or under 0 dBFS -
    are the registration's domains."""
    centre = arguments.get("centre")
    if is_ref(DEFERRED, centre):
        return []
    return phrases_problems(centre=centre)


# apply_lut's palette: 2..16 colours, each #rrggbb (#603 stage D)
MIN_PALETTE_COLOURS = 2
MAX_PALETTE_COLOURS = 16
_HEX_COLOUR = re.compile(r"#[0-9a-fA-F]{6}\Z")


def lut_source_problem(lut=None, palette=None):
    """The refusal when apply_lut is given both or neither of 'lut' and
    'palette', else None. A null value counts as not given."""
    if (lut is None) == (palette is None):
        given = "both" if lut is not None else "neither"
        return (
            f"apply_lut takes exactly one of 'lut' (a .cube file) or "
            f"'palette' (a list of #rrggbb colours) - {given} given"
        )
    return None


def palette_problem(palette):
    """(entry index or None, message) for the first thing wrong with an
    apply_lut palette, else None. The index points at the bad entry; None
    means the palette as a whole (not a list, or too few colours)."""
    if not isinstance(palette, (list, tuple)):
        return None, (
            f"apply_lut needs 'palette' as a list of {MIN_PALETTE_COLOURS} "
            f"to {MAX_PALETTE_COLOURS} #rrggbb colours, dark to light, not "
            f"{type(palette).__name__}"
        )
    for index, colour in enumerate(palette):
        if not isinstance(colour, str) or not _HEX_COLOUR.match(colour):
            return index, (
                f"apply_lut 'palette' entry {index} ({str(colour)[:40]!r}) "
                f"is not a #rrggbb colour"
            )
    if len(palette) < MIN_PALETTE_COLOURS:
        listed = f" ({palette[0]!r})" if palette else ""
        return None, (
            f"apply_lut 'palette' has {len(palette)} colour{listed}; it "
            f"takes {MIN_PALETTE_COLOURS} to {MAX_PALETTE_COLOURS}, dark to light"
        )
    if len(palette) > MAX_PALETTE_COLOURS:
        index = MAX_PALETTE_COLOURS
        return index, (
            f"apply_lut 'palette' has {len(palette)} colours; it takes at "
            f"most {MAX_PALETTE_COLOURS}, so entry {index} "
            f"({palette[index]!r}) onward is too many"
        )
    return None


def check_lut_source(lut=None, palette=None):
    """lut_source_problem and palette_problem at run time, as ValueError."""
    problem = lut_source_problem(lut, palette)
    if problem is not None:
        raise ValueError(problem)
    if palette is not None:
        found = palette_problem(palette)
        if found is not None:
            raise ValueError(found[1])


def lut_errors(arguments):
    """[(argument, message)] for the apply_lut source rules a literal
    workflow can break before it runs. A reference counts as given - which
    one was named is known now - but a palette's colours are judged only
    when they are literal."""
    lut = arguments.get("lut")
    palette = arguments.get("palette")
    problem = lut_source_problem(lut, palette)
    if problem is not None:
        return [("palette" if palette is not None else "lut", problem)]
    if palette is None or is_ref(DEFERRED, palette):
        return []
    found = palette_problem(palette)
    return [] if found is None else [("palette", found[1])]


def script_lines_errors(arguments):
    """[(argument, message)] for a literal check_script `lines` or `shots`
    the task's `parse_lines`/`parse_shots` would refuse, and for a literal
    line naming a shot a literal `shots` lacks. A reference is left to the
    run, which refuses one that resolves to no list, and so is a shot map the
    take carries: only the run can read it."""
    errors = []
    parsed_lines = parsed_shots = None
    if "lines" in arguments and not is_ref(DEFERRED, arguments["lines"]):
        try:
            parsed_lines = parse_lines(arguments["lines"])
        except ValueError as error:
            errors.append(("lines", str(error)))
    shots = arguments.get("shots")
    if shots is not None and not is_ref(DEFERRED, shots):
        try:
            parsed_shots = parse_shots(shots)
        except ValueError as error:
            errors.append(("shots", str(error)))
    if parsed_lines and parsed_shots:
        refusal = shot_names_error(parsed_lines, parsed_shots)
        if refusal:
            errors.append(("lines", refusal))
    return errors


def export_timeline_errors(arguments):
    """[(argument, message)] for a `previous_result:` where export_timeline
    needs a stored file (#1613). That reference hands the task the earlier
    step's clip in memory, never the file the step saved, so the run's own
    refusal (`timeline_export._stored_file`) is certain: say it before the
    GPU work in front of it is spent."""
    sources = arguments.get("sources")
    entries = sources if isinstance(sources, list) else [sources]
    named = [("video", arguments.get("video"))]
    named += [("sources", entry) for entry in entries]
    errors = []
    for argument, value in named:
        if isinstance(value, dict):
            value = value.get("location")
        if is_ref(PREVIOUS_RESULT, value):
            errors.append(
                (
                    argument,
                    f"export_timeline needs '{argument}' as a stored file, and "
                    f"'{value}' hands it the earlier step's result in memory, "
                    f"even when that step saved it. Export in a second job: run "
                    f"this one without the export_timeline step, then run "
                    f"export_timeline with an output: reference to the file it "
                    f"saved (output:<identity>/latest/final/<file>.mp4)",
                )
            )
    return errors
