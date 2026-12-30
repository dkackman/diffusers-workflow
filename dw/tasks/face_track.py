"""Follow one face through a clip and crop a steady square around it.

A face-detail pass (a refiner run on just the face) needs the face large and
still: a small face in a wide shot has too few pixels for a model to restore,
and a crop that jitters with every detection hands the refiner a face that
shakes. This task finds the face, follows it, smooths its box, and cuts the
same padded square around it from every frame - plus a record of where each
crop came from, so a later step can paste the refined face back.

Detection is YuNet (OpenCV's own face detector, `cv2.FaceDetectorYN`), run on
the whole frame and on four overlapping tiles enlarged 2x, so a face only a few
dozen pixels wide is still seen; the tiles' detections are merged by
non-maximum suppression. One track is kept: it starts on the face `select`
names (the largest by default; or nearest the centre, leftmost, rightmost, or
most confident) among those scoring near the frame's best, each later frame's
detection is matched to it by overlap, confidence and distance, the box is
smoothed by an exponential moving average, and a frame the detector misses
holds the last box at a decaying strength for a
few frames. Past that the track is lost - no box, strength 0, so those frames
keep the source - and it never jumps to another face: it is picked up again
only by a face near where it was lost, or by the only face of a frame in a
segment that has never shown two. The track starts again, by `select`, at each
shot boundary the clip records, or - for a clip that records none - where the
picture changes abruptly: its colour histogram drops, or the difference from
the previous frame spikes (a cut between two framings of the same picture keeps
its colours, so the histogram alone misses it) - `content_cuts`, which
`dw/tasks/scene_cuts.py` owns and `detect_cuts` shares. Choosing the subject and
staying lost are ideas from ComfyUI-H3-FaceRefine (MIT), reimplemented here.

Each frame also carries a strength from 0 to 1: how much a face-detail pass
should change it. A face already large in the frame has the pixels it needs,
so strength falls from 1 at `gate_full` (face width over frame width) to 0 at
`gate_zero`.

The crops are padded, by reflection, to the frame grid of the model they feed
(`modulus` * n + `remainder`), and a clip with a soundtrack hands it on under
them, with the same padding laid in as silence, so a step holding the crops'
audio lines up with them frame for frame. `min_frames`, `max_frames` and `fps`
refuse a clip the model cannot take before the detector loads.

`paste_face_track` is the other half: given the clip, the crops after a
face-detail pass, and the track, it puts each repaired crop back over its
square with a feathered round mask scaled by that frame's strength, so the
change fades out at the edges and is absent where the strength is 0. Person
mattes of the crops cut that mask down to the person (`dw/tasks/person_mask.py`).
"""

import logging

import numpy as np
from PIL import Image

from ..dsp import as_channels_samples
from ..events import emit_log, emit_warning
from ..face_paste_rules import (
    DEFAULT_GROW,
    DEFAULT_SOFTEN,
    paste_feather_problems,
    paste_matte_problems,
)
from ..media_types import AudioVideo, JsonRecord
from ..shots import carried_shots
from ..task_problems import (
    FACE_CROP_MODULUS,
    FACE_CROP_MULTIPLE,
    FACE_CROP_REMAINDER,
    FACE_SELECT_CHOICES,
    check_face_detector_source,
    face_track_problems,
)
from ..task_domains import (
    SOURCE_FPS,
    check_arguments,
    real_number,
    source_fps_problem,
    whole_number,
)
from ..variable_constraints import aligned
from .person_mask import paste_masks, warn_unmasked
from .scene_cuts import content_cuts
from .video_utils import frames_as_pil_list, load_audio_video
from .weights import argument_or_default, file_entries

logger = logging.getLogger("dw")

# OpenCV's own upload of YuNet (MIT), read at a pinned revision so a later
# push to the repo cannot change what an existing workflow runs
DEFAULT_DETECTOR_REPO = "opencv/face_detection_yunet"
DEFAULT_DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
DETECTOR_REVISION = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"

# Tiling: four corner tiles, each this fraction of the frame on a side (so
# neighbours overlap), enlarged by TILE_SCALE before detection
TILE_FRACTION = 0.6
TILE_SCALE = 2.0
NMS_IOU = 0.4

# Tracking
EMA_ALPHA = 0.35  # weight of the new detection in the smoothed box
HOLD_DECAY = 0.7  # strength kept per frame the detector misses
MAX_GAP = 6  # missed frames before the track counts as lost
MATCH_DISTANCE = 1.5  # centre distance, in face widths, a match may move
# Centre distance, in face widths of the last box, at which a lost track may
# pick its face up again - twice MATCH_DISTANCE, as the face moved in the gap
REACQUIRE_DISTANCE = 3.0
DEFAULT_SELECT = FACE_SELECT_CHOICES[0]
# A track starts only on a detection scoring within this much of the frame's
# best: YuNet calls a torso a face at just over the floor, and a box that big
# would win `largest` over the real face beside it (#2330: 0.60-0.69 against
# 0.91-0.94)
START_SCORE_MARGIN = 0.25

# How far a clip's frame rate may sit from a requested `fps`: 23.976 passes
# for 23.98 but not for 24
FPS_TOLERANCE = 0.01


def _iou(a, b):
    """Overlap of two [x, y, w, h] boxes, as intersection over union."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def nms(detections, threshold=NMS_IOU):
    """Non-maximum suppression over [x, y, w, h, score] rows (`cv2.dnn.NMSBoxes`).

    The tiles overlap and the whole frame is searched too, so one face is
    usually found more than once; the most confident copy is kept.
    """
    import cv2

    rows = [list(map(float, d[:5])) for d in detections]
    if not rows:
        return []
    keep = cv2.dnn.NMSBoxes([r[:4] for r in rows], [r[4] for r in rows], 0.0, threshold)
    return [rows[i] for i in np.asarray(keep, dtype=int).reshape(-1)]


def _tiles(width, height):
    """The regions searched: the whole frame, then four overlapping corners."""
    tw, th = int(round(width * TILE_FRACTION)), int(round(height * TILE_FRACTION))
    yield 0, 0, width, height, 1.0
    for x0 in (0, width - tw):
        for y0 in (0, height - th):
            yield x0, y0, tw, th, TILE_SCALE


def detect_tiled(detect, rgb):
    """Every face in a frame, searched whole and in enlarged tiles, merged.

    Args:
        detect: Callable taking an RGB uint8 array and returning rows of
            [x, y, w, h, score] in that array's pixels
        rgb: The frame, an RGB uint8 array
    """
    import cv2

    height, width = rgb.shape[:2]
    found = []
    for x0, y0, tw, th, scale in _tiles(width, height):
        region = rgb[y0 : y0 + th, x0 : x0 + tw]
        if scale != 1.0:
            region = cv2.resize(
                region,
                (int(round(tw * scale)), int(round(th * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        for row in detect(np.ascontiguousarray(region)) or []:
            x, y, w, h, score = (float(v) for v in row[:5])
            found.append([x / scale + x0, y / scale + y0, w / scale, h / scale, score])
    return nms(found)


def shot_starts(shots):
    """{frame: shot name} for each recorded shot that starts after frame 0."""
    starts = {}
    for shot in shots or []:
        start = shot.get("start_frame")
        if isinstance(start, int) and start > 0:
            starts[start] = shot.get("name")
    return starts


def gate_strength(face_width, frame_width, gate_full, gate_zero):
    """1 for a small face, 0 for a large one, linear between the two gates."""
    ratio = face_width / frame_width
    if ratio <= gate_full:
        return 1.0
    if ratio >= gate_zero:
        return 0.0
    return (gate_zero - ratio) / (gate_zero - gate_full)


def _centre(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def _match(box, detections):
    """The detection that continues a track, or None if none is close enough."""
    best, best_score = None, 0.0
    cx, cy = _centre(box)
    for detection in detections:
        dx, dy = _centre(detection)
        distance = np.hypot(dx - cx, dy - cy) / max(box[2], 1.0)
        if distance > MATCH_DISTANCE:
            continue
        score = (
            _iou(box, detection)
            + 0.5 * detection[4]
            + 0.5 * (1.0 - distance / MATCH_DISTANCE)
        )
        if score > best_score:
            best, best_score = detection, score
    return best


def select_face(detections, select, frame_width, frame_height=None):
    """The detection a track starts on, by the `select` rule, or None.

    Only detections scoring within START_SCORE_MARGIN of the frame's best are
    in the running, whatever the rule.

    largest: the biggest box area, ties to the higher score; centre: the
    centre nearest the frame's (horizontal distance only when the height is
    unknown); left / right: the smallest / largest centre x; confident: the
    highest score - the rule before `select` existed.
    """
    if not detections:
        return None
    floor = max(d[4] for d in detections) - START_SCORE_MARGIN
    detections = [d for d in detections if d[4] >= floor]
    if select == "confident":
        return max(detections, key=lambda d: d[4])
    if select == "left":
        return min(detections, key=lambda d: (_centre(d)[0], -d[4]))
    if select == "right":
        return max(detections, key=lambda d: (_centre(d)[0], d[4]))
    if select == "centre":
        mid_x = frame_width / 2
        mid_y = frame_height / 2 if frame_height else None

        def off_centre(d):
            cx, cy = _centre(d)
            dy = 0.0 if mid_y is None else cy - mid_y
            return (np.hypot(cx - mid_x, dy), -d[4])

        return min(detections, key=off_centre)
    return max(detections, key=lambda d: (d[2] * d[3], d[4]))


def _reacquire(last_box, detections, alone_so_far):
    """The face a lost track picks up again on this frame, or None: the one
    nearest the last box within REACQUIRE_DISTANCE of its width, else the
    only face of a frame when the segment so far never showed two."""
    cx, cy = _centre(last_box)
    near = []
    for detection in detections:
        dx, dy = _centre(detection)
        distance = np.hypot(dx - cx, dy - cy) / max(last_box[2], 1.0)
        if distance <= REACQUIRE_DISTANCE:
            near.append((distance, detection))
    if near:
        return min(near, key=lambda pair: pair[0])[1]
    if alone_so_far and len(detections) == 1:
        return detections[0]
    return None


def lost_ranges(frames):
    """[{"start", "end"}]: each inclusive run of frames whose state is lost."""
    ranges = []
    for index, entry in enumerate(frames):
        if entry["state"] != "lost":
            continue
        if ranges and ranges[-1]["end"] == index - 1:
            ranges[-1]["end"] = index
        else:
            ranges.append({"start": index, "end": index})
    return ranges


def track_faces(
    detections_per_frame,
    frame_width,
    resets_at,
    gate_full,
    gate_zero,
    select=DEFAULT_SELECT,
    frame_height=None,
):
    """Follow one face through per-frame detections.

    The track starts on the face `select` names (select_face) at frame 0 and
    at each reset. After MAX_GAP missed frames it is lost: no box, strength 0,
    state "lost", until a face turns up near the last box or - in a segment
    that has never shown two faces - a frame's only face (_reacquire), or the
    next reset starts it again by `select`. It never moves to another face.

    Args:
        detections_per_frame: For each frame, the [x, y, w, h, score] rows
            already above the confidence floor
        frame_width: Source width in pixels, for the gate
        resets_at: {frame: (reason, detail)} - where the track must start again
        gate_full, gate_zero: The strength gate (gate_strength)
        select: The start rule, one of FACE_SELECT_CHOICES
        frame_height: Source height in pixels, for `select="centre"`
    Returns:
        (frames, resets): a dict per frame with "box" (smoothed, or None),
        "confidence" (the score of the detection matched on that frame, or
        None), "strength" and "state" ("tracked", "held", "lost", "none"), and the
        list of resets that happened, each {frame, reason, detail}
    """
    frames, resets = [], []
    box, hold, missed = None, 1.0, 0
    lost_box, most_faces = None, 0
    for index, detections in enumerate(detections_per_frame):
        if index in resets_at:
            reason, detail = resets_at[index]
            resets.append({"frame": index, "reason": reason, "detail": detail})
            box, lost_box, most_faces = None, None, 0

        if lost_box is not None:
            match = _reacquire(lost_box, detections, most_faces <= 1)
        elif box is None:
            match = select_face(detections, select, frame_width, frame_height)
        else:
            match = _match(box, detections)
        most_faces = max(most_faces, len(detections))

        if match is not None:
            if box is None:
                box = list(match[:4])
            else:
                box = [
                    (1 - EMA_ALPHA) * old + EMA_ALPHA * new
                    for old, new in zip(box, match[:4])
                ]
            hold, missed, state, lost_box = 1.0, 0, "tracked", None
        elif box is not None:
            missed += 1
            if missed > MAX_GAP:
                resets.append({"frame": index, "reason": "lost", "detail": None})
                box, lost_box, state = None, box, "lost"
            else:
                hold *= HOLD_DECAY
                state = "held"
        else:
            state = "lost" if lost_box is not None else "none"

        confidence = None if match is None else round(float(match[4]), 4)
        if box is None:
            frames.append(
                {"box": None, "confidence": None, "strength": 0.0, "state": state}
            )
        else:
            strength = hold * gate_strength(box[2], frame_width, gate_full, gate_zero)
            frames.append(
                {
                    "box": [round(v, 2) for v in box],
                    "confidence": confidence,
                    "strength": round(strength, 4),
                    "state": state,
                }
            )
    return frames, resets


def crop_square(box, padding, width, height):
    """The integer square [x, y, side, side] padded around a face box."""
    if box is None:
        side = min(width, height)
        return [(width - side) // 2, (height - side) // 2, side, side]
    side = max(box[2], box[3]) * (1 + 2 * padding)
    side = max(int(round(side)), 1)
    cx, cy = _centre(box)
    return [int(round(cx - side / 2)), int(round(cy - side / 2)), side, side]


def _cut(rgb, square, crop_size):
    """Cut a square from a frame, replicating the border past its edges."""
    import cv2

    x, y, side, _ = square
    height, width = rgb.shape[:2]
    left, top = max(0, -x), max(0, -y)
    right, bottom = max(0, x + side - width), max(0, y + side - height)
    if left or top or right or bottom:
        rgb = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_REPLICATE)
        x, y = x + left, y + top
    region = rgb[y : y + side, x : x + side]
    return Image.fromarray(region).resize((crop_size, crop_size), Image.LANCZOS)


def padding_to_grid(count, modulus, remainder):
    """(before, after): frames to add so count becomes the next
    modulus * n + remainder, split as evenly as it goes. The grid count
    comes from `variable_constraints.aligned`, the one owner of grid
    arithmetic, as `plan_cuts`' render lengths do."""
    pad = aligned(count, {"modulus": modulus, "remainder": remainder}) - count
    return pad // 2, pad - pad // 2


def pad_frames(crops, before, after):
    """Warm-up and cool-down frames, reflected off each end of the crops."""
    indices = np.pad(np.arange(len(crops)), (before, after), mode="reflect")
    return [crops[i] for i in indices]


def padded_audio(audio, sample_rate, fps, frames, before, after):
    """The source track laid under the padded crops: `before` frames of
    silence, the source's own `frames` frames of sound (cut or silence-padded
    to that length), then `after` frames of silence - so sample 0 of the
    result is crop 0 and a hold of it lines up with the crops frame for frame.

    Every boundary is rounded from frame times, so the track is exactly
    `(before + frames + after) / fps` long and its head is exactly `before`
    frames.
    """
    waveform = as_channels_samples(audio)
    per_frame = float(sample_rate) / float(fps)
    head = int(round(before * per_frame))
    body = int(round((before + frames) * per_frame)) - head
    total = int(round((before + frames + after) * per_frame))
    out = np.zeros((waveform.shape[0], total), dtype=np.float32)
    kept = min(body, waveform.shape[1])
    out[:, head : head + kept] = waveform[:, :kept]
    return out


def _rate_text(rate):
    """A frame rate as a person writes it: 30, 23.976."""
    return f"{float(rate):.3f}".rstrip("0").rstrip(".")


def window_problems(frames, crop_frames, grid, min_frames, max_frames):
    """Messages for a padded crop count outside [min_frames, max_frames]."""
    problems = []
    for name, bound, outside, side in (
        ("min_frames", min_frames, lambda b: crop_frames < b, "below"),
        ("max_frames", max_frames, lambda b: crop_frames > b, "above"),
    ):
        if bound is not None and outside(bound):
            problems.append(
                f"crop_face_track: the clip's {frames} frames pad to "
                f"{crop_frames} crops on the {grid} grid, {side} {name} "
                f"{int(bound)} - the model the crops feed takes "
                f"{_window_text(min_frames, max_frames)}"
            )
    return problems


def _window_text(min_frames, max_frames):
    if min_frames is not None and max_frames is not None:
        return f"{int(min_frames)} to {int(max_frames)} frames"
    if min_frames is not None:
        return f"at least {int(min_frames)} frames"
    return f"at most {int(max_frames)} frames"


def rate_problem(clip_fps, fps):
    """The message for a clip not at `fps` (within FPS_TOLERANCE), or None."""
    if fps is None:
        return None
    if clip_fps is None:
        return (
            f"crop_face_track needs a clip at {_rate_text(fps)} fps, and this "
            f"one carries no frame rate - pass a video file, or a step's "
            f"video that records its rate"
        )
    if abs(float(clip_fps) - float(fps)) > FPS_TOLERANCE:
        return (
            f"crop_face_track needs a clip at {_rate_text(fps)} fps, and this "
            f"one is {_rate_text(clip_fps)} fps - re-render or convert it to "
            f"that rate first, or drop the 'fps' argument"
        )
    return None


def detector_source(arguments):
    """The (repo, file, revision) a crop_face_track step loads YuNet from -
    `detector_repo` and `detector_file` over the defaults, the default repo
    read at its pinned commit and any other at its main."""
    repo = argument_or_default(arguments, "detector_repo", DEFAULT_DETECTOR_REPO)
    filename = argument_or_default(arguments, "detector_file", DEFAULT_DETECTOR_FILE)
    return repo, filename, DETECTOR_REVISION if repo == DEFAULT_DETECTOR_REPO else None


def required_weights(arguments):
    """The face detector's weight file, for the plan (dw/tasks/weights.py)."""
    return file_entries(*detector_source(arguments))


def face_detector_model(repo, filename, min_confidence, device):
    """The cached cv2.FaceDetectorYN for a source, loaded once per device -
    the one place YuNet is loaded, shared with `analyze_face_drift`, which
    needs its full rows (landmarks included) rather than
    `face_box_detector`'s boxes."""
    import cv2

    from .. import get_device_type
    from .model_cache import cached_model

    repo, filename, revision = detector_source(
        {"detector_repo": repo, "detector_file": filename}
    )
    check_face_detector_source(repo, filename)

    use_cuda = (
        get_device_type(device) == "cuda"
        and hasattr(cv2, "cuda")
        and cv2.cuda.getCudaEnabledDeviceCount() > 0
    )

    def load():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
        backend, target = (
            (cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA)
            if use_cuda
            else (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
        )
        return cv2.FaceDetectorYN.create(
            path, "", (320, 320), min_confidence, 0.3, 5000, backend, target
        )

    return cached_model(
        ("crop_face_track", repo, filename, revision, min_confidence, use_cuda), load
    )


def face_box_detector(repo, filename, min_confidence, device):
    """A callable running YuNet on an RGB array, loaded once per device: each
    face as [x, y, w, h, score]. Public: `h3_windows`' `keystone_face`
    anchor finds its face box through it too (#1188 S6)."""
    import cv2

    model = face_detector_model(repo, filename, min_confidence, device)

    def detect(rgb):
        height, width = rgb.shape[:2]
        model.setInputSize((width, height))
        _, faces = model.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return [] if faces is None else [row[:4].tolist() + [row[-1]] for row in faces]

    return detect


def _tracked_crops(detector, rgb, shots, settings):
    """(track, resets, crops): every frame's detections tracked into one face
    (reset at each recorded shot start, else at each content cut), and the
    square cut around it. `settings` is (min_confidence, gate_full, gate_zero,
    padding, crop_size, select)."""
    min_confidence, gate_full, gate_zero, padding, crop_size, select = settings
    height, width = rgb[0].shape[:2]
    starts = shot_starts(shots)
    if starts:
        resets_at = {frame: ("shot", name) for frame, name in starts.items()}
    else:
        resets_at = {frame: ("cut", detail) for frame, detail in content_cuts(rgb)}

    detections = [
        [d for d in detect_tiled(detector, frame) if d[4] >= min_confidence]
        for frame in rgb
    ]
    track, resets = track_faces(
        detections, width, resets_at, gate_full, gate_zero, select, height
    )

    # A frame without a box borrows the nearest one, at strength 0, so the
    # crop does not jump to the frame centre and back across a short miss
    boxes = [entry["box"] for entry in track]
    known = [i for i, b in enumerate(boxes) if b is not None]
    crops = []
    for index, entry in enumerate(track):
        box = entry["box"]
        if box is None and known:
            box = boxes[min(known, key=lambda k: abs(k - index))]
        square = crop_square(box, padding, width, height)
        entry["crop"] = square
        crops.append(_cut(rgb[index], square, crop_size))
    return track, resets, crops


def crop_face_track(
    clip,
    crop_size=512,
    padding=0.6,
    gate_full=0.06,
    gate_zero=0.12,
    min_confidence=0.6,
    modulus=FACE_CROP_MODULUS,
    remainder=FACE_CROP_REMAINDER,
    multiple=FACE_CROP_MULTIPLE,
    min_frames=None,
    max_frames=None,
    fps=None,
    select=DEFAULT_SELECT,
    detector_repo=DEFAULT_DETECTOR_REPO,
    detector_file=DEFAULT_DETECTOR_FILE,
    device=None,
):
    """Task command: crop a steady square around the one face a clip follows.

    Args:
        clip: The video - frames, an AudioVideo, or the path or URL of a video
            file. Named "clip" rather than "video" so the engine hands it over
            as read, with the shots it records
        crop_size: Side of every crop in pixels, a multiple of `multiple`
        padding: Space added around the face on each side, as a fraction of
            its size - 0.6 gives a square 2.2 face widths across
        gate_full: Face width over frame width at or below which strength is 1
        gate_zero: Face width over frame width at or above which strength is 0
        min_confidence: Detections below this score are ignored
        modulus: The crop count is padded to modulus * n + remainder frames,
            the frame grid of the model the crops feed (8 with remainder 1 is
            LTX's 8n+1)
        remainder: The remainder of the padded count modulo `modulus`, from 0
            to modulus - 1
        multiple: crop_size must be a multiple of this, the model's frame-size
            step (32 for LTX)
        min_frames: Refuse the clip when its padded crop count is below this
            (unset: no check)
        max_frames: Refuse the clip when its padded crop count is above this
            (unset: no check)
        fps: Refuse the clip unless its frame rate is this, within
            FPS_TOLERANCE (unset: no check)
        select: Which face a track starts on at frame 0, each shot start and
            each cut - "largest", "centre", "left", "right" or "confident"
            (select_face)
        detector_repo: Hugging Face repo holding the YuNet weights
        detector_file: The .onnx file in that repo
        device: Where detection runs; CUDA only when OpenCV was built with it
    Returns:
        {"crops": AudioVideo of crop_size squares, padded to modulus * n + remainder
         frames (8n+1 by default), carrying the clip's soundtrack padded with
         silence to match (no audio for a silent clip),
         "track": the record of every frame's box, crop and strength}
    """
    problems = face_track_problems(
        crop_size=crop_size,
        padding=padding,
        gate_full=gate_full,
        gate_zero=gate_zero,
        min_confidence=min_confidence,
        modulus=modulus,
        remainder=remainder,
        multiple=multiple,
        min_frames=min_frames,
        max_frames=max_frames,
        select=select,
    )
    if problems:
        raise ValueError("; ".join(message for _, message in problems))
    if select is None:
        select = DEFAULT_SELECT
    check_arguments(
        "crop_face_track",
        **{
            name: value
            for name, value in (
                ("min_frames", min_frames),
                ("max_frames", max_frames),
                ("fps", fps),
            )
            if value is not None
        },
    )
    crop_size = int(crop_size)
    modulus, remainder = int(modulus), int(remainder)

    if isinstance(clip, str):
        clip = load_audio_video(clip)
    frames = frames_as_pil_list(clip)
    if not frames:
        raise ValueError("crop_face_track needs a clip with at least one frame")
    clip_fps = getattr(clip, "fps", None)

    # The window and the rate are the clip's to meet before the detector loads
    before, after = padding_to_grid(len(frames), modulus, remainder)
    crop_frames = before + len(frames) + after
    refusals = window_problems(
        len(frames), crop_frames, f"{modulus}n+{remainder}", min_frames, max_frames
    )
    rate = rate_problem(clip_fps, fps)
    if rate is not None:
        refusals.append(rate)
    if refusals:
        raise ValueError("; ".join(refusals))

    detector = face_box_detector(detector_repo, detector_file, min_confidence, device)
    rgb = [np.asarray(frame.convert("RGB")) for frame in frames]
    height, width = rgb[0].shape[:2]
    track, resets, crops = _tracked_crops(
        detector,
        rgb,
        getattr(clip, "shots", None),
        (min_confidence, gate_full, gate_zero, padding, crop_size, select),
    )
    face_found = any(entry["box"] is not None for entry in track)
    crops = pad_frames(crops, before, after)
    track_audio, sample_rate = crop_soundtrack(
        clip, clip_fps, len(frames), before, after
    )

    record = _track_record(
        {
            "source": {
                "width": width,
                "height": height,
                "frames": len(frames),
                "fps": clip_fps,
            },
            "crop_size": crop_size,
            "padding": padding,
            "gate_full": gate_full,
            "gate_zero": gate_zero,
            "min_confidence": min_confidence,
            "select": select,
            "detector": {"repo": detector_repo, "file": detector_file},
            "pad_before": before,
            "pad_after": after,
            "crop_frames": len(crops),
            "face_found": face_found,
            "frames": track,
            "resets": resets,
            "lost": lost_ranges(track),
        },
        f"{modulus}n+{remainder}",
        track_audio is not None,
    )
    return {
        "crops": AudioVideo(crops, track_audio, sample_rate, fps=clip_fps),
        "track": record,
    }


def _track_record(fields, grid, with_soundtrack):
    """The `track` record from its fields, with the no-face warning and the
    run's log line said once."""
    record = JsonRecord(fields)
    track, frames = fields["frames"], fields["source"]["frames"]
    if not fields["face_found"]:
        record["message"] = (
            f"No face was found in {frames} frames (min_confidence "
            f"{fields['min_confidence']}); every strength is 0 and each crop is "
            f"the centre square of the frame"
        )
        emit_warning(
            f"crop_face_track: {record['message']}",
            kind="no_face_found",
            command="crop_face_track",
            frames=frames,
        )
    tracked = sum(entry["state"] == "tracked" for entry in track)
    lost = sum(entry["state"] == "lost" for entry in track)
    emit_log(
        f"crop_face_track: face in {tracked} of {frames} frames "
        f"(select {fields['select']}), {lost} lost, "
        f"{len(fields['resets'])} reset(s), {fields['crop_frames']} crops of "
        f"{fields['crop_size']}px ({fields['pad_before']} before, "
        f"{fields['pad_after']} after for {grid})"
        + (", with the clip's soundtrack" if with_soundtrack else "")
    )
    return record


def crop_soundtrack(clip, clip_fps, frames, before, after):
    """(audio, sample_rate) for the crops: the clip's track padded to them, or
    (None, None) for a silent clip. A track without a frame rate or sample
    rate to place it by is dropped, with a warning."""
    audio = getattr(clip, "audio", None)
    if audio is None:
        return None, None
    sample_rate = getattr(clip, "sample_rate", None)
    if not sample_rate or not clip_fps:
        emit_warning(
            "crop_face_track: the clip's soundtrack is dropped from the crops - "
            "the clip carries no "
            + ("frame rate" if not clip_fps else "sample rate")
            + " to line it up with the padded crops by",
            kind="crop_audio_dropped",
            command="crop_face_track",
        )
        return None, None
    return padded_audio(
        audio, sample_rate, clip_fps, frames, before, after
    ), sample_rate


def feather_mask(side, feather):
    """The alpha a pasted square is blended with: radial, 1 at the centre.

    The mask is the circle inscribed in the square. Its outer `feather`
    fraction of the radius falls from 1 to 0 along a smoothstep, so the
    square's corners - and everything past the circle - keep the source.
    """
    radius = side / 2
    coords = np.arange(side, dtype=np.float32) + 0.5 - radius
    distance = np.hypot(coords[None, :], coords[:, None]) / radius
    if feather <= 0:
        return (distance < 1).astype(np.float32)
    t = np.clip((1 - distance) / feather, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def paste_crop(source_rgb, crop, square, strength, feather, color_match, person=None):
    """One frame with a repaired crop blended back over its square.

    Args:
        source_rgb: The source frame, an RGB uint8 array
        crop: The repaired crop, a PIL image of any size
        square: [x, y, side, side] the crop was cut from; it may run past the
            frame's edges, where the crop replicated the border
        strength: 0 to 1, scaling the whole mask
        feather: Fraction of the mask's radius that fades (feather_mask)
        color_match: Shift the crop's mean colour, inside the mask, onto the
            source's before blending
        person: A square 0-255 mask of any size to cut the round mask down
            to, or None for the round mask alone. Where it is 0 the source
            pixel comes through as it was
    """
    x, y, side, _ = (int(v) for v in square)
    height, width = source_rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + side), min(height, y + side)
    if x1 <= x0 or y1 <= y0:
        return source_rgb

    patch = np.asarray(
        crop.convert("RGB").resize((side, side), Image.LANCZOS), dtype=np.float32
    )
    mask = feather_mask(side, feather)
    if person is not None:
        shape = Image.fromarray(person).resize((side, side), Image.BILINEAR)
        mask = np.asarray(shape, np.float32) / 255 * mask
    inside = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    patch, mask = patch[inside], mask[inside]
    region = source_rgb[y0:y1, x0:x1].astype(np.float32)

    if color_match:
        weight = float(mask.sum())
        if weight > 0:
            patch = patch + ((region - patch) * mask[..., None]).sum((0, 1)) / weight

    alpha = (mask * strength)[..., None]
    out = source_rgb.copy()
    out[y0:y1, x0:x1] = np.clip(
        np.rint(region * (1 - alpha) + patch * alpha), 0, 255
    ).astype(np.uint8)
    return out


def _read_track(track):
    """The track record, from the dict a step handed on or its saved .json."""
    if isinstance(track, str):
        from ..locations import load_json_record

        track = load_json_record(track, None, "a track argument")
    if not (
        isinstance(track, dict)
        and isinstance(track.get("source"), dict)
        and isinstance(track.get("frames"), list)
        and "crop_frames" in track
        and "pad_before" in track
    ):
        raise ValueError(
            "paste_face_track needs 'track' as the track record crop_face_track "
            "returned (previous_result:<step>.track, or its saved .json)"
        )
    return track


def paste_face_track(
    clip,
    repaired,
    track,
    feather=0.3,
    color_match=True,
    fps=None,
    source_matte=None,
    repaired_matte=None,
    grow=DEFAULT_GROW,
    soften=DEFAULT_SOFTEN,
):
    """Task command: put repaired face crops back into the clip they came from.

    Args:
        clip: The source video crop_face_track read - frames, an AudioVideo,
            or the path or URL of a video file. Its audio and shots come
            through unchanged, and its frame rate unless `fps` sets one
        repaired: The crops after a face-detail pass, still padded to the
            padded count crop_face_track produced; any frame size
        track: The `track` record crop_face_track returned, or its .json file
        feather: Fraction of the paste's radius that fades out, 0 to 1
        color_match: Match each crop's mean colour to the source's inside the
            mask before blending
        fps: The output's frame rate - omitted or "source" for the clip's
            own, or a number above zero for that rate (#1090). No frames are
            added or dropped for it
        source_matte: Person matte of the crops crop_face_track cut - white is
            the person. With `repaired_matte`, only the person is pasted and
            the background inside the crop stays the source's
        repaired_matte: Person matte of the `repaired` crops
        grow: Pixels of the crop to widen the person mask by
        soften: Pixels of the crop to blur the person mask's edge by
    Returns:
        An AudioVideo: the source frames with the face pasted back where the
        strength is above 0, and the source frame itself where it is 0
    """
    problems = paste_feather_problems(feather) + paste_matte_problems(
        {"source_matte": source_matte, "repaired_matte": repaired_matte}
    )
    if problems:
        raise ValueError("; ".join(message for _, message in problems))
    feather = float(feather)
    problem = source_fps_problem(fps, "paste_face_track")
    if problem is not None:
        raise ValueError(problem)
    if fps == SOURCE_FPS:
        fps = None
    fps = real_number(fps, "fps", "paste_face_track")
    track = _read_track(track)

    if isinstance(clip, str):
        clip = load_audio_video(clip)
    if isinstance(repaired, str):
        repaired = load_audio_video(repaired)
    frames = frames_as_pil_list(clip)
    crops = frames_as_pil_list(repaired)
    if not frames:
        raise ValueError("paste_face_track needs a clip with at least one frame")

    source = track["source"]
    width, height = frames[0].size
    if source.get("frames") != len(frames) or len(track["frames"]) != len(frames):
        raise ValueError(
            f"paste_face_track: the track was made from a clip of "
            f"{source.get('frames')} frames but this clip has {len(frames)} - "
            f"pass the clip crop_face_track tracked"
        )
    if (source.get("width"), source.get("height")) != (width, height):
        raise ValueError(
            f"paste_face_track: the track was made from a "
            f"{source.get('width')}x{source.get('height')} clip but this clip "
            f"is {width}x{height} - pass the clip crop_face_track tracked"
        )
    needed = int(track["crop_frames"])
    if len(crops) < needed:
        raise ValueError(
            f"paste_face_track: 'repaired' has {len(crops)} frames but the "
            f"track's padded crops number {needed} (pad_before "
            f"{track['pad_before']}, {len(frames)} frames, pad_after "
            f"{track.get('pad_after')}) - a repair pass must keep every crop"
        )

    people = None
    if source_matte is not None:
        check_arguments("paste_face_track", grow=grow, soften=soften)
        grow = whole_number(grow, "grow", "paste_face_track")
        soften = real_number(soften, "soften", "paste_face_track")
        people = paste_masks(source_matte, repaired_matte, crops, track, grow, soften)

    before = int(track["pad_before"])
    out, pasted, unmasked = [], 0, 0
    for index, (frame, entry) in enumerate(zip(frames, track["frames"])):
        strength = float(entry.get("strength") or 0.0)
        square = entry.get("crop")
        if strength <= 0 or not square:
            out.append(frame)
            continue
        if people and not people[index].any():
            unmasked += 1
            out.append(frame)
            continue
        rgb = np.asarray(frame.convert("RGB"))
        out.append(
            Image.fromarray(
                paste_crop(
                    rgb,
                    crops[before + index],
                    square,
                    min(strength, 1.0),
                    feather,
                    color_match,
                    people[index] if people else None,
                )
            )
        )
        pasted += 1

    if unmasked:
        warn_unmasked(unmasked, unmasked + pasted)

    emit_log(
        f"paste_face_track: pasted into {pasted} of {len(frames)} frames "
        f"(feather {feather}, color_match {bool(color_match)}, "
        f"person mask {'on' if people else 'off'})"
    )
    # Same frames, one for one, so the clip's sound and shots still hold
    return AudioVideo(
        out,
        getattr(clip, "audio", None),
        getattr(clip, "sample_rate", None),
        fps=fps or getattr(clip, "fps", None),
        shots=carried_shots(clip),
    )
