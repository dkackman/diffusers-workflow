"""The video and frame task commands' handlers.

Split from `dw/tasks/task.py` (#790), which had grown past the module-size
ceiling with every handler in one file. These are the commands that cut,
join, fit and re-frame video: joining shots (with the audio generated beside
them), frame runs and grids, long-video windows, fitting a clip to a model's
working size and back (#603), stabilizing, and the face-track crop and paste.

Each handler imports its implementation on use, as task.py's did - the video
modules pull in av and numpy, a cost a workflow that never edits video
should not pay at startup. `dw/tasks/task.py` imports this module, which is
what registers its commands (`docs/TASKS.md` *Adding a task*).
"""

import logging

from .registry import register_command
from ..task_domains import (
    FINITE,
    FIT_FILLS,
    FIT_MODES,
    JOIN_WINDOWS_CURVES,
    NON_NEGATIVE,
    NON_POSITIVE,
    POSITIVE,
    fit_to_model_errors,
    join_windows_errors,
    restore_to_source_errors,
    window_video_errors,
)
from ..face_paste_rules import paste_face_track_errors, paste_matte_problems
from ..task_problems import (
    FACE_SELECT_CHOICES,
    INGREDIENTS_FITS,
    INGREDIENTS_LAYOUTS,
    export_timeline_errors,
    face_drift_errors,
    face_track_errors,
    ingredients_grid_errors,
    paste_into_box_errors,
    stills_to_video_errors,
)

logger = logging.getLogger("dw")


@register_command(
    "concat_videos",
    cost={"fixed_seconds": 2, "per_input_second": 0.5},
    implementation="dw.tasks.concat_videos.concat_videos",
    domains={
        "trim_frames": NON_NEGATIVE,
        "crossfade_ms": NON_NEGATIVE,
        "audio_bleed_ms": NON_NEGATIVE,
        "audio_bleed_gain_db": FINITE,
        "match_levels_dbfs": FINITE,
        "match_levels_lufs": NON_POSITIVE,
        "seam_fade_ms": NON_NEGATIVE,
        "fps": POSITIVE,
        "sample_rate": POSITIVE,
    },
    media_arguments=("videos",),
)
def _handle_concat_videos(task, arguments, previous_pipelines):
    """Concatenate videos - and the audio generated with them - into one"""
    logger.debug("Concatenating videos")
    from .concat_videos import concat_videos

    return concat_videos(**arguments)


@register_command(
    "dissolve_videos",
    cost={"fixed_seconds": 2, "per_input_second": 0.3},
    implementation="dw.tasks.dissolve_videos.dissolve_videos",
    domains={
        "dissolve_frames": NON_NEGATIVE,
        "fade_in_frames": NON_NEGATIVE,
        "fade_out_frames": NON_NEGATIVE,
        "match_levels_dbfs": FINITE,
        "match_levels_lufs": NON_POSITIVE,
        "fps": POSITIVE,
    },
    media_arguments=("videos",),
)
def _handle_dissolve_videos(task, arguments, previous_pipelines):
    """Join videos with cross-dissolves, fading the whole from and to a colour"""
    logger.debug("Dissolving videos")
    from .dissolve_videos import dissolve_videos

    return dissolve_videos(**arguments)


@register_command(
    "export_timeline",
    cost={"fixed_seconds": 2, "per_input_second": 0.0},
    implementation="dw.tasks.timeline_export.export_timeline",
    summary=(
        "Write a joined video's shots as an editable OpenTimelineIO .otioz "
        "bundle (DaVinci Resolve 18.5+), one clip per shot."
    ),
    parameter_descriptions={
        "video": "The joined video - an asset:/output: reference or a path to a stored file, never previous_result: (export in a second job).",
        "sources": "One stored file per shot, in order, for each clip to point at its own file (not previous_result:); default the shots' spans of video.",
        "shots": "Shot records; else the video's own from the run manifest, else the whole file is one clip.",
        "name": "The timeline's name.",
    },
    media_arguments=("sources",),
    static_check=export_timeline_errors,
    result_content_type="application/x-otioz",
)
def _handle_export_timeline(task, arguments, previous_pipelines):
    """Write a joined video's shots as an OpenTimelineIO bundle"""
    logger.debug("Exporting a timeline")
    from .timeline_export import export_timeline

    return export_timeline(**arguments)


@register_command(
    "join_into_song",
    cost={"fixed_seconds": 8, "per_input_second": 0},
    implementation="dw.tasks.join_into_song.join_into_song",
    domains={
        "cue_seconds": NON_NEGATIVE,
        "duck_delay_ms": NON_NEGATIVE,
        "duck_db": NON_POSITIVE,
        "duck_ramp_ms": NON_NEGATIVE,
        "dialogue_target_lufs": FINITE,
        "fps": POSITIVE,
    },
)
def _handle_join_into_song(task, arguments, previous_pipelines):
    """Join dialogue shots and song shots into one video over the unbroken song"""
    logger.debug("Joining dialogue into a song")
    from .join_into_song import join_into_song

    return join_into_song(**arguments)


@register_command(
    "video_frames",
    cost={"fixed_seconds": 1, "per_input_second": 0.6},
    implementation="dw.tasks.video_utils.frames_as_array",
    result_kind="video",
)
def _handle_video_frames(task, arguments, previous_pipelines):
    """The frames of a generated video, as one array a later step can condition on"""
    logger.debug("Extracting video frames")
    from .video_utils import frames_as_array

    return frames_as_array(**arguments)


@register_command(
    "loop_frames",
    cost={"fixed_seconds": 1, "per_input_second": 0.7},
    implementation="dw.tasks.video_utils.loop_frames",
    domains={"num_frames": POSITIVE},
    whole_numbers=("num_frames",),
)
def _handle_loop_frames(task, arguments, previous_pipelines):
    """Repeat a still or a short clip into a run of a given length"""
    logger.debug("Looping frames")
    from .video_utils import loop_frames

    return loop_frames(**arguments)


@register_command(
    "stills_to_video",
    cost={"fixed_seconds": 6, "per_input_second": 0},
    implementation="dw.tasks.video_utils.stills_to_video",
    domains={"fps": POSITIVE, "width": POSITIVE, "height": POSITIVE},
    whole_numbers=("width", "height"),
    static_check=stills_to_video_errors,
    media_arguments=("images",),
)
def _handle_stills_to_video(task, arguments, previous_pipelines):
    """Hold each still for a duration, as one silent clip"""
    logger.debug("Holding stills into a clip")
    import numpy

    from .image_utils import load_rgb_images
    from .video_utils import stills_to_video

    # Read the stills as ingredients_grid reads its images; arrays are
    # already pixels and pass through
    images = arguments.get("images")
    if isinstance(images, (list, tuple)):
        stills = []
        for item in images:
            if isinstance(item, numpy.ndarray):
                stills.append(item)
                continue
            loaded = load_rgb_images(item)
            if not loaded:
                raise ValueError(
                    "stills_to_video: an entry of 'images' resolved to no "
                    "image - check the reference"
                )
            # An entry that resolves to several images (a step that made
            # num_images_per_prompt > 1) contributes them in order, as
            # ingredients_grid reads the same input
            stills.extend(loaded)
        arguments["images"] = stills
    elif not isinstance(images, numpy.ndarray):
        arguments["images"] = load_rgb_images(images)
    return stills_to_video(**arguments)


@register_command(
    "window_video",
    cost={"fixed_seconds": 4, "per_input_second": 0},
    implementation="dw.tasks.windows.window_video",
    domains={
        "index": NON_NEGATIVE,
        "num_frames": POSITIVE,
        "overlap": NON_NEGATIVE,
        "fps": POSITIVE,
    },
    whole_numbers=("index", "num_frames", "overlap"),
    static_check=window_video_errors,
)
def _handle_window_video(task, arguments, previous_pipelines):
    """Cut one overlapping, fixed-length window out of a long video"""
    logger.debug("Cutting a video window")
    from .windows import window_video

    return window_video(**arguments)


@register_command(
    "fit_to_model",
    cost={"fixed_seconds": 1, "per_input_second": 0.3},
    implementation="dw.tasks.fit.fit_to_model",
    summary=(
        "Fit a video into a model's working size and frame count - letterbox, "
        "stretch or crop - with a record restore_to_source reads to undo it, "
        "and in letterbox mode a mask of the bars for a masked edit to "
        "outpaint."
    ),
    parameter_descriptions={
        "video": (
            "The source - an earlier step's video, or an asset:/output: "
            "reference. Its fps is kept; its soundtrack is not."
        ),
        "width": "The model's working width in pixels.",
        "height": "The model's working height in pixels.",
        "num_frames": (
            "The model's frame count. A longer source is cut to its first "
            "num_frames frames; a shorter one holds its last frame."
        ),
        "mode": (
            "letterbox (scale to fit, centred on black or on what 'fill' "
            "paints; also returns 'mask', white over the bars and black over "
            "the picture), stretch (resize "
            "to fill exactly) or crop (scale to fill, centre-crop). crop is also "
            "how to reframe a clip to another aspect (16:9 to 9:16) - see "
            'TASKS.md "Reframe to another aspect".'
        ),
        "downscale": (
            "Fit into width/downscale x height/downscale instead, default 1 - "
            "2 when width/height are a 2x model's output size. Both must be "
            "divisible by it; the fit record's model size is the divided one."
        ),
        "align": (
            "Letterbox only: snap the picture's box to multiples of this many "
            "pixels (a masked model's cell size), default 1 (no snap). The "
            "source is centre-cropped by the few pixels the snap costs. Width "
            "and height (after downscale) must be divisible by it."
        ),
        "fill": (
            "Letterbox only: what the bars start as, default black. edge "
            "extends the picture's outermost rows and columns across the bars, "
            "blurred more the further they run from the box; blur scales the "
            "picture to fill the canvas, centre-crops and heavily blurs it "
            "under the box; grey paints them flat RGB 128, the empty plate a "
            "LoRA trained to fill mid-grey (such as ReFrame) expects. Only "
            "pixels outside the box change - the box, "
            "mask and align are the same for every fill."
        ),
    },
    domains={
        "width": POSITIVE,
        "height": POSITIVE,
        "num_frames": POSITIVE,
        "downscale": POSITIVE,
        "align": POSITIVE,
    },
    whole_numbers=("width", "height", "num_frames", "downscale", "align"),
    choices={"mode": FIT_MODES, "fill": FIT_FILLS},
    static_check=fit_to_model_errors,
    outputs=("video", "fit", "mask (letterbox mode only)"),
)
def _handle_fit_to_model(task, arguments, previous_pipelines):
    """Fit a video into a model's working size and frame count"""
    logger.debug("Fitting a video to the model")
    from .fit import fit_to_model

    return fit_to_model(**arguments)


@register_command(
    "restore_to_source",
    cost={"fixed_seconds": 1, "per_input_second": 0.4},
    implementation="dw.tasks.fit.restore_to_source",
    summary=(
        "Put a model's output for a fit_to_model video back at the source's "
        "size (times the model's scale, inferred) and frame count, and with "
        'fps: "source" at its frame rate. A letterbox fitted with align > 1 '
        "kept only the record's source_box, so it returns that size, a few "
        "pixels under the source's."
    ),
    parameter_descriptions={
        "video": (
            "The model's output for the fitted video, at the fitted size or a "
            "uniform multiple of it - 2x restores to twice the source."
        ),
        "fit": (
            "The record fit_to_model returned - previous_result:<step>.fit, or "
            "its saved .json. A crop fit, or a letterbox fit with align > 1, "
            "restores only the part it kept (source_box), at the source's "
            "pixel density. That size can be odd; a saved video grows an odd "
            "side by one pixel."
        ),
        "fps": (
            "The restored video's frame rate. Omitted, the input video's. "
            '"source" is the rate the source had when it was fitted (the fit '
            "record's source_fps), for a fixed edit whose output has to line "
            "up frame for frame with its source; a source with no rate, or a "
            "record saved without one, falls back to the input video's. A "
            "number above zero is that rate. No frames are added or dropped."
        ),
    },
    media_arguments=("fit",),
    static_check=restore_to_source_errors,
)
def _handle_restore_to_source(task, arguments, previous_pipelines):
    """Put a fitted video back at its source's size and length"""
    logger.debug("Restoring a video to its source")
    from .fit import restore_to_source

    return restore_to_source(**arguments)


@register_command(
    "join_windows",
    cost={"fixed_seconds": 1, "per_input_second": 0.6},
    implementation="dw.tasks.windows.join_windows",
    parameter_descriptions={
        "fps": (
            'The joined video\'s frame rate. Omitted or "source", the rate '
            "the source's file was read at; a number above zero is that rate. "
            "No frames are added or dropped, and the source's audio is put "
            "back over the frames at this rate."
        ),
    },
    domains={"num_frames": POSITIVE, "overlap": NON_NEGATIVE},
    whole_numbers=("num_frames", "overlap"),
    choices={"curve": JOIN_WINDOWS_CURVES},
    static_check=join_windows_errors,
    media_arguments=("source", "videos"),
)
def _handle_join_windows(task, arguments, previous_pipelines):
    """Blend processed overlapping windows back into one video the source's length"""
    logger.debug("Joining video windows")
    from .windows import join_windows

    return join_windows(**arguments)


@register_command(
    "frame_grid",
    cost={"fixed_seconds": 1, "per_input_second": 0.3},
    implementation="dw.tasks.video_utils.frame_grid",
    domains={"count": POSITIVE, "columns": POSITIVE, "tile_width": POSITIVE},
    whole_numbers=("count", "columns", "tile_width"),
)
def _handle_frame_grid(task, arguments, previous_pipelines):
    """Tile evenly sampled frames of a video into one contact-sheet image"""
    logger.debug("Building frame grid")
    from .video_utils import frame_grid

    return frame_grid(**arguments)


@register_command(
    "ingredients_grid",
    cost={"fixed_seconds": 1, "per_input_second": 0},
    implementation="dw.tasks.image_utils.ingredients_grid",
    domains={
        "width": POSITIVE,
        "height": POSITIVE,
        "gap": NON_NEGATIVE,
        "max_images": POSITIVE,
    },
    whole_numbers=("width", "height", "gap", "max_images"),
    choices={"layout": INGREDIENTS_LAYOUTS, "fit": INGREDIENTS_FITS},
    static_check=ingredients_grid_errors,
)
def _handle_ingredients_grid(task, arguments, previous_pipelines):
    """Lay individual images out as one reference sheet"""
    logger.debug("Building ingredients grid")
    from .image_utils import ingredients_grid

    return ingredients_grid(**arguments)


@register_command(
    "stabilize_video",
    cost={"fixed_seconds": 1, "per_input_second": 1.2},
    implementation="dw.tasks.stabilize.stabilize_video",
    domains={"smooth": FINITE},
    whole_numbers=("smooth",),
    media_arguments=("clip",),
)
def _handle_stabilize_video(task, arguments, previous_pipelines):
    """Remove a generated clip's accumulated framing drift"""
    logger.debug("Stabilizing video")
    from .stabilize import stabilize_video

    return stabilize_video(**arguments)


@register_command(
    "crop_face_track",
    implementation="dw.tasks.face_track.crop_face_track",
    consumes_device=True,
    required_weights="dw.tasks.face_track.required_weights",
    summary=(
        "Follow one face through a clip and crop a steady square around it, "
        "with a per-frame record of the box and a face-detail strength."
    ),
    parameter_descriptions={
        "clip": (
            "Video to track - a file path, an asset:/output: reference, or an "
            "earlier step's video. A clip that records its shots resets the "
            "track at each boundary."
        ),
        "crop_size": "Side of every crop in pixels; a multiple of `multiple`.",
        "padding": (
            "Space added around the face on each side, as a fraction of its "
            "size (0 to 3)."
        ),
        "gate_full": (
            "Face width over frame width at or below which a frame's strength is 1."
        ),
        "gate_zero": (
            "Face width over frame width at or above which a frame's strength "
            "is 0; must exceed gate_full."
        ),
        "min_confidence": "Detector score below which a detection is ignored.",
        "modulus": (
            "The crop count is padded to modulus * n + remainder frames - the "
            "frame grid of the model the crops feed; 8 with remainder 1 is "
            "LTX's 8n+1."
        ),
        "remainder": "The padded count's remainder, from 0 to modulus - 1.",
        "multiple": (
            "crop_size must be a multiple of this - the model's frame-size "
            "step (32 for LTX)."
        ),
        "min_frames": (
            "Refuse the clip when its padded crop count is below this - the "
            "fewest frames the model the crops feed takes. No check when unset."
        ),
        "max_frames": (
            "Refuse the clip when its padded crop count is above this - the "
            "most frames the model the crops feed takes. No check when unset."
        ),
        "fps": (
            "Refuse the clip unless its frame rate is this, within 0.01 - the "
            "rate the model the crops feed generates at. No check when unset."
        ),
        "select": (
            "Which face a track starts on, at frame 0 and at each shot start "
            "or cut: largest (the biggest box; the default), centre (nearest "
            "the frame centre), left, right, or confident (the detector's "
            "highest score). Only detections scoring within 0.25 of that "
            "frame's best are considered."
        ),
        "detector_repo": "Hugging Face repo holding the YuNet face detector.",
        "detector_file": "The .onnx file in detector_repo.",
    },
    domains={
        "crop_size": POSITIVE,
        "padding": NON_NEGATIVE,
        "gate_full": POSITIVE,
        "gate_zero": POSITIVE,
        "min_confidence": POSITIVE,
        "modulus": POSITIVE,
        "remainder": NON_NEGATIVE,
        "multiple": POSITIVE,
        "min_frames": POSITIVE,
        "max_frames": POSITIVE,
        "fps": POSITIVE,
    },
    whole_numbers=("modulus", "remainder", "multiple", "min_frames", "max_frames"),
    choices={"select": FACE_SELECT_CHOICES},
    static_check=face_track_errors,
    media_arguments=("clip",),
    result_content_type="video/mp4",
    outputs=("crops", "track"),
)
def _handle_crop_face_track(task, arguments, previous_pipelines):
    """Crop a steady square around the one face a clip follows"""
    logger.debug("Tracking a face")
    from .face_track import crop_face_track

    return crop_face_track(device=task.device_for(arguments), **arguments)


@register_command(
    "analyze_face_drift",
    implementation="dw.tasks.face_drift.analyze_face_drift",
    returns="json",
    consumes_device=True,
    required_weights="dw.tasks.face_drift.required_weights",
    summary=(
        "Measure, per shot, how close the faces in a clip are to a reference "
        "face (SFace cosine similarity), and name the shots to look at."
    ),
    parameter_descriptions={
        "video": "Video to measure - an asset:/output: reference, a path, or an earlier step's video.",
        "reference": (
            "Picture of the face to hold, such as the cast portrait. The "
            "largest face is used when it holds several; one with none is refused."
        ),
        "shots": "Shot records to measure; else the video's own, else the whole file.",
        "threshold": (
            "Median cosine similarity below which a shot is a face_drift "
            "finding, from -1 to 1; 0.363 is OpenCV's SFace threshold."
        ),
        "samples_per_shot": "Frames read from each shot, evenly spaced (1 to 64).",
    },
    domains={"threshold": FINITE, "samples_per_shot": POSITIVE},
    whole_numbers=("samples_per_shot",),
    media_arguments=("reference",),
    still_arguments=("reference",),
    static_check=face_drift_errors,
    outputs=(
        "measurements",
        "findings",
        "rules_applied",
        "shots_source",
        "scored_from",
        "notes",
    ),
)
def _handle_analyze_face_drift(task, arguments, previous_pipelines):
    """Measure how close each shot's faces are to a reference face"""
    logger.debug("Analyzing face drift")
    from .face_drift import analyze_face_drift

    return analyze_face_drift(device=task.device_for(arguments), **arguments)


@register_command(
    "paste_face_track",
    cost={"fixed_seconds": 2, "per_input_second": 4},
    implementation="dw.tasks.face_track.paste_face_track",
    summary=(
        "Blend repaired face crops back into the clip crop_face_track tracked, "
        "feathered and scaled by each frame's strength, keeping its audio. "
        "Given person mattes of the original and the redrawn crops, only the "
        "person is pasted."
    ),
    parameter_descriptions={
        "clip": (
            "The source video crop_face_track tracked - a file path, an "
            "asset:/output: reference, or an earlier step's video. Its audio "
            "and shots are kept, and its frame rate unless 'fps' sets one."
        ),
        "repaired": (
            "The crops after a face-detail pass, still padded to the count "
            "crop_face_track produced."
        ),
        "track": (
            "The track record crop_face_track returned - "
            "previous_result:<step>.track, or its saved .json."
        ),
        "feather": "Fraction of the paste's radius that fades out (0 to 1).",
        "color_match": (
            "Match each crop's mean colour to the source inside the mask "
            "before blending."
        ),
        "fps": (
            'The repaired video\'s frame rate. Omitted or "source", the '
            "clip's own; a number above zero is that rate. No frames are "
            "added or dropped."
        ),
        "source_matte": (
            "Person matte of the original crops (white is the person), made "
            "from the crops crop_face_track returned: the same frame count and "
            "size. Off by default; needs 'repaired_matte'. Given both, only "
            "the person is pasted, and the background inside the crop stays "
            "the source's."
        ),
        "repaired_matte": (
            "Person matte of the redrawn crops, made from the clip given as "
            "'repaired': the same frame count and size. Off by default; needs "
            "'source_matte'."
        ),
        "grow": (
            "Whole pixels to widen the person mask by, measured on the crop "
            "(default 8). Only with both mattes."
        ),
        "soften": (
            "Blur radius of the person mask's edge, in pixels measured on the "
            "crop (default 6). Only with both mattes."
        ),
    },
    domains={
        "feather": NON_NEGATIVE,
        "grow": NON_NEGATIVE,
        "soften": NON_NEGATIVE,
    },
    whole_numbers=("grow",),
    static_check=paste_face_track_errors,
    media_arguments=("clip", "repaired", "track", "source_matte", "repaired_matte"),
    result_content_type="video/mp4",
)
def _handle_paste_face_track(task, arguments, previous_pipelines):
    """Blend repaired face crops back into the clip they were cut from"""
    logger.debug("Pasting a face track")
    from .face_track import paste_face_track

    # A grow or soften given without mattes reaches the function as a value
    # like its own default, so the pairing is asked of what the step gave
    problems = paste_matte_problems(arguments)
    if problems:
        raise ValueError("; ".join(message for _, message in problems))
    return paste_face_track(**arguments)


@register_command(
    "paste_into_box",
    cost={"fixed_seconds": 1, "per_input_second": 1.4},
    implementation="dw.tasks.paste_box.paste_into_box",
    summary=(
        "Put a source clip back inside a box of a generated clip - the "
        "original pixels inside a letterbox outpaint - feathered at the box's "
        "edges, keeping the generated clip's audio and fps."
    ),
    parameter_descriptions={
        "generated": (
            "The generated clip - an earlier step's video, or an asset:/"
            "output: reference. Kept as it is outside the box; its audio, fps "
            "and shots are the result's."
        ),
        "source": (
            "The clip to paste back, one frame per generated frame - the "
            "video fit_to_model was given."
        ),
        "content_box": (
            "Where the source goes: a box {x, y, w, h} in the generated "
            "clip's pixels, or fit_to_model's record (previous_result:<step>"
            ".fit, or its saved .json), whose content_box and source_box it "
            "reads."
        ),
        "feather": (
            "Pixels of linear blend inside the box's edges, default 16; 0 is a "
            "hard edge. Below half the box's shorter side. An edge on the "
            "frame's own edge gets no blend."
        ),
    },
    domains={"feather": NON_NEGATIVE},
    whole_numbers=("feather",),
    static_check=paste_into_box_errors,
    media_arguments=("generated", "source", "content_box"),
    result_content_type="video/mp4",
)
def _handle_paste_into_box(task, arguments, previous_pipelines):
    """Put a source clip back inside a box of a generated clip"""
    logger.debug("Pasting into a box")
    from .paste_box import paste_into_box

    return paste_into_box(**arguments)
