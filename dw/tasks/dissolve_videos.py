"""Join videos with cross-dissolves, and fade the whole from and to a colour.

`concat_videos` cuts: every seam is a hard edit, which is right for a scene
built from shots that each carry their own sound. A lyrical piece - a nature
film, a montage cut to a score - wants its shots to melt into one another
instead. Each seam here overlaps the tail of one video with the head of the
next by `dissolve_frames`, blending linearly across the overlap, so the result
is shorter than the plain sum by one overlap per seam; the soundtrack, when
every video carries one, is crossfaded over exactly the same span so it stays
in step with the picture. A `fade_in_frames` / `fade_out_frames` pair opens and
closes the piece on `fade_color`, which is what a film does instead of
starting on a full frame.
"""

import logging

import numpy
from PIL import Image

from ..media_types import AudioVideo
from ..shots import measured_num_samples, nested_shots, shot_record
from ..dsp import as_channels_samples
from ..task_domains import dissolve_shortfalls
from ..task_domains import frames_to_samples
from .joins import (
    crossfade_concat,
    fit_joined_audio,
    level_waveforms,
    load_named_inputs,
    reconcile_sample_rates,
    video_names,
)
from .video_utils import check_same_frame_size, extract_frame, frames_of

logger = logging.getLogger("dw")


def dissolve_videos(
    videos,
    dissolve_frames=12,
    fade_in_frames=0,
    fade_out_frames=0,
    fade_color=(0, 0, 0),
    fps=None,
    match_levels=None,
    match_levels_dbfs=None,
    match_levels_lufs=None,
    sample_rate=None,
):
    """Task command: join videos with cross-dissolves at every seam.

    Args:
        videos: The videos to join, in order - frame lists, frame arrays,
            AudioVideos, the path or URL of a video file, or a
            {"location": ...} dict wrapping either (#510). Give each video
            its own entry, as with concat_videos. Every video must be the
            same frame size - unlike a sample-rate mismatch, this task does
            not resize one for you, so a statically-resolvable
            (asset:/output:/literal path) size disagreement is refused at
            validate; one only known at run time still fails there (#504).
            To fit the odd video: `video_frames` to get its frames,
            `resize_rescale` to the target size (`resize_center_crop` squares
            the frame first and then stretches it, distorting a non-square
            target), then `pair_audio(fit="video")` to put its soundtrack
            back before passing it here (#551). Soundtracks at different sample rates
            are not a constraint - see `sample_rate` below
        dissolve_frames: Frames of overlap at each seam. 0 is a hard cut
        fade_in_frames: Frames over which the first video rises out of
            `fade_color`
        fade_out_frames: Frames over which the last video sinks into it
        fade_color: The RGB colour the fades come from and go to
        fps: Frame rate of the videos - required to crossfade audio at a
            dissolve, and ignored when no video carries any
        match_levels: Even the shots' loudness out before joining - "rms"
            for perceived level, "peak" for the loudest sample, "lufs" for
            BS.1770 integrated loudness. Off by
            default; see concat_videos, which has the same pair. Left off, a
            spread wide enough to hear is logged as a warning
        match_levels_dbfs: The level match_levels moves every shot to -
            defaults to -1 dBFS for "peak" and -20 dBFS for "rms". A shot
            that would clip at the target is held at -3 dBFS peak ("rms",
            leaving room for the AAC mux) or -0.5 ("peak") instead,
            reported as a match_levels_held warning, with a per-shot log
            event naming the hold
        match_levels_lufs: The loudness "lufs" moves every shot to
            (default -16 LUFS); as with concat_videos
        sample_rate: The rate the joined soundtrack is at. Shots that come
            from different sources routinely carry different rates, and
            unlike a level jump that difference has no editorial meaning, so
            by default the highest rate among the inputs is chosen and the
            rest are resampled up to it, with a warning naming which - the
            same conversion concat_videos does (#108, #287). Give this to
            pin the target instead

    Returns:
        One AudioVideo; its audio is None unless every input carries a track

    Raises:
        ValueError: If a video is too short to carry its share of the overlaps
    """
    if not isinstance(videos, list) or not videos:
        raise ValueError("dissolve_videos needs a non-empty list of videos")
    if dissolve_frames < 0 or fade_in_frames < 0 or fade_out_frames < 0:
        raise ValueError("dissolve_videos frame counts cannot be negative")

    names, loaded = load_named_inputs(videos)
    # The videos' own frames, never an array copy of them: a film held as
    # float32 several times over ran a 128 GB host out of memory (#2233)
    clips = [frames_of(v) for v in loaded]
    for index, clip in enumerate(clips):
        if not len(clip):
            raise ValueError(f"dissolve_videos: video {index + 1} has no frames")
    check_same_frame_size([[_rgb(clip, 0)] for clip in clips], "dissolve_videos")

    # The rule validate applies to a statically-resolvable input
    # (dw/dissolve_frame_errors.py), here for the frames actually decoded
    lengths = [len(clip) for clip in clips]
    shortfalls = dissolve_shortfalls(lengths, dissolve_frames)
    if shortfalls:
        raise ValueError("; ".join(shortfalls))

    # Where each clip's first frame lands - the start of its dissolve
    frame_starts = [0]
    for length in lengths[:-1]:
        frame_starts.append(frame_starts[-1] + length - dissolve_frames)

    frames = _dissolve_picture(
        clips,
        frame_starts,
        dissolve_frames,
        fade_in_frames,
        fade_out_frames,
        fade_color,
    )
    audio, sample_rate = _dissolve_audio(
        loaded,
        dissolve_frames,
        fps,
        match_levels,
        match_levels_dbfs,
        sample_rate,
        match_levels_lufs,
    )
    audio, written_fps = fit_joined_audio(
        audio, sample_rate, len(frames), fps, loaded, "dissolve_videos"
    )
    shots = _dissolve_shots(
        loaded,
        names,
        frame_starts,
        len(frames),
        written_fps,
        audio,
        sample_rate,
        dissolve_frames,
    )
    logger.info(
        f"Dissolved {len(clips)} videos into {len(frames)} frames "
        f"({dissolve_frames}-frame seams)"
    )
    return AudioVideo(frames, audio, sample_rate, fps=written_fps, shots=shots)


def _dissolve_shots(
    videos,
    names,
    frame_starts,
    total_frames,
    fps,
    audio,
    sample_rate,
    dissolve_frames,
):
    """One shot per video - or, for one that already carries its own, one per
    inner shot - partitioning the dissolved picture and track.

    A dissolve belongs to the shot coming in: each video's own frames map
    onto the joined picture by the exact offset frame_starts[index] gives (a
    dissolve blends in place rather than dropping frames, unlike
    concat_videos' head trim), so an input that is itself an earlier join's
    output keeps its inner seams rather than collapsing to one record
    (#399). `overlap_frames` marks how much of the shot's own head - the
    first inner one, when it nests - is blended with what came before. The
    same dissolve also eats into the *tail* of the video before it: a
    non-nested video's shot already stops at frame_starts[index + 1] (the
    frame the next video's overlap starts blending at), so its recorded
    num_frames excludes the overlap; a nested video's last inner shot must
    be trimmed by the same dissolve_frames to keep that convention, or its
    num_frames runs past where the next shot's start_frame picks up (#405).

    Each shot's `start_sample` is *derived* from its frame offset
    (frames_to_samples), the same rule pair_audio's remeasured_shots uses,
    rather than read off where the crossfade actually landed: summing the
    individually-rounded per-clip lengths a real dissolve measures does not
    equal rounding the cumulative frame count in one step, so the two tools
    disagreed by a sample on a shot whose frames never changed (#401). The
    crossfade itself still blends the real, measured audio - only the
    recorded seam position is derived, so it matches whatever a later
    pair_audio recomputes for the same boundary. A nested video's own inner
    shots get the same treatment (`nested_shots(..., fps=fps)`) rather than
    rescaling their already-rounded stored `start_sample`, which would
    compound the rounding across every join an input has passed through
    (#405).
    """
    total_samples = audio.shape[1] if audio is not None else None
    shots = []
    for index, (video, name) in enumerate(zip(videos, names)):
        inner = getattr(video, "shots", None)
        sample_offset = (
            min(frames_to_samples(frame_starts[index], fps, sample_rate), total_samples)
            if audio is not None and fps
            else None
        )
        if inner:
            nested = nested_shots(
                inner,
                frame_starts[index],
                sample_offset,
                getattr(video, "sample_rate", None),
                sample_rate,
                fps=fps,
            )
            if index and dissolve_frames and nested:
                nested[0]["overlap_frames"] = dissolve_frames
            if dissolve_frames and nested and index < len(videos) - 1:
                nested[-1]["num_frames"] -= dissolve_frames
            # Which input this shot came from - named_shots (dw/shots.py)
            # uses it to place a step's override name on the right shot once
            # an earlier input has nested more than one of its own (#432)
            for shot in nested:
                shot["source_index"] = index
            shots.extend(nested)
        else:
            frame_end = (
                frame_starts[index + 1]
                if index + 1 < len(frame_starts)
                else total_frames
            )
            shot = shot_record(
                name,
                frame_starts[index],
                frame_end - frame_starts[index],
                sample_offset,
            )
            if index and dissolve_frames:
                shot["overlap_frames"] = dissolve_frames
            shot["source_index"] = index
            shots.append(shot)
    measured_num_samples(shots, total_samples)
    return shots


def _dissolve_picture(
    clips, frame_starts, overlap, fade_in_frames, fade_out_frames, fade_color
):
    """The joined film as a list of PIL frames, built one frame at a time.

    A frame no seam or fade touches is the input's own image, as in
    concat_videos. A blended one is float32 only while it is being made, and
    is rounded once, after every seam and fade over it has been applied.
    """
    total = frame_starts[-1] + len(clips[-1])
    fade_in = min(fade_in_frames, total)
    fade_out = min(fade_out_frames, total - fade_in)
    seam_weights = _ramp(overlap, ascending=True)
    in_weights = _ramp(fade_in, ascending=True)
    out_weights = _ramp(fade_out, ascending=False)
    color = (
        numpy.asarray(fade_color, dtype=numpy.float32) if fade_in or fade_out else None
    )

    frames = []
    for position in range(total):
        # Every (clip, frame of it) landing here - two or more in a seam
        sources = [
            (clip, position - start)
            for clip, start in zip(clips, frame_starts)
            if 0 <= position - start < len(clip)
        ]
        if position < fade_in:
            fade = in_weights[position : position + 1]
        elif position >= total - fade_out:
            fade = out_weights[position - (total - fade_out) :][:1]
        else:
            fade = None

        clip, offset = sources[0]
        if len(sources) == 1 and fade is None:
            frames.append(_rgb(clip, offset))
            continue

        value = _float_frame(clip, offset)
        for clip, offset in sources[1:]:
            weight = seam_weights[offset : offset + 1]
            value = _blend(value, _float_frame(clip, offset), weight)
        if fade is not None:
            value = _blend(color, value, fade)
        frames.append(Image.fromarray(value[0].round().astype(numpy.uint8)))
    return frames


def _rgb(clip, index):
    """One frame as an RGB PIL image; one that already is, is not copied."""
    image = extract_frame(clip, index)
    return image if image.mode == "RGB" else image.convert("RGB")


def _float_frame(clip, index):
    """One frame as a (1, height, width, 3) float32 array, for blending."""
    return numpy.asarray(_rgb(clip, index), dtype=numpy.float32)[numpy.newaxis]


def _ramp(count, ascending):
    """Blend weights that never sit on 0 or 1, so no frame is a bare copy of
    either side - the seam's first frame already carries some of the incoming
    picture and its last still carries some of the outgoing one."""
    weights = (numpy.arange(count, dtype=numpy.float32) + 1) / (count + 1)
    return weights if ascending else 1 - weights


def _blend(from_frames, to_frames, weights):
    weights = weights.reshape(-1, 1, 1, 1)
    return from_frames * (1 - weights) + to_frames * weights


def _dissolve_audio(
    videos,
    dissolve_frames,
    fps,
    match_levels=None,
    match_levels_dbfs=None,
    sample_rate=None,
    match_levels_lufs=None,
):
    """Crossfade every video's track over the seams' own span."""
    tracks = [v for v in videos if isinstance(v, AudioVideo) and v.audio is not None]
    if len(tracks) != len(videos):
        if tracks:
            logger.warning(
                "dissolve_videos: some videos carry no audio - the result is silent"
            )
        return None, None
    if fps is None and dissolve_frames:
        raise ValueError("dissolve_videos needs 'fps' to crossfade audio at a dissolve")

    names = video_names(videos)
    track_names = [
        name
        for name, video in zip(names, videos)
        if isinstance(video, AudioVideo) and video.audio is not None
    ]
    waveforms, sample_rate = reconcile_sample_rates(
        "dissolve_videos",
        tracks,
        track_names,
        [as_channels_samples(v.audio) for v in tracks],
        sample_rate,
    )
    crossfade_ms = dissolve_frames / fps * 1000 if dissolve_frames else 0
    waveforms = level_waveforms(
        "dissolve_videos",
        waveforms,
        match_levels,
        match_levels_dbfs,
        track_names,
        sample_rate,
        match_levels_lufs,
    )
    return crossfade_concat(waveforms, sample_rate, crossfade_ms), sample_rate
