"""Shot boundaries a joined video carries: where each input landed in it.

A step that joins shots - `concat_videos`, `dissolve_videos`, a chained
pipeline - knows exactly where every seam fell, in frames and in samples, and
used to throw that away: a consumer checking a cut had to re-derive the seams
from arguments, and a shot whose track ran 267 samples long drifted the rest
of the cut with nothing saying where (#378). The join now records one entry
per shot on the `AudioVideo` it returns (`AudioVideo.shots`), the step's
manifest entry carries them, and `get_gallery_metadata` reads them back.

A shot is a dict:

- `name` - which input it was: `shot@<key>` when the step named a `for_each`
  member, else the path it was given, else `video N` / `segment N`; a member
  that nested several shots qualifies theirs: `shot@<key>: segment N` (#670)
- `start_frame`, `num_frames` - its place on the joined picture. The shots
  partition the frames: the counts add up to the file's frame count
- `start_sample`, `num_samples` - its place on the joined track, *measured*
  from the waveform the join built rather than derived from the frame
  numbers, so an overrun shows up as a count that disagrees with the frames'.
  None when the video has no track, or when the track is one the join did
  not build shot by shot (a chain's `match_audio`)
- `overlap_frames` - a dissolve's head: the frames at its start that are
  blended with the shot before it
- `hard_cut` - `concat_videos` marks it `True` on the shot it starts at every
  seam it itself draws (never the first shot, which has no seam before it) -
  a cut meant as a cut, which `seam_frame_jump` (`dw/assessment_rules.py`)
  reads to stay quiet there. A chained pipeline's inner segments leave it
  unset, since continuity is expected between them
- `seam_fade_ms` - set beside `hard_cut` on the shot that opens a seam
  `concat_videos` butt-joined with the caller's `seam_fade_ms` fade, as the fade `joins`
  realized (clamped to the material, so it can be under the ask), so
  `seam_hole` (`dw/assessment_rules.py`) does not blame content for the dip
  that was asked for (#659). Absent where no fade was requested or applied
- `audio_bleed_ms` - set on the shot that opens a seam `concat_videos` bled the
  outgoing tail over, as realized (clamped to the material). Such a seam
  carries it *instead of* `hard_cut`: the picture is still a cut, but the
  audio is not a butt join (#783). `seam_frame_jump` stays quiet there too
- `crossfade_ms`, `trim_frames` - set on each shot a chain's seam opens: the
  head frames trimmed and the equal-power crossfade as realized (clamped to the
  trimmed head's audio; absent when no audio was blended). `seam_hole` reads
  `crossfade_ms` as it does `seam_fade_ms` (#660). `trimmed_shots` drops every
  seam attribute from a shot its cut falls inside: that seam is not in the
  kept span (#674)
- `quiet_by_design` - never set by a join: a caller writes it `true` in the
  `shots=` it hands `analyze_shots`/`analyze_seams` on a shot that is quiet on
  purpose (dead air held for effect, a quiet closing beat). `shot_level_spread`
  leaves the shot out of its loudest/quietest pick and `seam_level_step` skips
  every seam touching it, each listed in `rules_skipped` with
  `reason: "quiet_by_design"`; concat_videos' inner_level_step warning leaves
  it out too (`is_quiet_by_design`, #1968). A shot-wide flag, not a seam
  attribute, so every copy, rescale, nest and trim keeps it
- `segment_file` - a chain run with `save_segments` and `keep_segments` names
  each segment's file on its shot, as written (a rerun's '-2' dedupe
  included), beside the take - how `chain_repair_cut` finds them (#1169)
- `planned_segments` - every shot of a chain's take carries its plan's segment
  count, which a probe's take (`stop_after`) falls short of
- `measures` - every checked segment's shot of a chain with `check` on carries
  its kept attempt's measures, `{name: {value, ceiling, bound, warn_only,
  failed}}`: the ceiling in force (null when none), `bound` "max" or "min"
  (`audio_dbfs`, mirrored from its top-level key, and `words`, its similarity
  against `words_similarity_min`), and `failed` the check's verdict. Segment 1
  carries only what it measured; check off, or a resumed shot, has no key (#1474)

Every other `AudioVideo` constructor either carries the list (same frames),
rescales it (`interpolate_frames`; its `refill: "held"` carries it, the
frame count unchanged), re-measures the sample side for a new
track (`pair_audio`, and `join_windows`, which builds its frame side from the
windows and puts the source's track back whole, #601), or builds a video with
no shots at all (a decode, a face-track crop, or `window_video`'s one window
of a longer source, #601), or clips the list to a kept span
(`trim_video`, via `trimmed_shots` with `track=` the cut track: each measured
sample span is clipped and re-based to it, an unmeasured one stays null (#2323);
a clip with no shots carries one spanning the kept frames, #627).
`change_speed` moves each boundary to the frame that now shows it
(`retimed_shots`), and `reverse_video` turns the list round, each seam's
attributes going to the shot that now opens it (`reversed_shots`).
`restore_to_source` clips the source's list, handed over in `fit_to_model`'s
record, to the frames it keeps: the model output between them is a decode with
none (#2212). `chain_repair_splice` builds its list from the take's: the repaired span
becomes one `(repaired)` shot and the shot after it starts where the take
resumes (#1169). `replace_cuts` carries the take's list: its frame count is
the take's. `paste_into_box` carries the generated clip's: it changes
pixels inside a box, never the frame count (#1066). `tests/test_shots.py` fails on a constructor site nobody decided for.

`Result.save` keeps each file's shots as plain data in `saved_shots` (path ->
shots), so a step cache hit's stripped copy still reports them. The manifest
entry and `step_end` carry them renamed `shot@<key>` from the step's `videos`
references (`step_shots`). The mp4 itself carries nothing: the record lives in
the manifest and on the artifact, not in the file.
"""

import bisect
import copy

from .events import emit_warning
from .for_each import is_member_name
from .references import PREVIOUS_RESULT, ref_name
from .task_domains import frames_to_samples


def is_cut_shot(shot):
    """Whether a shot record opens with a picture cut: `hard_cut`, or
    `audio_bleed_ms`, which a bled seam carries instead of it (#783)."""
    return bool(shot.get("hard_cut")) or shot.get("audio_bleed_ms") is not None


def is_quiet_by_design(shot):
    """Whether a shot record is marked `quiet_by_design: true` - quiet on
    purpose, so the level rules (`shot_level_spread`, `seam_level_step`)
    and concat_videos' inner_level_step warning leave it out (#1968)."""
    return isinstance(shot, dict) and shot.get("quiet_by_design") is True


def shot_record(
    name, start_frame, num_frames, start_sample=None, num_samples=None, **extra
):
    """One shot's entry, in the key order the manifest shows."""
    record = {
        "name": name,
        "start_frame": int(start_frame),
        "num_frames": int(num_frames),
        "start_sample": None if start_sample is None else int(start_sample),
        "num_samples": None if num_samples is None else int(num_samples),
    }
    record.update(extra)
    return record


def carried_shots(source):
    """The shots of a video whose frames a step kept one for one, copied."""
    shots = getattr(source, "shots", None)
    return copy.deepcopy(shots) if shots else None


def without_samples(shots):
    """The shots with their sample side cleared - a track that is gone."""
    return [{**shot, "start_sample": None, "num_samples": None} for shot in shots]


def rescaled_shots(shots, multiplier, cuts=(), early=0):
    """The shots of a video whose frames were multiplied by interpolation.

    N frames become (N - 1) * multiplier + 1: every frame but the last gains
    multiplier - 1 frames after it. A shot starting at frame s now starts at
    s * multiplier, and the last shot keeps the one frame nothing follows.
    Interpolation drops the track, so the sample side goes with it.

    `cuts` are the source frames that open a new shot after a hard cut, and
    `early` how many output frames before s * multiplier the picture changes
    there: the record changes shot where the picture does (#1952).
    """
    if not shots:
        return None
    total = sum(shot["num_frames"] for shot in shots)

    def boundary(frame):
        return frame * multiplier - (early if frame in cuts else 0)

    rescaled = []
    for shot in shots:
        start = boundary(shot["start_frame"])
        end = shot["start_frame"] + shot["num_frames"]
        new_end = (end - 1) * multiplier + 1 if end == total else boundary(end)
        entry = {
            **shot,
            "start_frame": start,
            "num_frames": new_end - start,
            "start_sample": None,
            "num_samples": None,
        }
        if shot.get("overlap_frames"):
            entry["overlap_frames"] = shot["overlap_frames"] * multiplier
        rescaled.append(entry)
    return rescaled


def remeasured_shots(shots, fps, sample_rate, total_samples):
    """The shots of a video laid over a new track by pair_audio.

    The frame side is unchanged. The new track was not built shot by shot, so
    each shot's samples are the stretch of the track its frames play over: a
    shot starts at start_frame / fps seconds, and the last one runs to the end
    of the track as written - with `fit: "video"` that is the fitted length.
    Without a frame rate there is no way to place a frame on the track, so the
    sample side is cleared rather than guessed.

    This deliberately makes the last shot the one place `num_samples` can
    disagree with `round(num_frames * sample_rate / fps)` (#423): every other
    boundary is a frame position rounded onto the new rate, but the last one
    is the track's actual end, whatever the audio chain that built it (a
    resample, a mix, a normalize) landed on - usually the same figure, but a
    sample or two off is rounding slop, not a dropped or invented sample.
    `pair_audio` already warns separately (`audio_video_length_mismatch`,
    `audio_padded_to_video`, `audio_trimmed_to_video`) when a track disagrees
    with its video by more than a frame's worth, so a real overrun is never
    silent; this is only ever the sub-frame remainder landing on the last
    shot instead of being unaccounted for.
    """
    if not shots:
        return None
    if not fps or not sample_rate or total_samples is None:
        return without_samples(shots)
    starts = [
        min(int(round(shot["start_frame"] / fps * sample_rate)), total_samples)
        for shot in shots
    ]
    ends = starts[1:] + [total_samples]
    return [
        {**shot, "start_sample": start, "num_samples": max(end - start, 0)}
        for shot, start, end in zip(shots, starts, ends)
    ]


# What a shot records about the seam that opens it
_SEAM_KEYS = (
    "hard_cut",
    "seam_fade_ms",
    "audio_bleed_ms",
    "crossfade_ms",
    "trim_frames",
    "overlap_frames",
)


def retimed_shots(shots, indices, fps, sample_rate, total_samples):
    """The shots of a video whose output frame i shows source frame
    `indices[i]` (`change_speed`): a non-decreasing list, so each shot starts
    at the first output frame that shows one of its own. A shot sped past
    entirely is dropped, and the shot after it takes over a cut it opened
    with. The track was stretched as a whole, so the sample
    side is read off the frames (`remeasured_shots`). `segment_file` goes: the
    file it names no longer matches the frames."""
    if not shots:
        return None
    indices = list(indices)

    def place(frame):
        return bisect.bisect_left(indices, frame)

    moved, skipped_cut = [], False
    for shot in shots:
        start = place(shot["start_frame"])
        end = place(shot["start_frame"] + shot["num_frames"])
        if end <= start:
            skipped_cut = skipped_cut or is_cut_shot(shot)
            continue
        entry = {**shot, "start_frame": start, "num_frames": end - start}
        if skipped_cut and moved and not is_cut_shot(entry):
            entry["hard_cut"] = True
        skipped_cut = False
        entry.pop("segment_file", None)
        if shot.get("overlap_frames"):
            blended = place(shot["start_frame"] + shot["overlap_frames"]) - start
            entry["overlap_frames"] = blended
        moved.append(entry)
    return remeasured_shots(moved, fps, sample_rate, total_samples)


def reversed_shots(shots, fps, sample_rate, total_samples):
    """The shots of a video played backwards (`reverse_video`), in their new
    order. A seam belongs to the shot that opens it, so what a shot recorded
    about its seam moves to the shot that was before it; the frames a dissolve
    blended move with it, to the head of the shot they now lead into."""
    if not shots:
        return None
    total = sum(shot["num_frames"] for shot in shots)
    turned = []
    for index in range(len(shots) - 1, -1, -1):
        shot = shots[index]
        following = shots[index + 1] if index + 1 < len(shots) else {}
        start = shot["start_frame"] + (shot.get("overlap_frames") or 0)
        end = shot["start_frame"] + shot["num_frames"]
        end += following.get("overlap_frames") or 0
        entry = {
            key: value
            for key, value in shot.items()
            if key not in _SEAM_KEYS and key != "segment_file"
        }
        entry.update({key: following[key] for key in _SEAM_KEYS if key in following})
        if entry.pop("audio_bleed_ms", None) is not None:
            # The bleed now runs up to the cut instead of over it
            entry["hard_cut"] = True
        turned.append({**entry, "start_frame": total - end, "num_frames": end - start})
    return remeasured_shots(turned, fps, sample_rate, total_samples)


def trimmed_shots(shots, head_trim, keep_frames=None, track=None):
    """The shots of a video after dropping `head_trim` frames off its start.

    concat_videos trims the head of every video after the first before
    joining it. A shot entirely inside the trim never reaches the joined
    picture and is dropped; one straddling the cut survives, clipped to what
    is left and re-based to start at 0, so a later frame offset places it
    correctly. The crossfade drawn from the trimmed material makes the
    surviving samples' position in the joined track unmeasurable, so the
    sample side is cleared regardless of rate.

    `keep_frames` also clips the tail (`trim_video`): only the frames
    `[head_trim, head_trim + keep_frames)` remain, a shot wholly past them is
    dropped and one straddling the end is cut short.

    `track` is `(first_sample, total_samples)` for a caller that cut the
    track to the same span with no crossfade (`trim_video`): each shot's
    measured span is then clipped to that stretch and re-based on it, so an
    overrun a join measured survives the trim. A shot the source never
    measured stays unmeasured.
    """
    if not shots or (not head_trim and keep_frames is None):
        return shots
    limit = None if keep_frames is None else head_trim + keep_frames
    clipped = []
    for shot in shots:
        end = shot["start_frame"] + shot["num_frames"]
        if limit is not None:
            end = min(end, limit)
        start = max(shot["start_frame"], head_trim)
        if end <= start:
            continue
        record = {
            **shot,
            "start_frame": start - head_trim,
            "num_frames": end - start,
            "start_sample": None,
            "num_samples": None,
        }
        record["start_sample"], record["num_samples"] = _sample_window(shot, track)
        if start > shot["start_frame"] or (head_trim and start == head_trim):
            # The cut fell inside this shot or on its start, so the seam that
            # opened it is at or before the cut, not in what is left: its
            # attributes describe a join the kept span no longer contains
            # (#674)
            for key in _SEAM_KEYS:
                record.pop(key, None)
        clipped.append(record)
    return clipped


def _sample_window(shot, track):
    """(start_sample, num_samples) of a shot inside the `(first_sample,
    total_samples)` stretch of its track, else (None, None)."""
    start, count = shot.get("start_sample"), shot.get("num_samples")
    if track is None or start is None or count is None:
        return None, None
    first, total = track
    begin = min(max(start - first, 0), total)
    end = min(max(start + count - first, 0), total)
    return begin, end - begin


def nested_shots(
    shots,
    frame_offset,
    sample_offset,
    native_rate,
    target_rate,
    fps=None,
    input_fps=None,
):
    """An input's own shots, offset onto where the whole input landed in a join.

    Frames are exact: a join only ever adds frames before an input, never
    inside it, so `start_frame + frame_offset` is where each inner shot now
    sits. Samples are only ever offset when the join measured where the
    input's own track landed (`sample_offset`) and both rates are known -
    resampling a partial waveform inside the crossfaded region is not a
    measurement, so trimmed_shots already clears those before this runs.
    Otherwise the sample side is cleared, same as without_samples - unless
    the caller gives `input_fps`, the rate the input's own track was laid at:
    a shot with no measured start (a `match_audio` chain's, or one a head trim
    cleared) then starts where its frame falls in the input, so its audio is
    not counted on the shot before it (#1865).

    A caller that knows the joined track's frame rate (`fps`) can have the
    sample side *derived* from each shot's new frame position
    (frames_to_samples) instead of rescaled from its own already-rounded
    `start_sample` - the same choice #401 made for the top-level seam
    position, because rescaling a stored value compounds whatever rounding
    an earlier join already did, drifting a sample or two off what a later
    pair_audio would measure for the same boundary (#405). concat_videos
    does not pass `fps` here: its sample_offset is a measurement of the
    real, unevenly-spaced crossfades it drew, not a multiple of a frame
    rate, so deriving from frame position would disagree with the track it
    actually built.
    """
    rescale = (
        target_rate / native_rate
        if sample_offset is not None and native_rate and target_rate
        else None
    )
    derive = fps and target_rate and sample_offset is not None
    offset = []
    for shot in shots:
        entry = {**shot, "start_frame": shot["start_frame"] + frame_offset}
        start_sample = shot.get("start_sample")
        if derive:
            entry["start_sample"] = round(entry["start_frame"] / fps * target_rate)
        elif rescale is not None and start_sample is not None:
            entry["start_sample"] = sample_offset + round(start_sample * rescale)
        elif sample_offset is not None and input_fps and target_rate:
            entry["start_sample"] = sample_offset + frames_to_samples(
                shot["start_frame"], input_fps, target_rate
            )
        else:
            entry["start_sample"] = None
            entry["num_samples"] = None
        offset.append(entry)
    return offset


def measured_num_samples(shots, total_samples):
    """Fill each shot's `num_samples` from where the next measured one starts.

    A shot's track runs up to wherever the next shot with a known
    `start_sample` begins, or to the end of the joined track for the last
    one - shared by concat_videos and dissolve_videos so nesting an input's
    shots (which can leave some entries with no `start_sample`) is handled
    the same way in both.
    """
    for index, shot in enumerate(shots):
        if total_samples is None or shot["start_sample"] is None:
            shot["num_samples"] = None
            if total_samples is None:
                shot["start_sample"] = None
            continue
        end = total_samples
        for following in shots[index + 1 :]:
            if following["start_sample"] is not None:
                end = following["start_sample"]
                break
        shot["num_samples"] = end - shot["start_sample"]
    return shots


def file_named_steps(steps):
    """The names of steps whose result keeps the name of the file it read.

    A `trim_video` step on a file (an `asset:`/`output:` reference, a path)
    names its shot after that file (dw/tasks/trim.py), and a join of it is
    still a join of that file: assemble-and-score's `cut@1` is `shot_2.mp4`
    to a reader of the manifest, as it was before the trim (#2070, the #680
    class). A trim of a `previous_result:` keeps the step name, as
    music-video's `trim@closeup` does. Read off the expanded steps before
    realization rewrites their references in place.
    """
    named = set()
    for step in steps or []:
        task = step.get("task") if isinstance(step, dict) else None
        if not isinstance(task, dict) or task.get("command") != "trim_video":
            continue
        arguments = task.get("arguments")
        video = arguments.get("video") if isinstance(arguments, dict) else None
        if isinstance(video, str) and ref_name(PREVIOUS_RESULT, video) is None:
            named.add(step.get("name"))
    return frozenset(named)


def shot_reference_names(references, file_named=frozenset()):
    """A name per entry of a step's list naming a shot, else None.

    A step's `videos` argument is written as a list of `previous_result:`
    references; by the time the task runs `gather:` has expanded into exactly
    such a list, so the entry at position i names the video the join put at
    position i. A reference to a `shot@` member keeps that name (the
    for_each entry, not the field read off it); any other `previous_result:`
    reference is named after the step it points at, so a shot generated by an
    ordinary step (a `pair_audio`, a chain) is traceable in the manifest and
    in a probe finding the same way (#396). Anything else (an `asset:` path,
    a literal video) keeps the name the join gave it, and so does a reference
    to a step in `file_named` (`file_named_steps`): its shot is already
    named after its file.
    """
    if not isinstance(references, list):
        return None
    names = []
    for reference in references:
        step = ref_name(PREVIOUS_RESULT, reference)
        # `previous_result:step.field` and `previous_result:shot@x.field`
        # name the step or member, not the field
        step = None if step is None else step.split(".", 1)[0]
        if step is not None and step not in file_named:
            names.append(step)
        else:
            names.append(None)
    return names


def shot_references(arguments):
    """The list of references naming a step's joined inputs, in join order.

    concat_videos and dissolve_videos take theirs as `videos`;
    join_into_song takes two lists, `dialogue` then `song_shots`, and joins
    them in that order, so the two together are its inputs' references.
    """
    if not isinstance(arguments, dict):
        return None
    videos = arguments.get("videos")
    if videos is not None:
        return videos
    dialogue, song_shots = arguments.get("dialogue"), arguments.get("song_shots")
    if isinstance(dialogue, list) and isinstance(song_shots, list):
        return dialogue + song_shots
    return None


def named_shots(shots, names):
    """The shots with each renamed where the step named its source input.

    `names` is one name per input the join was given (`shot_reference_names`
    over the step's `videos` argument); a flattened shot is matched to it by
    the `source_index` the join stamped on it - not by position in `shots`,
    which is a different length from `names` as soon as one input nests more
    than one shot of its own (#432: the old positional zip then silently
    skipped every rename past that input, since the length guard refused the
    whole list rather than the one entry it could not place). Only an input
    that contributed exactly one shot takes the override; one that nested
    keeps the names its own inner shots already carry - renaming all of them
    to the same one name would collide them. A shot with no `source_index` (a
    flat list built by hand rather than by concat_videos/dissolve_videos, as
    a for_each join's `gather:` result is) falls back to its position in
    `shots`, which is exactly what `source_index` means for a list with no
    nesting.
    """
    if not shots:
        return shots
    indices = [
        shot["source_index"] if "source_index" in shot else position
        for position, shot in enumerate(shots)
    ]
    counts = {}
    for index in indices:
        counts[index] = counts.get(index, 0) + 1
    renamed = []
    for shot, index in zip(shots, indices):
        entry = {key: value for key, value in shot.items() if key != "source_index"}
        name = names[index] if names and index < len(names) else None
        if name and counts.get(index) == 1:
            entry["name"] = name
        elif is_member_name(name):
            # a for_each member that nested several shots of its own: keep
            # theirs, qualified by the member so two members' inner shots
            # do not collide (#670)
            entry["name"] = f"{name}: {entry['name']}"
        renamed.append(entry)
    return renamed


def _rename_in_place(shots, names):
    """Write the step-named `name`s back onto the shot dicts themselves, and
    drop the transient `source_index` tag named_shots placed them by.

    `Result.save` stores `saved_shots[path]` as the artifact's own `.shots`
    list, not a copy (`self._artifacts_for` / `getattr(artifact, "shots")`),
    and that same artifact is what a later `previous_result:` step reads
    (`results[step.name]` holds it directly). Renaming only the manifest's
    deep copy left that artifact carrying the join's `video N` fallback, so
    a probe reading `previous_result:cut` still saw the unnamed shot even
    after the manifest was fixed (#396 follow-up). Mutating here reaches
    both.
    """
    for shot, named in zip(shots, named_shots(shots, names)):
        shot["name"] = named["name"]
        shot.pop("source_index", None)


def name_unsaved_shots(result, references, file_named=frozenset()):
    """Name the shots of a joining step that wrote no file.

    A join with no `result` block (music-video's `edit`) never reaches
    `step_shots`, so the inner `video 1` its one-shot inputs carried survived
    into the next step's output (#680). Only a step with a `videos` list of
    references is a join, so anything else is left alone.
    """
    names = shot_reference_names(references, file_named)
    if not names or getattr(result, "saved_shots", None):
        return
    for artifact in result.get_artifacts():
        shots = getattr(artifact, "shots", None)
        if shots:
            _rename_in_place(shots, names)


def step_shots(saved_shots, saved_files, references=None, file_named=frozenset()):
    """The `shots` a step's manifest entry and step_end carry, or None.

    `saved_shots` maps each file the step wrote to the shots its video
    carried (`Result.saved_shots`). A step that wrote one file lists that
    file's shots; one that wrote several marks each shot with the `file` it
    belongs to, so no shot is ever read against the wrong file. `references`
    is the step's `videos` argument as written, which names the shots;
    `file_named` is `file_named_steps`' answer for the run.
    """
    if not saved_shots:
        return None
    names = shot_reference_names(references, file_named)
    files = [path for path in saved_files or [] if path in saved_shots]
    for path in files:
        _rename_in_place(saved_shots[path], names)
    if len(files) == 1 and len(saved_files) == 1:
        return copy.deepcopy(saved_shots[files[0]])
    return [
        {**shot, "file": path}
        for path in files
        for shot in copy.deepcopy(saved_shots[path])
    ]


def carries_shots(command):
    """True for a task that passes an input's shots through without joining.

    A name collision belongs to the step that joined the inputs; a step
    that only carries the list over would repeat it where the caller can
    do nothing about it (#568).
    """
    return command in ("pair_audio", "interpolate_frames", "composite_video")


def duplicate_shot_names(shots):
    """Names that collide within one file's shot map, or None.

    Two joined inputs whose inner `for_each` used the same entry names
    (`shot@accuse` from one episode and `shot@accuse` from another, #508)
    leave the joined map unable to tell them apart by name - `start_frame`
    still disambiguates, but a `shots=` argument or a finding that addresses
    a shot by name cannot. Checked per `file` (a multi-file manifest entry
    keeps each file's names independent), and returns the duplicated names
    for each file that has any, in file order, so the caller can name them
    in one warning rather than emitting one per shot.
    """
    if not shots:
        return None
    groups = {}
    for shot in shots:
        groups.setdefault(shot.get("file"), []).append(shot["name"])
    duplicates = {}
    for file, names in groups.items():
        counts = {}
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        dups = [name for name in dict.fromkeys(names) if counts[name] > 1]
        if dups:
            duplicates[file] = dups
    return duplicates or None


def warn_shot_collisions(step_data, step_name, result, shots):
    """Joined shots that share a name, said where the join made them.

    `shots` is `step_shots`' answer, None for a step that wrote no file. A
    join with no `result` block still made its collision, and the saving step
    downstream only carries it, so its artifacts are read instead (#1794).
    """
    # Only the step that joined made the collision; a step
    # that carries an input's shots over (pair_audio,
    # interpolate_frames, a composing step over its child's
    # join) repeats what the caller can only act on at the
    # join (#568)
    task = step_data.get("task", {})
    if "workflow" in step_data or carries_shots(task.get("command")):
        return
    if shots:
        duplicates = duplicate_shot_names(shots)
        found = list((duplicates or {}).items())
    elif shot_references(task.get("arguments")) is not None:
        found = [
            item
            for artifact in result.get_artifacts()
            for item in (
                duplicate_shot_names(getattr(artifact, "shots", None)) or {}
            ).items()
        ]
    else:
        return
    # Frames and samples stay exact either way - only a
    # name-based lookup (a `shots=` argument, a finding)
    # can no longer tell the collided shots apart (#508)
    for file, names in found:
        extra = {"file": file} if file is not None else {}
        emit_warning(
            "joined shots share a name ("
            + ", ".join(names)
            + ") and can no longer be told apart by "
            "name - start_frame still disambiguates.",
            kind="shot_name_collision",
            command=step_name,
            names=names,
            **extra,
        )


def shots_for_file(shots, path, step_files):
    """The shots of one file out of a manifest entry's `shots`, or None.

    `path` and `step_files` are as the manifest records them, so a
    run-relative path matches a run-relative `file`.
    """
    if not shots:
        return None
    if any("file" in shot for shot in shots):
        own = [
            {key: value for key, value in shot.items() if key != "file"}
            for shot in shots
            if shot.get("file") == path
        ]
        return own or None
    return shots if list(step_files or []) == [path] else None
