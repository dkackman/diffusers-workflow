"""
Unit tests for shot boundaries (#385): where each input landed on a video a
step joined from several, recorded on the `AudioVideo` a join returns
(`dw/shots.py`), carried into the step's manifest entry and read back by
`dw.runs.recorded_shots`.

Covers: every `AudioVideo(` constructor site in `dw/` is accounted for by an
explicit decision (populates / carries / rescales / remeasures / none);
`concat_videos`, `dissolve_videos` and `run_chain` populate shots that
partition their output; a track measured longer than the frames imply is
recorded as measured, not derived; `pair_audio` re-measures the sample side
against a new track; `slice_audio` drops shots entirely (its output is audio,
which has no picture to partition); `rescaled_shots` is exercised directly for
`interpolate_frames`; and a join's shots survive a save/manifest/
`recorded_shots` round trip.
"""

import ast
import json
import os
from unittest.mock import patch

import numpy
import torch
from PIL import Image

from dw.pipeline_processors.chain import run_chain
from dw.media_types import AudioVideo
from dw.result import Result
from dw.runs import MANIFEST_FILE_NAME, recorded_shots
from dw.shots import (
    carried_shots,
    duplicate_shot_names,
    named_shots,
    remeasured_shots,
    rescaled_shots,
    shot_reference_names,
    shot_record,
    shots_for_file,
    name_unsaved_shots,
    step_shots,
)
from dw.tasks.audio_slice import slice_audio
from dw.task_domains import frames_to_samples
from dw.tasks.concat_videos import concat_videos
from dw.tasks.dissolve_videos import dissolve_videos
from dw.tasks.pair_audio import pair_audio
from tests.test_chain import (
    FakeAudioReference,
    FakeImageReference,
    FakePipeline,
    modular_output,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DW_ROOT = os.path.join(REPO_ROOT, "dw")


def frames(count, color=(0, 0, 0)):
    return [Image.new("RGB", (4, 4), color) for _ in range(count)]


def audio_video(num_frames, level, fps=4, sample_rate=100):
    samples = int(num_frames / fps * sample_rate)
    audio = numpy.full((2, samples), float(level), dtype=numpy.float32)
    return AudioVideo(frames(num_frames), audio, sample_rate, fps=fps)


# ---------------------------------------------------------------------------
# 1. Every AudioVideo(...) construction site in dw/ is accounted for
# ---------------------------------------------------------------------------

# (relative path, enclosing function name) -> (decision, expected call count)
#
# A decision is one of:
#   "populates" - builds a fresh shots list for a video it joined
#   "carries"   - copies an unchanged input's shots across (carried_shots)
#   "rescales"  - stretches an input's shots to a new frame count (rescaled_shots)
#   "remeasures" - keeps the frame side, re-measures the sample side (remeasured_shots)
#   "retimes"   - moves each shot to the frames that now show it (retimed_shots)
#   "reverses"  - turns the list round for a clip played backwards (reversed_shots)
#   "none"      - the video is not joined from named inputs; no shots kwarg at all
EXPECTED_SITES = {
    ("dw/tasks/concat_videos.py", "concat_videos"): ("populates", 1),
    ("dw/tasks/dissolve_videos.py", "dissolve_videos"): ("populates", 1),
    ("dw/tasks/join_into_song.py", "join_into_song"): ("populates", 1),
    ("dw/tasks/windows.py", "join_windows"): ("remeasures", 1),
    # run_chain hands its result to _stitched, which builds it
    ("dw/pipeline_processors/chain.py", "_stitched"): ("populates", 2),
    ("dw/tasks/image_ops.py", "per_frame"): ("carries", 1),
    ("dw/tasks/stabilize.py", "stabilize_video"): ("carries", 1),
    ("dw/tasks/interpolate_frames.py", "interpolate_frames"): ("rescales", 1),
    # refill replaces held frames one for one, so the frame count and shots hold
    ("dw/tasks/interpolate_frames.py", "refill_held"): ("carries", 1),
    ("dw/tasks/pair_audio.py", "pair_audio"): ("remeasures", 1),
    ("dw/tasks/video_utils.py", "_decode_audio_video"): ("none", 1),
    ("dw/tasks/video_utils.py", "stills_to_video"): ("populates", 1),
    ("dw/output_extraction.py", "pair_audio_with_frames"): ("none", 1),
    ("dw/tasks/h3_latent_upscale.py", "decode_h3_latents"): ("none", 1),
    ("dw/tasks/face_track.py", "crop_face_track"): ("none", 1),
    # mask videos, not the source's shots - a track restarts at each cut
    ("dw/tasks/person_track.py", "_mask_videos"): ("none", 1),
    # a matte, the same shape as the masks above (#2052)
    ("dw/tasks/matte_video.py", "matte_video"): ("none", 1),
    ("dw/tasks/windows.py", "window_video"): ("none", 1),
    # the source's shots, carried in the fit record: one frame per source frame
    ("dw/tasks/fit.py", "restore_to_source"): ("trims", 1),
    # a guide chain's carried tail - a conditioning input, not a joined output
    ("dw/pipeline_processors/chain_continuity.py", "inject"): ("none", 1),
    ("dw/tasks/face_track.py", "paste_face_track"): ("carries", 1),
    # the generated clip's frames one for one, so its shots hold
    ("dw/tasks/paste_box.py", "paste_into_box"): ("carries", 1),
    ("dw/tasks/composite_video.py", "composite_video"): ("carries", 1),
    ("dw/tasks/trim.py", "trim_video"): ("trims", 1),
    ("dw/tasks/clip_speed.py", "change_speed"): ("retimes", 1),
    ("dw/tasks/clip_speed.py", "reverse_video"): ("reverses", 1),
    # the take's own frame count, so its shots hold as they were
    ("dw/tasks/trim.py", "replace_cuts"): ("carries", 1),
    # the take's shots with the repaired span as one shot of its own
    ("dw/tasks/chain_repair.py", "chain_repair_splice"): ("populates", 1),
}

_SHOTS_HELPER_BY_DECISION = {
    "populates": None,  # builds its own list - no single shared helper
    "carries": "carried_shots",
    "rescales": "rescaled_shots",
    "remeasures": "remeasured_shots",
    "trims": "trimmed_shots",
    "retimes": "retimed_shots",
    "reverses": "reversed_shots",
}


def _iter_python_files(root):
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def _enclosing_function(tree, call_node):
    """The innermost function/method def that contains `call_node`, or None."""
    best = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.lineno <= call_node.lineno and getattr(
                node, "end_lineno", node.lineno
            ) >= getattr(call_node, "end_lineno", call_node.lineno):
                if best is None or node.lineno > best.lineno:
                    best = node
    return best.name if best else None


def _is_audio_video_call(call_node):
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id == "AudioVideo"
    if isinstance(func, ast.Attribute):
        return func.attr == "AudioVideo"
    return False


def _find_audio_video_calls():
    """Every `AudioVideo(...)` call in dw/, as (relative path, function, node)."""
    found = []
    for path in _iter_python_files(DW_ROOT):
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        try:
            tree = ast.parse(source, filename=path)
        except SyntaxError:
            continue
        relative = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_audio_video_call(node):
                function_name = _enclosing_function(tree, node)
                found.append((relative, function_name, node))
    return found


def test_every_audio_video_constructor_site_is_decided():
    """Every `AudioVideo(` call site in dw/ is one of the sites this module
    decided for (dw/shots.py's own module docstring: "tests/test_shots.py
    fails on a constructor site nobody decided for.")."""
    calls = _find_audio_video_calls()

    counts = {}
    for relative, function_name, _node in calls:
        counts[(relative, function_name)] = counts.get((relative, function_name), 0) + 1

    unexpected = sorted(set(counts) - set(EXPECTED_SITES))
    assert not unexpected, (
        "AudioVideo(...) constructed at a site with no recorded decision - "
        "decide for it in tests/test_shots.py and dw/shots.py: "
        f"{unexpected}"
    )

    missing = sorted(set(EXPECTED_SITES) - set(counts))
    assert not missing, (
        "A previously-decided AudioVideo(...) site has disappeared - update "
        f"EXPECTED_SITES in tests/test_shots.py: {missing}"
    )

    for site, (_decision, expected_count) in EXPECTED_SITES.items():
        assert counts[site] == expected_count, (
            f"{site} now constructs AudioVideo {counts[site]} time(s), "
            f"expected {expected_count}"
        )


def test_every_non_none_site_passes_shots_explicitly():
    """A site that decided its video is (or is not) joined from named inputs
    says so with an explicit `shots=` keyword - "none" is the one decision
    that is allowed to omit it entirely."""
    calls = _find_audio_video_calls()
    for relative, function_name, node in calls:
        decision, _count = EXPECTED_SITES[(relative, function_name)]
        keyword_names = {kw.arg for kw in node.keywords if kw.arg is not None}
        if decision == "none":
            continue
        assert "shots" in keyword_names, (
            f"{relative}:{node.lineno} ({function_name}, decision={decision!r}) "
            "does not pass shots= explicitly"
        )


# ---------------------------------------------------------------------------
# 2 & 3. concat_videos populates shots that partition its output, and an
# overrun is measured rather than derived
# ---------------------------------------------------------------------------


class TestConcatVideosShots:
    def test_shots_partition_frames_and_samples(self):
        videos = [audio_video(4, 1), audio_video(6, 2), audio_video(5, 3)]

        result = concat_videos(videos, fps=4)

        assert [shot["name"] for shot in result.shots] == [
            "video 1",
            "video 2",
            "video 3",
        ]
        starts = [shot["start_frame"] for shot in result.shots]
        counts = [shot["num_frames"] for shot in result.shots]
        assert starts == [0, 4, 10]
        assert sum(counts) == len(result.frames)

        sample_starts = [shot["start_sample"] for shot in result.shots]
        sample_counts = [shot["num_samples"] for shot in result.shots]
        assert sample_starts[0] == 0
        assert sum(sample_counts) == result.audio.shape[1]

    def test_shot_reference_names_name_shot_at_members(self):
        videos = [audio_video(4, 1), audio_video(4, 2)]

        result = concat_videos(videos, fps=4)
        named = named_shots(
            result.shots,
            shot_reference_names(
                ["previous_result:shot@a.frames", "previous_result:shot@b.frames"]
            ),
        )

        # The prefix strips only "previous_result:" - the member keeps its
        # "shot@" marker, which is how a for_each member is named elsewhere
        assert [shot["name"] for shot in named] == ["shot@a", "shot@b"]

    def test_shot_reference_names_name_an_ordinary_step(self):
        """A `previous_result:` reference that does not name a `shot@`
        for_each member still names a shot - after the step it points at,
        so a shot from an ordinary step (a `pair_audio`, a chain) is
        traceable rather than falling back to "video N" (#396)."""
        videos = [audio_video(4, 1), audio_video(4, 2)]

        result = concat_videos(videos, fps=4)
        named = named_shots(
            result.shots,
            shot_reference_names(
                ["asset:ep31-shot1-return.mp4", "previous_result:shot2d"]
            ),
        )

        # position 0 keeps whatever name the join itself gave it - only the
        # previous_result reference at position 1 is renamed
        assert [shot["name"] for shot in named] == ["video 1", "shot2d"]

    def test_for_each_member_with_inner_shots_qualifies_their_names(self):
        """A member that nested several shots keeps their names, prefixed with
        the member's, so two chained members do not collide (#670)."""
        chain_a = concat_videos([audio_video(4, 1), audio_video(4, 2)], fps=4)
        chain_b = concat_videos([audio_video(4, 3), audio_video(4, 4)], fps=4)
        for shots, name in ((chain_a.shots, "segment"), (chain_b.shots, "segment")):
            for number, shot in enumerate(shots, 1):
                shot["name"] = f"{name} {number}"
        joined = concat_videos([chain_a, chain_b, audio_video(4, 5)], fps=4)

        named = named_shots(
            joined.shots,
            shot_reference_names(
                [
                    "previous_result:scene@a.frames",
                    "previous_result:scene@b.frames",
                    "previous_result:scene@c.frames",
                ]
            ),
        )

        names = [shot["name"] for shot in named]
        assert names == [
            "scene@a: segment 1",
            "scene@a: segment 2",
            "scene@b: segment 1",
            "scene@b: segment 2",
            "scene@c",
        ]

    def test_no_audio_input_leaves_sample_fields_none(self):
        result = concat_videos([frames(4), frames(3)])

        assert result.shots is not None
        for shot in result.shots:
            assert shot["start_sample"] is None
            assert shot["num_samples"] is None

    def test_asset_literal_shots_are_named_by_file_not_absolute_path(self):
        """An `asset:`/`output:` reference is resolved to its absolute
        server path before the task ever runs (dw/workflow.py's
        realize_args), so naming a shot by the string the join received
        leaked that path onto every consumer of the shots - the manifest,
        get_gallery_metadata, and the seams route's labels (#390). Only the
        file name means anything off this box."""
        resolved = (
            "/home/don/diffusers-workspace/common/assets/qa-cast/ep3-shot1-incident.mp4"
        )
        videos = [resolved, audio_video(4, 2)]

        with patch("dw.tasks.joins.load_audio_video", return_value=audio_video(4, 1)):
            result = concat_videos(videos, fps=4)

        assert result.shots[0]["name"] == "ep3-shot1-incident.mp4"
        assert "/" not in result.shots[0]["name"]

    def test_an_overrun_track_is_measured_not_derived(self):
        """One input's audio runs 267 samples longer than its frames alone
        would imply - concat_videos records the measured length of the
        joined track, not a count derived from frame/fps arithmetic."""
        fps, sample_rate = 4, 100
        first = audio_video(4, 1, fps=fps, sample_rate=sample_rate)
        second = audio_video(4, 2, fps=fps, sample_rate=sample_rate)
        overrun = 267
        second.audio = numpy.concatenate(
            [
                second.audio,
                numpy.full((2, overrun), 2.0, dtype=numpy.float32),
            ],
            axis=1,
        )

        result = concat_videos([first, second], fps=fps)

        frame_derived_samples = int(4 / fps * sample_rate)
        second_shot = result.shots[1]
        assert second_shot["num_samples"] == frame_derived_samples + overrun
        assert second_shot["num_samples"] == result.audio.shape[1] - int(
            4 / fps * sample_rate
        )

    def test_an_inner_input_nests_its_own_shots(self):
        """#399: a video that is itself an earlier join's output carries its
        own `.shots` - concat_videos flattens those into the joined output,
        offset onto where the whole input landed, rather than collapsing
        them to one record for the whole file."""
        fps, sample_rate = 4, 100
        inner_shots = [
            shot_record("shot@accuse", 0, 4, start_sample=0, num_samples=100),
            shot_record("shot@deflect", 4, 4, start_sample=100, num_samples=100),
        ]
        nested = AudioVideo(
            frames(8),
            numpy.full((2, 200), 1.0, dtype=numpy.float32),
            sample_rate,
            fps=fps,
            shots=inner_shots,
        )
        trailing = audio_video(4, 2, fps=fps, sample_rate=sample_rate)

        result = concat_videos([nested, trailing], fps=fps)

        names = [shot["name"] for shot in result.shots]
        assert names == ["shot@accuse", "shot@deflect", "video 2"]
        starts = [shot["start_frame"] for shot in result.shots]
        assert starts == [0, 4, 8]
        sample_starts = [shot["start_sample"] for shot in result.shots]
        assert sample_starts[:2] == [0, 100]

    def test_a_trimmed_inner_input_clips_and_places_its_shots(self):
        """The same nested input, but trimmed as the second video - the
        trim can cut into or through an inner shot; one entirely inside it
        is dropped, one straddling it survives clipped and re-based, and
        either way its measured samples are cleared (dw/shots.py's
        trimmed_shots) and the join places it by its frames, so the shot
        before it keeps only its own audio (#1865)."""
        fps, sample_rate = 4, 100
        inner_shots = [
            shot_record("shot@a", 0, 2, start_sample=0, num_samples=50),
            shot_record("shot@b", 2, 6, start_sample=50, num_samples=150),
        ]
        nested = AudioVideo(
            frames(8),
            numpy.full((2, 200), 1.0, dtype=numpy.float32),
            sample_rate,
            fps=fps,
            shots=inner_shots,
        )
        leading = audio_video(4, 1, fps=fps, sample_rate=sample_rate)

        result = concat_videos([leading, nested], trim_frames=3, fps=fps)

        names = [shot["name"] for shot in result.shots]
        assert names == ["video 1", "shot@b"]
        trimmed = result.shots[1]
        assert trimmed["start_frame"] == 4
        assert trimmed["num_frames"] == 5
        assert (trimmed["start_sample"], trimmed["num_samples"]) == (100, 125)
        assert result.shots[0]["num_samples"] == 100

    def test_an_fps_override_places_unmeasured_inner_shots_at_the_inputs_rate(
        self,
    ):
        """#1899: an `fps` override re-times the picture, but each input's
        audio is kept whole, so an unmeasured inner shot sits in it where
        its frame falls at the input's own rate - not at the override's,
        which recorded the second inner shot here at sample 1250."""
        sample_rate = 1000
        inner_shots = [
            shot_record("shot@a", 0, 2, start_sample=None, num_samples=None),
            shot_record("shot@b", 2, 6, start_sample=None, num_samples=None),
        ]
        nested = AudioVideo(
            frames(8),
            numpy.full((2, 2000), 1.0, dtype=numpy.float32),
            sample_rate,
            fps=4,
            shots=inner_shots,
        )
        leading = AudioVideo(
            frames(4), numpy.zeros((2, 1000), dtype=numpy.float32), sample_rate, fps=4
        )

        own_rate = concat_videos([leading, nested])
        overridden = concat_videos([leading, nested], fps=8)

        expected = [(0, 1000), (1000, 500), (1500, 1500)]
        for result in (own_rate, overridden):
            assert result.audio.shape[1] == 3000
            assert [
                (s["start_sample"], s["num_samples"]) for s in result.shots
            ] == expected

    def test_a_match_audio_chain_input_keeps_its_own_samples(self):
        """#1865: a `match_audio` chain's shots carry no sample side. As a
        later input, its audio was counted on the shot before it."""
        arguments = {
            "prompt": "test",
            "num_frames": 8,
            "references": [
                FakeImageReference(Image.new("RGB", (8, 8))),
                FakeAudioReference(torch.zeros(2, 500), 100),
            ],
        }
        chain = {
            "match_audio": True,
            "fps": 4,
            "trim_frames": 2,
            "segment_argument": "references",
        }
        take = run_chain(FakePipeline(modular_output), chain, arguments)
        assert all(shot["start_sample"] is None for shot in take.shots)
        leading = AudioVideo(
            [Image.new("RGB", (8, 8)) for _ in range(4)],
            numpy.zeros((2, 100), dtype=numpy.float32),
            100,
            fps=4,
        )

        result = concat_videos([leading, take], fps=4)

        # the take's segments are 8 + 6 + 6 frames at 25 samples a frame
        assert [(s["start_sample"], s["num_samples"]) for s in result.shots] == [
            (0, 100),
            (100, 200),
            (300, 150),
            (450, 150),
        ]


# ---------------------------------------------------------------------------
# 4. dissolve_videos
# ---------------------------------------------------------------------------


class TestDissolveVideosShots:
    def test_shots_partition_frames_with_overlap_recorded(self):
        result = dissolve_videos([frames(10), frames(10), frames(10)], 3)

        starts = [shot["start_frame"] for shot in result.shots]
        counts = [shot["num_frames"] for shot in result.shots]
        assert sum(counts) == len(result.frames)
        assert starts[0] == 0
        assert starts[1] == starts[0] + counts[0]
        assert starts[2] == starts[1] + counts[1]

        assert "overlap_frames" not in result.shots[0]
        assert result.shots[1]["overlap_frames"] == 3
        assert result.shots[2]["overlap_frames"] == 3

    def test_sample_fields_partition_the_track_when_audio_is_present(self):
        def clip(level):
            samples = 250
            audio = numpy.full((2, samples), float(level), dtype=numpy.float32)
            return AudioVideo(frames(10), audio, 100, fps=4)

        result = dissolve_videos([clip(1), clip(2), clip(3)], 3, fps=4)

        sample_starts = [shot["start_sample"] for shot in result.shots]
        sample_counts = [shot["num_samples"] for shot in result.shots]
        assert sample_starts[0] == 0
        assert sum(sample_counts) == result.audio.shape[1]

    def test_asset_literal_shots_are_named_by_file_not_absolute_path(self):
        """Same leak as concat_videos (#390): a resolved asset: reference
        arrives here as an absolute server path, and only its file name
        belongs on a consumer-facing shot name."""
        resolved = (
            "/home/don/diffusers-workspace/common/assets/qa-cast/ep3-shot2-reply.mp4"
        )
        videos = [resolved, frames(10)]

        with patch(
            "dw.tasks.joins.load_audio_video",
            return_value=frames(10),
        ):
            result = dissolve_videos(videos, 3)

        assert result.shots[0]["name"] == "ep3-shot2-reply.mp4"
        assert "/" not in result.shots[0]["name"]

    def test_an_inner_input_nests_its_own_shots(self):
        """#399: same fix as concat_videos - an input already carrying
        `.shots` from an earlier join keeps its inner seams instead of
        collapsing to a single record for the whole file. A dissolve maps a
        clip's own frame j to joined frame frame_starts[index] + j exactly
        (no head trim), so the offset is a straight add with no clipping."""
        fps, sample_rate = 4, 100
        inner_shots = [
            shot_record("shot@accuse", 0, 4, start_sample=0, num_samples=100),
            shot_record("shot@deflect", 4, 4, start_sample=100, num_samples=100),
        ]
        nested = AudioVideo(
            frames(8),
            numpy.full((2, 200), 1.0, dtype=numpy.float32),
            sample_rate,
            fps=fps,
            shots=inner_shots,
        )
        leading = AudioVideo(
            frames(10),
            numpy.full((2, 250), 2.0, dtype=numpy.float32),
            sample_rate,
            fps=fps,
        )

        result = dissolve_videos([leading, nested], 3, fps=fps)

        names = [shot["name"] for shot in result.shots]
        assert names == ["video 1", "shot@accuse", "shot@deflect"]
        frame_offset = 10 - 3  # frame_starts[1]
        starts = [shot["start_frame"] for shot in result.shots]
        assert starts[1:] == [frame_offset, frame_offset + 4]
        # overlap_frames marks the dissolve's head - the first nested
        # sub-shot only, since the seam is between videos, not inside one
        assert result.shots[1]["overlap_frames"] == 3
        assert "overlap_frames" not in result.shots[2]

    def test_a_nested_input_not_last_has_its_tail_shot_trimmed(self):
        """#405: a non-nested video's shot already stops at
        frame_starts[index + 1], excluding the frames the next video's
        dissolve blends into - a nested video followed by another video must
        get the same trim on its *last* inner shot, or that shot's
        num_frames overlaps the next video's recorded start_frame. Only the
        earlier test's case (nested video last) was covered before; this
        pins the case where a nested video sits in the middle."""
        fps, sample_rate, dissolve_frames = 24, 44100, 12
        inner_shots = [
            shot_record("shot@x", 0, 112, start_sample=0, num_samples=205800),
            shot_record(
                "shot@receipt", 112, 124, start_sample=205800, num_samples=227850
            ),
        ]
        nested = AudioVideo(
            frames(236),
            numpy.full(
                (2, frames_to_samples(236, fps, sample_rate)), 1.0, dtype=numpy.float32
            ),
            sample_rate,
            fps=fps,
            shots=inner_shots,
        )
        leading = AudioVideo(
            frames(608),
            numpy.full(
                (2, frames_to_samples(608, fps, sample_rate)), 2.0, dtype=numpy.float32
            ),
            sample_rate,
            fps=fps,
        )
        trailing = AudioVideo(
            frames(124),
            numpy.full(
                (2, frames_to_samples(124, fps, sample_rate)), 3.0, dtype=numpy.float32
            ),
            sample_rate,
            fps=fps,
        )

        result = dissolve_videos([leading, nested, trailing], dissolve_frames, fps=fps)

        by_name = {shot["name"]: shot for shot in result.shots}
        # frame_starts[1] = 608 - 12 = 596; the nested video's own inner
        # shots land at 596 and 596 + 112 = 708
        assert by_name["shot@x"]["start_frame"] == 596
        assert by_name["shot@x"]["num_frames"] == 112
        assert by_name["shot@receipt"]["start_frame"] == 708
        # the un-trimmed inner shot was 124 frames; the dissolve into the
        # trailing video eats the last 12 of them
        assert by_name["shot@receipt"]["num_frames"] == 112
        # the next video's recorded start_frame picks up exactly where the
        # trimmed shot ends - no overlap between the two records
        frame_starts = [shot["start_frame"] for shot in result.shots]
        assert frame_starts[-1] == by_name["shot@receipt"]["start_frame"] + 112

    def test_a_nested_shots_sample_start_is_derived_not_rescaled(self):
        """#405 secondary: an inner shot's start_sample used to be rescaled
        from its own already-rounded stored value (native_rate ->
        target_rate), which compounds rounding when the nested input was
        itself the product of an earlier, already-rounded join. Passing fps
        derives it from the shot's new frame position instead, the same
        frames_to_samples rule dissolve_videos already uses for the
        top-level seam (#401) - so a nested shot's recorded start_sample
        always agrees with what pair_audio would independently measure for
        the same frame boundary."""
        fps, sample_rate, dissolve_frames = 24, 44100, 12
        # An inner start_sample that is deliberately *not* what
        # frames_to_samples would give for its native rate, simulating
        # drift already compounded by an earlier join
        inner_shots = [
            shot_record("shot@a", 0, 112, start_sample=0, num_samples=205799),
            shot_record("shot@b", 112, 124, start_sample=205799, num_samples=227851),
        ]
        nested = AudioVideo(
            frames(236),
            numpy.full(
                (2, frames_to_samples(236, fps, sample_rate)), 1.0, dtype=numpy.float32
            ),
            sample_rate,
            fps=fps,
            shots=inner_shots,
        )
        leading = AudioVideo(
            frames(608),
            numpy.full(
                (2, frames_to_samples(608, fps, sample_rate)), 2.0, dtype=numpy.float32
            ),
            sample_rate,
            fps=fps,
        )

        result = dissolve_videos([leading, nested], dissolve_frames, fps=fps)

        by_name = {shot["name"]: shot for shot in result.shots}
        expected = frames_to_samples(by_name["shot@b"]["start_frame"], fps, sample_rate)
        assert by_name["shot@b"]["start_sample"] == expected

    def test_seam_sample_start_matches_the_frame_to_sample_conversion(self):
        """#401: dissolve_videos' crossfade window used to floor its
        ms->sample conversion while every other tool that places a frame on
        a track (frames_to_samples, remeasured_shots) rounds - so a shot's
        start_sample recorded here could land one sample below what
        pair_audio would recompute for the same frame boundary. The seam's
        recorded start_sample must agree with frames_to_samples for the same
        frame offset, fps and rate."""
        fps, sample_rate, dissolve_frames = 24, 32000, 8

        def clip(num_frames, level):
            samples = frames_to_samples(num_frames, fps, sample_rate)
            audio = numpy.full((2, samples), float(level), dtype=numpy.float32)
            return AudioVideo(frames(num_frames), audio, sample_rate, fps=fps)

        result = dissolve_videos([clip(20, 1), clip(20, 2)], dissolve_frames, fps=fps)

        frame_starts = [shot["start_frame"] for shot in result.shots]
        assert frame_starts[1] == 12  # 20 - dissolve_frames

        expected_sample_start = frames_to_samples(frame_starts[1], fps, sample_rate)
        assert result.shots[1]["start_sample"] == expected_sample_start

    def test_shots_survive_a_pair_audio_round_trip_unchanged(self):
        """#401: a shot passed through pair_audio unchanged in frames must
        come out unchanged in samples - the invariant the two tools' sample
        math is required to agree on."""
        fps, sample_rate, dissolve_frames = 24, 32000, 8

        def clip(num_frames, level):
            samples = frames_to_samples(num_frames, fps, sample_rate)
            audio = numpy.full((2, samples), float(level), dtype=numpy.float32)
            return AudioVideo(frames(num_frames), audio, sample_rate, fps=fps)

        joined = dissolve_videos([clip(20, 1), clip(20, 2)], dissolve_frames, fps=fps)

        new_track = numpy.zeros((2, joined.audio.shape[1]), dtype=numpy.float32)
        paired = pair_audio(joined, new_track, sample_rate=sample_rate, fps=fps)

        assert [shot["start_frame"] for shot in paired.shots] == [
            shot["start_frame"] for shot in joined.shots
        ]
        assert [shot["start_sample"] for shot in paired.shots] == [
            shot["start_sample"] for shot in joined.shots
        ]


# ---------------------------------------------------------------------------
# 5. run_chain
# ---------------------------------------------------------------------------


class _FakePipeline:
    def __init__(self, output_factory):
        self.output_factory = output_factory
        self.calls = []

    def _run_once(self, arguments):
        self.calls.append(arguments)
        return self.output_factory(arguments, len(self.calls) - 1)


def _video_output(arguments, index, num_frames=4):
    color = (50 * index % 256, 100, 150)
    made = frames(num_frames, color)
    if "image" in arguments:
        made[0] = arguments["image"]
    from types import SimpleNamespace

    return SimpleNamespace(frames=[made])


class TestRunChainShots:
    def test_segments_are_named_and_partition_the_output(self):
        pipeline = _FakePipeline(_video_output)

        result = run_chain(pipeline, {"segments": 3, "trim_frames": 1}, {})

        assert [shot["name"] for shot in result.shots] == [
            "segment 1",
            "segment 2",
            "segment 3",
        ]
        counts = [shot["num_frames"] for shot in result.shots]
        starts = [shot["start_frame"] for shot in result.shots]
        assert counts == [4, 3, 3]
        assert starts == [0, 4, 7]
        assert sum(counts) == len(result.frames)

    def test_video_only_chain_has_no_sample_fields(self):
        pipeline = _FakePipeline(_video_output)

        result = run_chain(pipeline, {"segments": 2}, {})

        for shot in result.shots:
            assert shot["start_sample"] is None
            assert shot["num_samples"] is None


# ---------------------------------------------------------------------------
# 6. pair_audio recomputes the sample fields
# ---------------------------------------------------------------------------


class TestPairAudioShots:
    def test_recomputes_sample_fields_against_the_new_track(self):
        fps, rate = 4, 100
        shots = [
            shot_record("a", 0, 4, start_sample=999, num_samples=999),
            shot_record("b", 4, 4, start_sample=999, num_samples=999),
        ]
        video = AudioVideo(frames(8), None, None, fps=fps, shots=shots)
        new_track = numpy.zeros((2, 250), dtype=numpy.float32)

        paired = pair_audio(video, new_track, sample_rate=rate)

        # Frame side is untouched
        assert [shot["start_frame"] for shot in paired.shots] == [0, 4]
        assert [shot["num_frames"] for shot in paired.shots] == [4, 4]

        assert paired.shots[0]["start_sample"] == round(0 / fps * rate)
        assert paired.shots[1]["start_sample"] == round(4 / fps * rate)
        # The last shot ends at the waveform's own length
        last = paired.shots[-1]
        assert last["start_sample"] + last["num_samples"] == new_track.shape[1]
        assert sum(shot["num_samples"] for shot in paired.shots) == new_track.shape[1]

    def test_no_frame_rate_measures_at_the_written_rate(self):
        """Frames with no rate are written at 8 fps (#673), so the shots are
        measured against that rate rather than left unmeasured."""
        shots = [shot_record("a", 0, 4, start_sample=1, num_samples=2)]
        video = AudioVideo(frames(4), None, None, fps=None, shots=shots)
        new_track = numpy.zeros((2, 100), dtype=numpy.float32)

        paired = pair_audio(video, new_track, sample_rate=100)

        assert paired.shots[0]["start_sample"] == 0
        assert paired.shots[0]["num_samples"] == 100

    def test_remeasured_shots_directly(self):
        """dw.shots.remeasured_shots in isolation, the function pair_audio calls."""
        shots = [shot_record("a", 0, 5), shot_record("b", 5, 5)]

        remeasured = remeasured_shots(shots, fps=5, sample_rate=10, total_samples=20)

        assert remeasured[0]["start_sample"] == 0
        assert remeasured[1]["start_sample"] == 10
        assert remeasured[1]["num_samples"] == 10

        assert remeasured_shots(shots, fps=None, sample_rate=10, total_samples=20) == [
            {**shot, "start_sample": None, "num_samples": None} for shot in shots
        ]
        assert remeasured_shots(None, fps=5, sample_rate=10, total_samples=20) is None

    def test_last_shot_absorbs_a_track_off_the_frame_grid(self):
        """#423: the last shot's num_samples is allowed to disagree with
        round(num_frames * sample_rate / fps) by whatever slop the track
        pair_audio was handed carries - every earlier boundary must still
        match the frame->sample formula exactly."""
        fps, sample_rate = 24, 44100
        shots = [
            shot_record("a", 0, 1068),
            shot_record("b", 1068, 124),
        ]
        frame_grid_end = round(1192 / fps * sample_rate)  # 2190300

        remeasured = remeasured_shots(
            shots, fps=fps, sample_rate=sample_rate, total_samples=frame_grid_end + 1
        )

        assert remeasured[0]["start_sample"] == round(0 / fps * sample_rate)
        assert remeasured[1]["start_sample"] == round(1068 / fps * sample_rate)
        last = remeasured[-1]
        assert last["start_sample"] + last["num_samples"] == frame_grid_end + 1
        assert last["num_samples"] != round(124 * sample_rate / fps)


# ---------------------------------------------------------------------------
# 7. slice_audio drops shots
# ---------------------------------------------------------------------------


class TestSliceAudioDropsShots:
    def test_slicing_a_joined_video_returns_a_track_with_no_shots(self):
        shots = [shot_record("a", 0, 4, 0, 100), shot_record("b", 4, 4, 100, 100)]
        video = AudioVideo(
            frames(8),
            numpy.zeros((2, 200), dtype=numpy.float32),
            100,
            fps=4,
            shots=shots,
        )

        sliced = slice_audio(video, start_frame=0, num_frames=4, fps=4)

        assert getattr(sliced, "shots", None) is None


# ---------------------------------------------------------------------------
# 8. interpolate_frames / rescaled_shots
# ---------------------------------------------------------------------------


class TestRescaledShots:
    """interpolate_frames calls rescaled_shots(source_shots, multiplier)
    directly (dw/tasks/interpolate_frames.py); driving it through the real
    task needs a loaded RIFE model, so the function is exercised here."""

    def test_frame_counts_and_partition_after_doubling(self):
        shots = [shot_record("a", 0, 5), shot_record("b", 5, 5)]

        rescaled = rescaled_shots(shots, multiplier=2)

        # (10 - 1) * 2 + 1 = 19 total frames
        assert rescaled[0]["start_frame"] == 0
        assert rescaled[1]["start_frame"] == 10
        last_end = rescaled[1]["start_frame"] + rescaled[1]["num_frames"]
        assert last_end == 19

    def test_sample_fields_are_cleared(self):
        shots = [shot_record("a", 0, 5, start_sample=0, num_samples=50)]

        rescaled = rescaled_shots(shots, multiplier=2)

        assert rescaled[0]["start_sample"] is None
        assert rescaled[0]["num_samples"] is None

    def test_overlap_frames_scales_with_the_multiplier(self):
        shots = [
            shot_record("a", 0, 5),
            {**shot_record("b", 5, 5), "overlap_frames": 3},
        ]

        rescaled = rescaled_shots(shots, multiplier=2)

        assert rescaled[1]["overlap_frames"] == 6

    def test_empty_input_returns_none(self):
        assert rescaled_shots(None, multiplier=2) is None
        assert rescaled_shots([], multiplier=2) is None


class TestCarriedShots:
    def test_deep_copies_so_the_source_is_unaffected(self):
        source = AudioVideo(
            frames(4), None, None, shots=[shot_record("a", 0, 4, 0, 10)]
        )

        copied = carried_shots(source)
        copied[0]["num_frames"] = 999

        assert source.shots[0]["num_frames"] == 4

    def test_no_shots_returns_none(self):
        source = AudioVideo(frames(4), None, None)

        assert carried_shots(source) is None


# ---------------------------------------------------------------------------
# 9. Round trip: join -> Result.save -> manifest -> recorded_shots
# ---------------------------------------------------------------------------


class TestRoundTrip:
    """Exercises the same functions Workflow.run does (Result.save,
    dw.shots.step_shots, and dw.runs.recorded_shots) with a real join's
    output, without spinning up a full model-backed Workflow.run - the
    workflow's own step loop (dw/workflow.py) glues these together with no
    logic of its own beyond what is called here."""

    def test_shots_survive_save_and_recorded_shots(self, tmp_path):
        videos = [audio_video(4, 1), audio_video(6, 2)]
        joined = concat_videos(videos, fps=4)

        result = Result({"content_type": "video/mp4", "save": True})
        result.add_result(joined)

        run_dir = tmp_path / "concat-demo" / "20260923-120000-abcdef01"
        run_dir.mkdir(parents=True)
        # The actual mux is exercised by dw's own result-saving tests
        # (tests/test_concat_videos.py's TestPreviousResultChainAudioFit
        # patches the same three names); what this test pins is what
        # Result.save records in saved_shots and how the manifest step reads
        # it back, not the codec.
        with (
            patch("dw.result.encode_video"),
            patch("dw.result.export_to_video"),
            patch("dw.result.is_av_available", return_value=True),
        ):
            saved_files = result.save(str(run_dir), "concat-demo-join.0")

        assert saved_files
        assert result.saved_shots

        relative_files = [os.path.relpath(path, run_dir) for path in saved_files]
        manifest_shots = step_shots(result.saved_shots, saved_files)
        assert manifest_shots is not None
        assert [shot["name"] for shot in manifest_shots] == ["video 1", "video 2"]
        assert sum(shot["num_frames"] for shot in manifest_shots) == len(joined.frames)

        manifest = {
            "steps": [
                {
                    "step": "join",
                    "files": relative_files,
                    "shots": manifest_shots,
                }
            ]
        }
        with open(run_dir / MANIFEST_FILE_NAME, "w") as handle:
            json.dump(manifest, handle)

        relative_path = f"concat-demo/20260923-120000-abcdef01/{relative_files[0]}"
        read_back = recorded_shots(str(tmp_path), relative_path)

        assert read_back == manifest_shots

    def test_step_shots_renames_reach_the_artifact_a_later_step_would_read(
        self, tmp_path
    ):
        """A later step's `previous_result:cut` reads the same artifact
        object `Result.save` extracted (`Result._artifacts_for`'s cache, by
        identity) - not a fresh copy - so a probe reading `previous_result:
        cut` after this step must see the step-named shot too, not just the
        manifest built alongside it. Renaming only a deep copy for the
        manifest left the artifact itself carrying the join's `video 2`
        fallback (#396 follow-up)."""
        videos = [audio_video(4, 1), audio_video(4, 2)]
        joined = concat_videos(videos, fps=4)

        result = Result({"content_type": "video/mp4", "save": True})
        result.add_result(joined)

        run_dir = tmp_path / "cut-demo" / "20260924-000000-abcdef01"
        run_dir.mkdir(parents=True)
        with (
            patch("dw.result.encode_video"),
            patch("dw.result.export_to_video"),
            patch("dw.result.is_av_available", return_value=True),
        ):
            saved_files = result.save(str(run_dir), "cut-demo-join.0")

        step_shots(
            result.saved_shots,
            saved_files,
            references=["asset:ep31-shot1-return.mp4", "previous_result:shot2d"],
        )

        # What a later step reads via previous_result:cut (get_artifacts, the
        # same-identity artifact) - not the manifest's deep copy
        artifact = result.get_artifacts()[0]
        assert [shot["name"] for shot in artifact.shots] == [
            "video 1",
            "shot2d",
        ]

    def test_a_join_that_saves_nothing_still_names_its_shots(self):
        """#680: music-video's `edit` has no `result` block, so step_shots
        never saw it and each trimmed shot's inner `video 1` rode through to
        the deliverable. The rename has to reach the artifact a later step
        reads even when the join wrote no file."""
        joined = concat_videos([audio_video(4, 1), audio_video(4, 2)], fps=4)
        result = Result({})
        result.add_result(joined)

        name_unsaved_shots(
            result, ["previous_result:trim@verse", "previous_result:trim@chorus"]
        )

        assert [shot["name"] for shot in result.get_artifacts()[0].shots] == [
            "trim@verse",
            "trim@chorus",
        ]

    def test_a_reference_still_renames_a_later_input_when_an_earlier_one_nests(
        self, tmp_path
    ):
        """#432: a `previous_result:` reference naming the *last* of two
        inputs stopped renaming anything once the *first* input carried its
        own inner shots (a multi-shot dissolve, say) - the join's flattened
        `shots` list then held more entries than the step's `videos` list did
        references, and the old positional zip in named_shots refused to
        rename any of them rather than just the ones it could not place. The
        nested input's own shot names must survive untouched; only the
        single-shot trailing input takes the step's override name."""
        fps, sample_rate = 4, 100
        inner_shots = [
            shot_record("shot@accuse", 0, 4, start_sample=0, num_samples=100),
            shot_record("shot@deflect", 4, 4, start_sample=100, num_samples=100),
            shot_record("shot@resolve", 8, 4, start_sample=200, num_samples=100),
        ]
        nested = AudioVideo(
            frames(12),
            numpy.full((2, 300), 1.0, dtype=numpy.float32),
            sample_rate,
            fps=fps,
            shots=inner_shots,
        )
        trailing = audio_video(4, 2, fps=fps, sample_rate=sample_rate)

        joined = concat_videos([nested, trailing], fps=fps)

        result = Result({"content_type": "video/mp4", "save": True})
        result.add_result(joined)

        run_dir = tmp_path / "cut-demo" / "20260925-000000-abcdef01"
        run_dir.mkdir(parents=True)
        with (
            patch("dw.result.encode_video"),
            patch("dw.result.export_to_video"),
            patch("dw.result.is_av_available", return_value=True),
        ):
            saved_files = result.save(str(run_dir), "cut-demo-join.0")

        manifest_shots = step_shots(
            result.saved_shots,
            saved_files,
            references=["asset:ep63-episode.mp4", "previous_result:paired"],
        )

        assert [shot["name"] for shot in manifest_shots] == [
            "shot@accuse",
            "shot@deflect",
            "shot@resolve",
            "paired",
        ]
        # And the artifact a later previous_result: step would read is
        # renamed the same way, not just the manifest's copy
        artifact = result.get_artifacts()[0]
        assert [shot["name"] for shot in artifact.shots] == [
            "shot@accuse",
            "shot@deflect",
            "shot@resolve",
            "paired",
        ]
        # The transient source_index tag never leaks onto a consumer surface
        assert all("source_index" not in shot for shot in manifest_shots)
        assert all("source_index" not in shot for shot in artifact.shots)

    def test_recorded_shots_is_none_outside_a_run_directory(self, tmp_path):
        # The flat layout - no run id segment - has no manifest to read shots from
        assert recorded_shots(str(tmp_path), "workflow/still.png") is None

    def test_recorded_shots_is_none_when_the_step_was_reused(self, tmp_path):
        run_dir = tmp_path / "wf" / "20260923-120000-abcdef01"
        run_dir.mkdir(parents=True)
        manifest = {
            "steps": [
                {
                    "step": "join",
                    "files": ["out.mp4"],
                    "shots": [shot_record("a", 0, 4, 0, 10)],
                    "reused": True,
                }
            ]
        }
        with open(run_dir / MANIFEST_FILE_NAME, "w") as handle:
            json.dump(manifest, handle)

        assert (
            recorded_shots(str(tmp_path), "wf/20260923-120000-abcdef01/out.mp4") is None
        )


# ---------------------------------------------------------------------------
# 10. shots_for_file with multi-file entries
# ---------------------------------------------------------------------------


class TestShotsForFile:
    def test_multi_file_entry_returns_only_that_files_shots_without_file_key(self):
        shots = [
            {**shot_record("a", 0, 4, 0, 10), "file": "one.mp4"},
            {**shot_record("b", 0, 5, 0, 12), "file": "two.mp4"},
        ]

        own = shots_for_file(shots, "two.mp4", ["one.mp4", "two.mp4"])

        assert len(own) == 1
        assert own[0]["name"] == "b"
        assert "file" not in own[0]

    def test_single_file_entry_matches_by_the_step_files_list(self):
        shots = [shot_record("a", 0, 4, 0, 10)]

        assert shots_for_file(shots, "solo.mp4", ["solo.mp4"]) == shots
        assert shots_for_file(shots, "other.mp4", ["solo.mp4"]) is None

    def test_no_shots_returns_none(self):
        assert shots_for_file(None, "solo.mp4", ["solo.mp4"]) is None
        assert shots_for_file([], "solo.mp4", ["solo.mp4"]) is None


class TestDuplicateShotNames:
    """#508: two joined inputs whose inner shots share names."""

    def test_no_collision_returns_none(self):
        shots = [shot_record("shot@accuse", 0, 4), shot_record("shot@deflect", 4, 4)]
        assert duplicate_shot_names(shots) is None

    def test_collision_across_two_inputs_named_by_the_same_for_each(self):
        shots = [
            shot_record("shot@accuse", 0, 4),
            shot_record("shot@deflect", 4, 4),
            shot_record("shot@accuse", 8, 5),
            shot_record("shot@deflect", 13, 5),
        ]
        assert duplicate_shot_names(shots) == {None: ["shot@accuse", "shot@deflect"]}

    def test_collision_is_scoped_per_file(self):
        shots = [
            {**shot_record("shot@accuse", 0, 4), "file": "one.mp4"},
            {**shot_record("shot@accuse", 0, 5), "file": "one.mp4"},
            {**shot_record("shot@accuse", 0, 6), "file": "two.mp4"},
        ]
        assert duplicate_shot_names(shots) == {"one.mp4": ["shot@accuse"]}

    def test_no_shots_returns_none(self):
        assert duplicate_shot_names(None) is None
        assert duplicate_shot_names([]) is None


# 11. Workflow.run: the manifest entry and step_end carry the shots, named by
# the `gather:shot` the step wrote


class _ShotResult:
    """Stands in for dw.result.Result: writes one file and, for the join,
    reports the shots its video carried the way Result.save does."""

    def __init__(self, shots=None):
        self.result_list = []
        self.saved_files = []
        self.saved_shots = {}
        self.selected = None
        self._shots = shots

    def save(self, output_dir, base_name):
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{base_name}.mp4")
        with open(path, "wb") as handle:
            handle.write(b"")
        self.saved_files = [path]
        if self._shots:
            self.saved_shots = {path: self._shots}
        return self.saved_files


def test_workflow_run_names_the_joined_shots_by_their_members(tmp_path):
    """The real Workflow.run path: `gather:shot` expands to
    `previous_result:shot@<key>` references, and the join's positional
    shots are renamed from them in the manifest, manifest.json and
    step_end - and read back by recorded_shots."""
    from dw.events import RunContext
    from dw.step import Step
    from dw.step_cache import step_cache
    from dw.workflow import Workflow

    joined = [
        shot_record("video 1", 0, 24, 0, 16000),
        shot_record("video 2", 24, 30, 16000, 20267),
    ]
    definition = {
        "id": "shots_round_trip",
        "steps": [
            {
                "name": "shot",
                "for_each": [{"name": "wide"}, {"name": "close"}],
                "task": {"command": "stabilize_video", "arguments": {"clip": "x"}},
                "result": {"content_type": "video/mp4"},
            },
            {
                "name": "cut",
                "task": {
                    "command": "concat_videos",
                    "arguments": {"videos": "gather:shot"},
                },
                "result": {"content_type": "video/mp4"},
            },
        ],
    }

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return _ShotResult(joined if self.name == "cut" else None)

    step_cache.clear()
    events = []
    workflow = Workflow(definition, str(tmp_path), str(tmp_path / "shots.json"))
    with patch.object(Step, "run", fake_step_run):
        workflow.run({}, context=RunContext(on_event=events.append))

    (entry,) = [e for e in workflow.manifest if e["step"] == "cut"]
    names = [shot["name"] for shot in entry["shots"]]
    assert names == ["shot@wide", "shot@close"]
    assert [shot["num_samples"] for shot in entry["shots"]] == [16000, 20267]

    (step_end,) = [
        e for e in events if e["event"] == "step_end" and e.get("step") == "cut"
    ]
    assert step_end["shots"] == entry["shots"]

    with open(os.path.join(workflow._run_dir, "manifest.json")) as handle:
        manifest = json.load(handle)
    (written,) = [e for e in manifest["steps"] if e["step"] == "cut"]
    assert written["shots"] == entry["shots"]

    relative = os.path.relpath(
        os.path.join(workflow._run_dir, written["files"][0]), str(tmp_path)
    ).replace(os.sep, "/")
    assert recorded_shots(str(tmp_path), relative) == entry["shots"]


def test_workflow_run_warns_when_two_joined_inputs_share_inner_shot_names(tmp_path):
    """#508: joining two cuts each made by its own `for_each` named `accuse`/
    `deflect` (the normal shape for a series' episodes) collides their inner
    shot names in the joined map - a real concat_videos join, not a stand-in,
    since the collision comes from named_shots/nested_shots leaving a nested
    input's own names untouched."""
    from dw.events import RunContext
    from dw.step import Step
    from dw.step_cache import step_cache
    from dw.workflow import Workflow

    fps, sample_rate = 4, 100
    episode_a = AudioVideo(
        frames(8),
        numpy.full((2, 200), 1.0, dtype=numpy.float32),
        sample_rate,
        fps=fps,
        shots=[
            shot_record("shot@accuse", 0, 4, start_sample=0, num_samples=100),
            shot_record("shot@deflect", 4, 4, start_sample=100, num_samples=100),
        ],
    )
    episode_b = AudioVideo(
        frames(10),
        numpy.full((2, 250), 1.0, dtype=numpy.float32),
        sample_rate,
        fps=fps,
        shots=[
            shot_record("shot@accuse", 0, 5, start_sample=0, num_samples=125),
            shot_record("shot@deflect", 5, 5, start_sample=125, num_samples=125),
        ],
    )
    joined = concat_videos([episode_a, episode_b], fps=fps)

    definition = {
        "id": "shots_collision",
        "steps": [
            {
                "name": "cut",
                "task": {
                    "command": "concat_videos",
                    "arguments": {"videos": ["episode-a.mp4", "episode-b.mp4"]},
                },
                "result": {"content_type": "video/mp4"},
            }
        ],
    }

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return _ShotResult(joined.shots)

    step_cache.clear()
    events = []
    workflow = Workflow(definition, str(tmp_path), str(tmp_path / "shots.json"))
    with patch.object(Step, "run", fake_step_run):
        workflow.run({}, context=RunContext(on_event=events.append))

    (entry,) = [e for e in workflow.manifest if e["step"] == "cut"]
    assert [shot["name"] for shot in entry["shots"]] == [
        "shot@accuse",
        "shot@deflect",
        "shot@accuse",
        "shot@deflect",
    ]

    (warning,) = [
        e
        for e in events
        if e["event"] == "warning" and e.get("kind") == "shot_name_collision"
    ]
    assert set(warning["names"]) == {"shot@accuse", "shot@deflect"}
    assert warning["message"].startswith("joined shots share a name")
    assert warning["command"] == "cut"


def test_carrying_commands_do_not_own_a_name_collision():
    from dw.shots import carries_shots

    assert carries_shots("pair_audio")
    assert carries_shots("interpolate_frames")
    assert carries_shots("composite_video")
    assert not carries_shots("concat_videos")
    assert not carries_shots("dissolve_videos")


def test_a_cut_inside_a_shot_drops_the_seam_that_opened_it():
    """#674: a span cut out of a shot has no incoming seam of its own."""
    from dw.shots import trimmed_shots

    shots = [
        {"name": "a", "start_frame": 0, "num_frames": 30},
        {
            "name": "b",
            "start_frame": 30,
            "num_frames": 40,
            "hard_cut": True,
            "trim_frames": 2,
            "crossfade_ms": 80.0,
            "seam_fade_ms": 10.0,
        },
    ]
    inside = trimmed_shots(shots, 33, 31)[0]
    assert inside["start_frame"] == 0
    for key in ("hard_cut", "trim_frames", "crossfade_ms", "seam_fade_ms"):
        assert key not in inside
    at_start = trimmed_shots(shots, 30, 31)[0]
    for key in ("hard_cut", "trim_frames", "crossfade_ms", "seam_fade_ms"):
        assert key not in at_start
    # No cut at the head: the first shot keeps what it had
    assert trimmed_shots(shots, 0, 70)[1]["trim_frames"] == 2


def test_an_unsaved_join_inside_a_composed_workflow_warns_once_at_the_join(
    tmp_path, monkeypatch
):
    """#1794: the dissolve template's join saves no file, its saving step is a
    carry-over (pair_audio), and the composing step only carries too - the
    collision is still said, once, by the join. A real run: real files, their
    run manifest's shots, a real dissolve_videos and pair_audio."""
    from dw.events import RunContext
    from dw.step_cache import step_cache
    from dw.workflow import Workflow
    from dw.writers import encode_video

    monkeypatch.chdir(tmp_path)
    names = ["shot@accuse", "shot@deflect"]
    for episode in ("a", "b"):
        folder = tmp_path / episode
        folder.mkdir()
        encode_video(
            [Image.new("RGB", (64, 64), (0, 0, 0)) for _ in range(8)],
            fps=4,
            output_path=str(folder / "episode.mp4"),
        )
        shots = [shot_record(names[0], 0, 4), shot_record(names[1], 4, 4)]
        (folder / MANIFEST_FILE_NAME).write_text(
            json.dumps(
                {"steps": [{"step": "x", "files": ["episode.mp4"], "shots": shots}]}
            )
        )
    child = {
        "id": "child",
        "steps": [
            {
                "name": "edit",
                "task": {
                    "command": "dissolve_videos",
                    "arguments": {
                        "videos": ["a/episode.mp4", "b/episode.mp4"],
                        "dissolve_frames": 2,
                        "fps": 4,
                    },
                },
            },
            {
                "name": "film",
                "task": {
                    "command": "pair_audio",
                    "arguments": {
                        "video": "previous_result:edit",
                        "audio": "previous_result:tone",
                        "sample_rate": 8000,
                    },
                },
                "result": {"content_type": "video/mp4", "fps": 4},
            },
        ],
    }
    child["steps"].insert(
        1,
        {
            "name": "tone",
            "task": {
                "command": "slice_audio",
                "arguments": {
                    "audio": "a/tone.wav",
                    "start_frame": 0,
                    "num_frames": 14,
                    "fps": 4,
                },
            },
        },
    )
    import soundfile

    soundfile.write(str(tmp_path / "a" / "tone.wav"), numpy.zeros(32000), 8000)
    (tmp_path / "child.json").write_text(json.dumps(child))

    for parent_result in (None, {"content_type": "video/mp4", "fps": 4}):
        step = {"name": "cut", "workflow": {"path": "child.json", "arguments": {}}}
        if parent_result:
            step["result"] = parent_result
        parent = {"id": "parent", "steps": [step]}
        step_cache.clear()
        events = []
        workflow = Workflow(parent, str(tmp_path / "out"), str(tmp_path / "p.json"))
        workflow.run({}, context=RunContext(on_event=events.append))

        (warning,) = [e for e in events if e.get("kind") == "shot_name_collision"]
        assert warning["command"] == "edit"
        assert warning["names"] == names
